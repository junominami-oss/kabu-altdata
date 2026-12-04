"""ml-v2 副: 決算日専用(E1 発表持ち越し、E2 発表後ドリフト)。仕様: docs/experiments.md の ml-v2 節。設定は主モデルのまま(調整しない)。

  python3 -m src.ml.earn --stage tune|confirm|holdout    → reports/ml-v2.earn.<stage>.md
E1: t = R−2 の特徴量、R−1 引け買い → R 引け売り(実際の発表日を使う=日付の先読みあり)。
E2: t = R(決算の反応日)の特徴量、t+1 引け → 20/60日。 (i) 主モデル(B2)のスコア、(ii) 決算行だけで学習した専用モデル、(iii) 初日反応そのもの。
五分位は「同じ暦月の決算行の中での順位」で切る。t値は暦月ごとの Q5−Q1 の系列から。
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from .common import PX, ML, WIDE, PRED, ROOT, COST_VALS
from .train import feature_list, LGB_BASE
from .evaluate import STAGE_END, PERIODS, pct, num


def pair_load(feats, t, j):
    X = np.empty((len(t), len(feats)), dtype=np.float32)
    for k, f in enumerate(feats):
        a = np.load(WIDE / f"{f}.npy")
        X[:, k] = a[t, 0] if a.shape[1] == 1 else a[t, j]
    return X


def qtab(df, score, ycol, periods, W, label, cost=False):
    df = df[np.isfinite(df[score]) & np.isfinite(df[ycol])].copy()
    df["r"] = df.groupby("ym")[score].rank(pct=True)
    df["q"] = np.minimum((df["r"] * 5).astype(int), 4)
    cells = []
    for p, (y0, y1) in periods.items():
        x = df[(df["year"] >= y0) & (df["year"] <= y1)]
        if len(x) < 200:
            cells.append("—"); continue
        g = x.groupby(["ym", "q"])[ycol].mean().unstack()
        ls = (g[4] - g[0]).dropna()
        t = ls.mean() / ls.std(ddof=1) * np.sqrt(len(ls))
        q5 = x[x["q"] == 4]
        s = f"{pct(x[x['q'] == 4][ycol].mean() - x[x['q'] == 0][ycol].mean())} ({num(t, 1)}) / Q5 {pct(q5[ycol].mean())}"
        if cost:
            s += f" / 控除後 {pct((q5[ycol] - 2 * q5['cost']).mean())}"
        cells.append(s + f" / 全体 {pct(x[ycol].mean())} / {len(q5):,}件")
    W(f"| {label} | " + " | ".join(cells) + " |")


def wf_model(df, X, lab, feats, years):
    """年ごとの拡張ウィンドウ。lab の終点が前年末までに確定している行だけで学習(df['end'] < 年初の位置)。"""
    cfg = json.loads((ML / "config.json").read_text())
    out = np.full(len(df), np.nan)
    cat = [feats.index("sector")]
    for Y in years:
        tr = (df["end_year_ok"].values <= Y - 1) & np.isfinite(lab)
        te = df["year"].values == Y
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        m = lgb.train(dict(LGB_BASE, num_leaves=cfg["num_leaves"], min_data_in_leaf=min(cfg["min_data"], 300)),
                      lgb.Dataset(X[tr], lab[tr], categorical_feature=cat), cfg["trees"])
        out[te] = m.predict(X[te])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=list(STAGE_END)); a = ap.parse_args()
    end_year = STAGE_END[a.stage]
    px = PX(); cal = px.cal; T = px.T
    periods = {k: v for k, v in PERIODS.items() if v[0] <= end_year}
    valid = np.load(WIDE / "_valid.npy"); tv20 = np.load(WIDE / "_tv20.npy")
    te = pd.read_parquet(ML / "earn_events.parquet")[["j", "R", "react", "tanshin_kind"]]
    te = te[(te["R"] >= 252) & (te["R"] < T)]
    te = te[cal.year.values[te["R"].values] <= end_year].reset_index(drop=True)
    feats = feature_list()
    years = list(range(2016, end_year + 1))
    out = []; W = out.append
    W(f"# ml-v2 副: 決算日専用({a.stage}: 〜{end_year}年)\n")
    W("自動生成(`python3 -m src.ml.earn`)。各セル: Q5−Q1 (月次系列の t) / Q5 平均 / (E1 のみ)コスト往復控除後 / 全体平均 / Q5 件数。対TOPIX超過。\n")
    hdr = "| スコア | " + " | ".join(periods) + " |"; sep = "|---|" + "---|" * len(periods)
    cband = np.digitize(np.nan_to_num(tv20), [1e8, 1e9])

    # ---- E1
    e1 = te.copy(); e1["t"] = e1["R"] - 2
    e1 = e1[valid[e1["t"].values, e1["j"].values] & np.isfinite(e1["react"])].reset_index(drop=True)
    e1["year"] = cal.year.values[e1["R"].values]; e1["ym"] = e1["year"] * 100 + cal.month.values[e1["R"].values]
    e1["end_year_ok"] = e1["year"]                    # R がその年のうちに確定
    e1["cost"] = COST_VALS[cband[e1["t"].values, e1["j"].values]]
    X = pair_load(feats, e1["t"].values, e1["j"].values)
    lab = e1.groupby("ym")["react"].transform(lambda x: (x.clip(x.quantile(0.01), x.quantile(0.99)) - x.mean()) / x.std()).values
    e1["model"] = wf_model(e1, X, lab, feats, years)
    for f, nm in [("ret60", "mom60"), ("er_last", "prev"), ("s2a", "s2a"), ("ivol60", "ivol")]:
        e1[nm] = X[:, feats.index(f)]
    e1["lowvol"] = -e1["ivol"]
    W("## E1 発表持ち越し(R−1 引け買い → R 引け売り、特徴量は R−2 の引けまで)\n"); W(hdr); W(sep)
    for sc, lb_ in [("model", "専用 LightGBM"), ("mom60", "対照: 60日モメンタム"), ("prev", "対照: 前回の決算反応"), ("s2a", "対照: S2a 日次版"), ("lowvol", "対照: 低ボラ(後付け)")]:
        qtab(e1, sc, "react", periods, W, lb_, cost=True)
    W("\n流動性帯別(専用 LightGBM)\n"); W(hdr); W(sep)
    e1["band"] = cband[e1["t"].values, e1["j"].values]
    for b, lb_ in [(2, "10億円以上"), (1, "1〜10億円"), (0, "1億円未満")]:
        qtab(e1[e1["band"] == b], "model", "react", periods, W, lb_, cost=True)

    # ---- E2
    e2 = te.copy(); e2["t"] = e2["R"]
    e2 = e2[valid[e2["t"].values, e2["j"].values]].reset_index(drop=True)
    e2["year"] = cal.year.values[e2["t"].values]; e2["ym"] = e2["year"] * 100 + cal.month.values[e2["t"].values]
    for h in (20, 60):
        e2[f"y{h}"] = np.load(WIDE / f"y{h}.npy")[e2["t"].values, e2["j"].values]
        e2[f"yn{h}"] = np.load(WIDE / f"yn{h}.npy")[e2["t"].values, e2["j"].values]
    X = pair_load(feats, e2["t"].values, e2["j"].values)
    e2["band"] = cband[e2["t"].values, e2["j"].values]; e2["cost"] = COST_VALS[e2["band"].values]
    W("\n## E2 発表後ドリフト(t = 決算の反応日、t+1 引け → h 日後)\n")
    for h in (20, 60):
        endpos = np.minimum(e2["t"].values + 1 + h, T - 1)
        e2["end_year_ok"] = np.where(e2["t"].values + 1 + h < T, cal.year.values[endpos], 9999)
        lab = e2.groupby("ym")[f"yn{h}"].transform(lambda x: (x.clip(x.quantile(0.01), x.quantile(0.99)) - x.mean()) / x.std()).values
        e2[f"ded{h}"] = wf_model(e2, X, lab, feats, years)
        S = np.full(len(e2), np.nan)
        for Y in years:
            f = PRED / "B2" / f"lgb_h{h}_{Y}.npy"
            if f.exists():
                days = np.load(PRED / "B2" / f"days_{Y}.npy"); P = np.load(f)
                m = e2["year"].values == Y
                S[m] = P[np.searchsorted(days, e2["t"].values[m]), e2["j"].values[m]]
        e2[f"main{h}"] = S
        e2["react_s"] = e2["react"]
        W(f"### {h}日\n"); W(hdr); W(sep)
        for sc, lb_ in [(f"main{h}", "(i) 主モデル(B2)"), (f"ded{h}", "(ii) 専用 LightGBM"), ("react_s", "(iii) 対照: 初日反応")]:
            qtab(e2, sc, f"y{h}", periods, W, lb_, cost=True)
        W("\n10億円以上のみ\n"); W(hdr); W(sep)
        for sc, lb_ in [(f"main{h}", "(i) 主モデル(B2)"), (f"ded{h}", "(ii) 専用 LightGBM"), ("react_s", "(iii) 対照: 初日反応")]:
            qtab(e2[e2["band"] == 2], sc, f"y{h}", periods, W, lb_, cost=True)
        W("")
    (ROOT / "reports" / f"ml-v2.earn.{a.stage}.md").write_text("\n".join(out))
    print("written")


if __name__ == "__main__":
    main()
