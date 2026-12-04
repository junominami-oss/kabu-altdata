"""short-v1 S3: 決算またぎの空売り(発表日は前年同四半期からの予測日)。仕様: docs/experiments.md の short-v1 節。

  python3 -m src.short.s3     → data/short/s3_rows.parquet(スコアつき予測行)、data/short/runs/S3_*.parquet、data/short/s3_meta.json
専用モデルは src/ml/earn.py の wf_model をそのまま呼ぶ(実際の発表日の行で学習、テスト年より前の年だけ)。src/ml と data/ml は読むだけ。
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.ml.earn import pair_load, wf_model
from src.ml.train import feature_list
from .lib import Env, run_events, save
from .panel import SH, ROOT

ML = ROOT / "data" / "ml"
TIMEOUT = 10


def build_rows():
    mcal = pd.DatetimeIndex(pd.read_parquet(ML / "px" / "cal.parquet")["date"]); T = len(mcal)
    valid = np.load(ML / "wide" / "_valid.npy")
    te = pd.read_parquet(ML / "earn_events.parquet")[["j", "R", "react", "tanshin_kind"]]
    te = te[(te["R"] >= 252) & (te["R"] < T)].reset_index(drop=True)
    # 学習用: 実際の発表日の行(earn.py の E1 と同じ)
    a = te.copy(); a["t"] = a["R"] - 2
    a = a[valid[a["t"].values, a["j"].values] & np.isfinite(a["react"])].reset_index(drop=True)
    a["year"] = mcal.year.values[a["R"].values]; a["ym"] = a["year"] * 100 + mcal.month.values[a["R"].values]
    a["end_year_ok"] = a["year"]; a["kind"] = "actual"; a["P"] = a["R"]; a["x"] = a["R"]
    a["lab"] = a.groupby("ym")["react"].transform(lambda x: (x.clip(x.quantile(0.01), x.quantile(0.99)) - x.mean()) / x.std())
    # 予測行: 前年同種別の反応日 + 364日以降の最初の営業日
    src = te.drop_duplicates(["j", "tanshin_kind", "R"])
    pd_ = mcal.values[src["R"].values] + np.timedelta64(364, "D")
    P = np.searchsorted(mcal.values, pd_, side="left")
    p = pd.DataFrame({"j": src["j"].values, "P": P, "tanshin_kind": src["tanshin_kind"].values})
    p = p[p["P"] + 1 < T].drop_duplicates(["j", "P"]).reset_index(drop=True)
    Rs = {j: np.sort(g["R"].values) for j, g in te.groupby("j")}
    stat = np.empty(len(p), object); x = np.full(len(p), -1)
    for i, (j, P_) in enumerate(zip(p["j"].values, p["P"].values)):
        r = Rs[j]
        k = np.searchsorted(r, P_, side="left")            # r[k] >= P が次の実際の反応日
        if k > 0 and r[k - 1] >= P_ - 1 - 30:
            stat[i] = "既発表で見送り"; continue
        if k < len(r) and r[k] <= P_ + TIMEOUT:
            x[i] = r[k]; stat[i] = "予測日に発表" if r[k] == P_ else "遅れて発表"
        else:
            x[i] = min(P_ + TIMEOUT, T - 1); stat[i] = "時間切れ"
    p["stat"], p["x"] = stat, x
    p["t"] = p["P"] - 2
    p["valid"] = valid[p["t"].values, p["j"].values]
    p["year"] = mcal.year.values[p["P"].values]; p["ym"] = p["year"] * 100 + mcal.month.values[p["P"].values]
    p["end_year_ok"] = 9999; p["kind"] = "pred"; p["lab"] = np.nan; p["R"] = -1; p["react"] = np.nan
    cols = ["j", "t", "P", "x", "R", "react", "year", "ym", "end_year_ok", "kind", "lab", "tanshin_kind"]
    df = pd.concat([a[cols].assign(stat="actual", valid=True), p[cols + ["stat", "valid"]]], ignore_index=True)
    df = df[df["valid"] & (df["year"] >= 2012)].reset_index(drop=True)
    feats = feature_list()
    X = pair_load(feats, df["t"].values, df["j"].values)
    df["score"] = wf_model(df, X, df["lab"].values, feats, list(range(2016, 2027)))
    # 直前250営業日の予測行のスコア分布で20%点・80%点
    pr = df[(df["kind"] == "pred") & np.isfinite(df["score"])].sort_values("P")
    Pv, sv = pr["P"].values, pr["score"].values
    q20 = np.full(T, np.nan); q80 = np.full(T, np.nan)
    for P_ in np.unique(Pv):
        lo, hi = np.searchsorted(Pv, P_ - 250, side="left"), np.searchsorted(Pv, P_, side="left")
        if hi - lo >= 500:
            q20[P_], q80[P_] = np.quantile(sv[lo:hi], [0.2, 0.8])
    df["q20"] = q20[df["P"].values]; df["q80"] = q80[df["P"].values]
    df["P_date"] = mcal[df["P"].values]; df["e_date"] = mcal[df["P"].values - 1]; df["x_date"] = mcal[df["x"].values]
    meta = pd.read_parquet(ML / "px" / "meta.parquet")
    df["code"] = (meta["code"].astype(str) + "0").values[df["j"].values]
    df.to_parquet(SH / "s3_rows.parquet")
    return df, p


def main():
    f = SH / "s3_rows.parquet"
    df, p = build_rows()
    env = Env()
    ci = pd.Index(env.codes).get_indexer(df["code"])
    df["jj"] = ci
    df["e"] = env.cal.get_indexer(df["e_date"]); df["xx"] = env.cal.get_indexer(df["x_date"])
    meta = {"予測行の内訳(全期間)": p["stat"].value_counts().to_dict()}
    d = df[(df["jj"] >= 0) & (df["e"] >= 1) & (df["xx"] >= 0) & np.isfinite(df["score"]) & np.isfinite(df["q20"])].copy()
    d = d[d["e_date"] >= "2017-01-04"]
    pr = d[(d["kind"] == "pred") & (d["stat"] != "既発表で見送り")].copy()
    meta["売買対象の予測行(2017〜)"] = pr["stat"].value_counts().to_dict()
    dec = pr["e"].values - 1
    pr["mr"] = env.MR[dec, pr["jj"].values]; pr["band"] = env.band[dec, pr["jj"].values]
    pr["low"] = pr["score"] <= pr["q20"]; pr["high"] = pr["score"] >= pr["q80"]
    meta["下位2割の件数"] = int(pr["low"].sum()); meta["下位2割のうち貸借"] = int((pr["low"] & (pr["mr"] == 2)).sum())
    meta["全予測行のうち貸借"] = float((pr["mr"] == 2).mean()); meta["下位2割の貸借割合"] = float((pr.loc[pr["low"], "mr"] == 2).mean())
    meta["下位2割の制度信用以上割合"] = float(pr.loc[pr["low"], "mr"].isin([1, 2]).mean())
    pr.to_parquet(SH / "s3_trades_in.parquet")

    def ev(mask):
        g = pr[mask]
        return pd.DataFrame({"j": g["jj"].values, "e": g["e"].values, "x": g["xx"].values, "prio": g["score"].values})
    low_tk = ev(pr["low"] & (pr["mr"] == 2)); low_sd = ev(pr["low"] & pr["mr"].isin([1, 2])); low_all = ev(pr["low"])
    hi_all = ev(pr["high"]); hi_all["prio"] = -hi_all["prio"]
    low_hi = ev(pr["low"] & (pr["mr"] == 2) & (pr["band"] == 2))
    start = int(pr["e"].min()) - 1
    runs = {
        "S3_main": dict(ev_s=low_tk, share_cap=0.05),
        "S3_ls": dict(ev_s=low_tk, ev_l=hi_all, share_cap=0.05),
        "S3_seido": dict(ev_s=low_sd, share_cap=0.05),
        "S3_gy": dict(ev_s=low_tk, share_cap=0.05, excl=env.GY),
        "S3_stop": dict(ev_s=low_tk, share_cap=0.05, stop=True),
        "S3_nohedge": dict(ev_s=low_tk, share_cap=0.05, hedge=False),
        "S3_hi": dict(ev_s=low_hi, share_cap=0.05),
        "S3_evt": dict(ev_s=low_tk, ev_l=hi_all, size=1e-5, gross_cap=None, hedge=False),
        "S3_evt_seido": dict(ev_s=low_sd, size=1e-5, gross_cap=None, hedge=False),
        "S3_evt_gy": dict(ev_s=low_tk, size=1e-5, gross_cap=None, hedge=False, excl=env.GY),
        "S3_evt_allvirtual": dict(ev_s=low_all, size=1e-5, gross_cap=None, hedge=False),
    }
    # 参考: 実際の発表日を知っている場合(ml-v2 E1 と同じ前提)
    ac = d[d["kind"] == "actual"].copy()
    ac["mr"] = env.MR[ac["e"].values - 1, ac["jj"].values]
    g = ac[(ac["score"] <= ac["q20"]) & (ac["mr"] == 2)]
    runs["S3_evt_actualdate"] = dict(ev_s=pd.DataFrame({"j": g["jj"].values, "e": g["e"].values, "x": g["xx"].values, "prio": g["score"].values}),
                                     size=1e-5, gross_cap=None, hedge=False)
    for name, kw in runs.items():
        dd, tr = run_events(env, start=start, **kw)
        save(name, dd, tr)
        ann = (1 + dd["ret"]).prod() ** (245 / len(dd)) - 1
        print(name, f"年率 {ann*100:+.2f}%  建玉 {len(tr)}  平均建玉比率 {dd['g_s'].mean():.2f}", flush=True)
    (SH / "s3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
