"""「発表の前に買う」第1弾: ドライバー追い風スコアで決算反応(発表持ち越しリターン)を事前に当てられるか。

仕様は docs/experiments.md の「2026-12-04 『発表の前に買う』第1弾」の事前仕様に固定してある。ここはその実装。
  python3 -m src.research.pre_earnings_drivers            # 学習・検証期間だけ集計(2024年以降の目的変数は見ない)
  python3 -m src.research.pre_earnings_drivers --holdout  # 最終ホールドアウトも集計(仕様確定後に1回だけ)
出力: reports/pre-earnings-drivers-v1.tables.md(自動生成の表)、data/research/pre_events.parquet
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.baseline_revision_drift import load_prices

ROOT = Path(__file__).resolve().parents[2]
DRV = ROOT / "data" / "drivers"
CACHE = ROOT / "data" / "research" / "pre_cache.pkl"
OUT_EV = ROOT / "data" / "research" / "pre_events.parquet"
TABLES = ROOT / "reports" / "pre-earnings-drivers-v1.tables.md"
LAMBDA_FILE = ROOT / "data" / "research" / "pre_lambda.json"

DRIVERS = ["JPY=X", "EURJPY=X", "CNYJPY=X", "CL=F", "NG=F", "HG=F", "GC=F", "TIO=F", "ZW=F", "ZC=F",
           "^SOX", "^GSPC", "CAT", "000001.SS", "^TNX", "JEPX"]
DRV_JA = ["ドル円", "ユーロ円", "人民元円", "WTI", "米天然ガス", "銅", "金", "鉄鉱石", "小麦", "トウモロコシ",
          "SOX", "S&P500", "CAT", "上海総合", "米10年金利", "JEPX"]
LEVEL_DIFF = {"^TNX"}       # 対数でなく水準の差
YOY = {"JEPX"}              # 前四半期比でなく前年同期比
CUT_LAG = 6                 # c = P の6営業日前 = R の7営業日前
QWIN, QLAG, YLAG = 63, 22, 250
TRADE_MAP = {"輸送用機器": "705", "機械": "701", "電気機器": "703", "精密機器": "811", "鉄鋼": "611", "非鉄金属": "613",
             "化学": "5", "医薬品": "507", "ゴム製品": "603", "パルプ・紙": "606", "繊維製品": "607",
             "ガラス・土石製品": "609", "金属製品": "615"}
LAMBDAS = {"S1a": [3, 10, 30, 100], "S2a": [10, 100, 1000, 10000]}
SCORES = ["S1a", "S2a", "S1b", "S2b", "S3a", "S3b", "C1", "C2"]
SCORE_JA = {"S1a": "S1a 銘柄別・反応回帰", "S2a": "S2a 業種別・反応回帰", "S1b": "S1b 銘柄別・株価感応度",
            "S2b": "S2b 業種別・株価感応度", "S3a": "S3a 貿易統計・水準", "S3b": "S3b 貿易統計・加速",
            "C1": "C1 対照・60日モメンタム", "C2": "C2 対照・前回決算反応"}
PERIODS = {"学習 2012〜2019": ("2012-01-01", "2019-12-31"), "検証 2020〜2023": ("2020-01-01", "2023-12-31"),
           "最終 2024〜2026": ("2024-01-01", "2026-12-31")}
HOLD_START = pd.Timestamp("2024-01-01")
SIZE_BINS = [0, 1e8, 1e9, np.inf]
SIZE_LABELS = ["1億円未満", "1〜10億円", "10億円以上"]
COST = {"1億円未満": 0.005, "1〜10億円": 0.003, "10億円以上": 0.001}


# ------------------------------------------------------------------ データ
def get_prices():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    cal, AO, AC, TV20, BAD, info = load_prices()
    obj = (cal, AC, TV20, BAD)
    CACHE.write_bytes(pickle.dumps(obj, protocol=4))
    return obj


def driver_matrix(cal: pd.DatetimeIndex):
    """拡張カレンダー(2004年〜の平日 + 株価の営業日)上のドライバー水準。海外系列は暦日で1日遅らせる。"""
    pre = pd.bdate_range("2004-01-01", cal[0] - pd.Timedelta(days=1))
    ext = pre.append(cal)
    cols = {}
    for s in DRIVERS:
        if s == "JEPX":
            d = pd.read_csv(DRV / "jepx" / "spot_daily.csv", parse_dates=["date"]).set_index("date")["system_all"]
        else:
            d = pd.read_csv(DRV / "market" / "daily" / f"{s}.csv", parse_dates=["date"]).set_index("date")["close"]
            d.index = d.index + pd.Timedelta(days=1)          # JP の t 日に使えるのは暦日 t-1 までの値
        d = d[~d.index.duplicated()].dropna()
        d = d[d > 0]
        cols[s] = d.reindex(d.index.union(ext)).ffill().reindex(ext)
    D = pd.DataFrame(cols)
    return ext, D, len(pre)


def quarter_change(D: pd.DataFrame):
    """ΔQ(基準化済み)と基準化の定数。行 t の値は t−22 までの63日平均を使う(t 時点で既知)。"""
    M = D.rolling(QWIN, min_periods=40).mean()
    out = {}
    for s in D.columns:
        m = M[s]
        base = YLAG if s in YOY else QWIN
        if s in LEVEL_DIFF:
            q = m.shift(QLAG) - m.shift(QLAG + base)
        else:
            q = np.log(m.shift(QLAG)) - np.log(m.shift(QLAG + base))
        out[s] = q
    Q = pd.DataFrame(out)
    sd = Q.loc["2005-01-01":"2011-12-31"].std()
    return Q / sd, sd


def weekly_change(D: pd.DataFrame):
    out = {}
    for s in D.columns:
        if s in LEVEL_DIFF:
            out[s] = D[s] - D[s].shift(5)
        elif s == "JEPX":
            m5 = D[s].rolling(5).mean()
            out[s] = np.log(m5) - np.log(m5.shift(5))
        else:
            out[s] = np.log(D[s]) - np.log(D[s].shift(5))
    return pd.DataFrame(out)


def build_events(cal, AC, TV20, BAD):
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    ev = ev[~ev["is_fund"] & ev["company_code"].str.endswith("0")]
    ev = ev[ev["is_revision"] | ev["is_tanshin"]].copy()
    ev = ev[(ev["date"] >= cal[0]) & ev["code"].isin(AC.columns)]
    calv = cal.values
    d0 = ev["date"].values
    i_ge = np.searchsorted(calv, d0, side="left")
    i_gt = np.searchsorted(calv, d0, side="right")
    is_td = (i_ge < len(calv)) & (calv[np.minimum(i_ge, len(calv) - 1)] == d0)
    sess = ev["session"].values
    # 9時前・場中の開示で開示日が営業日なら当日、それ以外は次の営業日
    ev["R"] = np.where(is_td & ((sess == "pre") | (sess == "intraday")), i_ge, i_gt)
    ev = ev[ev["R"] < len(cal)]
    ev["is_fy"] = ev["is_tanshin"] & (ev["tanshin_kind"] == "fy")
    g = ev.groupby(["code", "R"]).agg(tanshin=("is_tanshin", "max"), fy=("is_fy", "max"), rev=("is_revision", "max"),
                                      n_disc=("id", "size"), first_pub=("pubdate", "min"),
                                      intraday=("session", lambda s: (s != "after").any())).reset_index()
    g["kind"] = np.where(g["tanshin"], "決算", "修正単独")
    g["P"] = g["R"] - 1
    g["c"] = g["R"] - 1 - CUT_LAG
    g = g[g["c"] >= 0].reset_index(drop=True)
    g["R_date"] = cal[g["R"].values]
    return g


def add_returns(ev, cal, AC, TV20, BAD):
    n = len(cal)
    ACv = AC.values
    col = AC.columns.get_indexer(ev["code"])
    bcol = AC.columns.get_loc("BENCH")
    CB = np.vstack([np.zeros((1, BAD.shape[1])), BAD.values.cumsum(axis=0)])

    def exret(a, b):
        """位置 a の引け → 位置 b の引け の超過リターン"""
        ok = (a >= 0) & (b < n)
        ac, bc = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
        bad = (CB[bc + 1, col] - CB[np.minimum(ac + 1, n), col]) > 0
        r = ACv[bc, col] / ACv[ac, col] - 1 - (ACv[bc, bcol] / ACv[ac, bcol] - 1)
        return np.where(ok & ~bad, r, np.nan)
    R, P, c = ev["R"].values, ev["P"].values, ev["c"].values
    ev["y"] = exret(P, R)
    ev["y_P_R5"] = exret(P, R + 5)
    ev["y_P5_R"] = exret(P - 5, R)
    ev["y_P5_R5"] = exret(P - 5, R + 5)
    ev["C1"] = exret(c - 60, c)
    ev["tv20"] = TV20.values[c, col]
    ev["size"] = pd.cut(ev["tv20"], SIZE_BINS, labels=SIZE_LABELS, right=False).astype(object)
    ev["cost1"] = ev["size"].map(COST).astype(float)
    return ev


# ------------------------------------------------------------------ スコア
def expanding_ridge(ev, X, group_col, lambdas, min_n, cut_col="c"):
    """group ごとに、過去の「決算」イベント(R < cut)の y を X にリッジ回帰し、係数×今回の X を返す(切片は足さない)。"""
    k = X.shape[1]
    out = {lam: np.full(len(ev), np.nan) for lam in lambdas}
    yv = ev["y"].values
    train_ok = (ev["kind"] == "決算").values & np.isfinite(yv) & np.isfinite(X).all(axis=1)
    x_ok = np.isfinite(X).all(axis=1)
    Rv, cv = ev["R"].values, ev[cut_col].values
    Z = np.hstack([np.ones((len(ev), 1)), X])
    pen = np.eye(k + 1); pen[0, 0] = 0.0
    for _, idx in ev.groupby(group_col).indices.items():
        tr = idx[train_ok[idx]]
        if len(tr) < min_n:
            continue
        tr = tr[np.argsort(Rv[tr], kind="stable")]
        tg = idx[x_ok[idx]]
        tg = tg[np.argsort(cv[tg], kind="stable")]
        A = np.zeros((k + 1, k + 1)); b = np.zeros(k + 1)
        p = 0; last_p = -1; betas = None
        for i in tg:
            while p < len(tr) and Rv[tr[p]] < cv[i]:
                z = Z[tr[p]]
                A += np.outer(z, z); b += z * yv[tr[p]]
                p += 1
            if p < min_n:
                continue
            if p != last_p:
                betas = {lam: np.linalg.solve(A + lam * pen, b) for lam in lambdas}
                last_p = p
            for lam in lambdas:
                out[lam][i] = X[i] @ betas[lam][1:]
    return out


def price_betas(cal, AC, BAD, W, off, sector_of):
    """21営業日ごとに、銘柄の週次超過リターンを16本の週次変化にリッジ回帰(λ=10、基準化)。戻り値: grid位置, β(原単位), 業種平均β"""
    codes = [c for c in AC.columns if c != "BENCH"]
    r = np.log(AC[codes] / AC[codes].shift()).where(~BAD[codes])
    rb = np.log(AC["BENCH"] / AC["BENCH"].shift())
    ex5 = (r.rolling(5, min_periods=5).sum().sub(rb.rolling(5).sum(), axis=0)).values     # 5日超過(対数)
    Wv = W.values[off:]                                                                    # cal に揃える
    n = len(cal)
    grid = np.arange(520, n, 21)
    B = np.full((len(grid), len(codes), len(DRIVERS)), np.nan, dtype=np.float32)
    k = len(DRIVERS)
    for gi, t in enumerate(grid):
        rows = np.arange(t, max(t - 756, 5), -5)
        Xw = Wv[rows]
        ok_r = np.isfinite(Xw).all(axis=1)
        rows, Xw = rows[ok_r], Xw[ok_r]
        sd = Xw.std(axis=0)
        Xs = (Xw - Xw.mean(axis=0)) / sd
        Y = ex5[rows]
        valid = np.isfinite(Y)
        nv = valid.sum(axis=0)
        full = nv == len(rows)
        if len(rows) >= 104 and full.any():
            Yf = Y[:, full] - Y[:, full].mean(axis=0)
            bs = np.linalg.solve(Xs.T @ Xs + 10 * np.eye(k), Xs.T @ Yf)
            B[gi, full] = (bs / sd[:, None]).T
        for j in np.where(~full & (nv >= 104))[0]:
            v = valid[:, j]
            xs = Xw[v]; s2 = xs.std(axis=0)
            xs = (xs - xs.mean(axis=0)) / s2
            yj = Y[v, j] - Y[v, j].mean()
            B[gi, j] = np.linalg.solve(xs.T @ xs + 10 * np.eye(k), xs.T @ yj) / s2
    sec = pd.Series(codes).map(sector_of).values
    SB = {}
    for s in pd.unique(sec[pd.notna(sec)]):
        SB[s] = np.nanmean(B[:, sec == s, :], axis=1)
    return grid, codes, B, SB


def trade_scores(cal):
    fr = []
    for y in range(2008, 2027):
        f = DRV / "trade" / "long" / "gaikyo_country" / f"exp_{y}.parquet"
        if f.exists():
            d = pd.read_parquet(f, columns=["code", "ym", "value_kyen"])
            d = d[d["code"].isin(set(TRADE_MAP.values()))]
            fr.append(d.groupby(["code", "ym"])["value_kyen"].sum().reset_index())
    t = pd.concat(fr).pivot(index="ym", columns="code", values="value_kyen").sort_index()
    t.index = pd.PeriodIndex([f"{v // 100}-{v % 100:02d}" for v in t.index], freq="M")
    t = t.asfreq("M")
    s3 = t.rolling(3).sum()
    a = np.log(s3) - np.log(s3.shift(12))
    b = a - a.shift(3)
    return a, b


def assign_scores(ev, cal, AC, BAD, cut_col="c", lambdas=None):
    """ev に S1a..C2 を付ける。cut_col の位置の引けまでの情報だけを使う。"""
    ext, D, off = driver_matrix(cal)
    Q, sd = quarter_change(D)
    W = weekly_change(D)
    cv = ev[cut_col].values
    X = Q.values[off + cv]                       # 基準化済み ΔQ
    Xraw = X * sd.values
    listed = pd.read_parquet(ROOT / "data" / "universe" / "listed.parquet").drop_duplicates("code").set_index("code")
    ev["sector"] = ev["code"].map(listed["sector33"])
    lam1 = lambdas["S1a"] if lambdas else LAMBDAS["S1a"]
    lam2 = lambdas["S2a"] if lambdas else LAMBDAS["S2a"]
    o1 = expanding_ridge(ev, X, "code", lam1, 12, cut_col)
    o2 = expanding_ridge(ev, X, "sector", lam2, 200, cut_col)
    for lam, v in o1.items():
        ev[f"S1a_{lam}"] = v
    for lam, v in o2.items():
        ev[f"S2a_{lam}"] = v
    # 株価感応度
    grid, codes, B, SB = price_betas(cal, AC, BAD, W, off, listed["sector33"])
    gi = np.searchsorted(grid, cv, side="right") - 1
    ci = pd.Index(codes).get_indexer(ev["code"])
    okg = (gi >= 0) & (ci >= 0)
    b = B[np.maximum(gi, 0), np.maximum(ci, 0)]
    ev["S1b"] = np.where(okg, np.einsum("ij,ij->i", b, Xraw), np.nan)
    s2b = np.full(len(ev), np.nan)
    secv = ev["sector"].values
    for s, sb in SB.items():
        m = (secv == s) & (gi >= 0)
        s2b[m] = np.einsum("ij,ij->i", sb[gi[m]], Xraw[m])
    ev["S2b"] = s2b
    # 貿易統計: 営業日 t(月 M)に使えるのは M−2 月分まで
    a, bb = trade_scores(cal)
    mm = pd.PeriodIndex(cal[cv], freq="M") - 2
    code_g = ev["sector"].map(TRADE_MAP)
    s3a = np.full(len(ev), np.nan); s3b = np.full(len(ev), np.nan)
    for gcode in set(TRADE_MAP.values()):
        m = (code_g == gcode).values
        s3a[m] = a[gcode].reindex(mm[m]).values
        s3b[m] = bb[gcode].reindex(mm[m]).values
    ev["S3a"], ev["S3b"] = s3a, s3b
    # 前回決算反応
    c2 = np.full(len(ev), np.nan)
    yv, Rv = ev["y"].values, ev["R"].values
    is_t = (ev["kind"] == "決算").values
    for _, idx in ev.groupby("code").indices.items():
        tr = idx[is_t[idx] & np.isfinite(yv[idx])]
        if len(tr) == 0:
            continue
        tr = tr[np.argsort(Rv[tr])]
        pos = np.searchsorted(Rv[tr], cv[idx], side="left") - 1      # R < cut の最後
        c2[idx] = np.where(pos >= 0, yv[tr[np.maximum(pos, 0)]], np.nan)
    ev["C2"] = c2
    info = dict(sd=sd.to_dict(), n_grid=len(grid),
                drv_start={s: str(D[s].first_valid_index().date()) for s in D.columns})
    return ev, info, (Q, off)


# ------------------------------------------------------------------ 統計
def spearman(a, b):
    """順位相関(scipy なし)"""
    return float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))


def cl_ols(y, X, g):
    """クラスタ頑健OLS。戻り値: 係数, t値"""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[ok], X[ok], np.asarray(g)[ok]
    if len(y) < X.shape[1] + 5:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan), len(y)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    gi = pd.factorize(g)[0]
    G = gi.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, gi, X * u[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * (G / max(G - 1, 1))
    se = np.sqrt(np.diag(V))
    return b, b / se, len(y)


def mean_t(y, g):
    y = np.asarray(y, float); ok = np.isfinite(y)
    if ok.sum() < 5:
        return np.nan, np.nan, int(ok.sum())
    b, t, n = cl_ols(y, np.ones((len(y), 1)), g)
    return b[0], t[0], n


def spread_t(df, ycol, g):
    """Q5 − Q1 の差と t"""
    d = df[df["q"].isin([1, 5])]
    if (d["q"] == 1).sum() < 5 or (d["q"] == 5).sum() < 5:
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(d)), (d["q"] == 5).astype(float)])
    b, t, _ = cl_ols(d[ycol].values, X, d[g].values)
    return b[1], t[1]


def trailing_quintile(ev, score, base_mask):
    """暦四半期ごとに、直前4四半期の(決算イベントの)スコア分布で五分位と z を付ける"""
    qtr = ev["R_date"].dt.to_period("Q")
    s = ev[score]
    q = pd.Series(np.nan, index=ev.index); z = pd.Series(np.nan, index=ev.index)
    for per in sorted(qtr.unique()):
        ref = s[base_mask & (qtr >= per - 4) & (qtr <= per - 1)].dropna()
        if len(ref) < 100:
            continue
        cur = (qtr == per) & s.notna()
        br = np.quantile(ref, [0.2, 0.4, 0.6, 0.8])
        q[cur] = np.searchsorted(br, s[cur].values, side="right") + 1
        z[cur] = (s[cur] - ref.mean()) / ref.std()
    return q, z


def pct(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.{nd}f}%"


def num(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    cal, AC, TV20, BAD = get_prices()
    ev = build_events(cal, AC, TV20, BAD)
    ev = add_returns(ev, cal, AC, TV20, BAD)

    lam_fixed = json.loads(LAMBDA_FILE.read_text()) if LAMBDA_FILE.exists() else None
    ev, info, _ = assign_scores(ev, cal, AC, BAD, "c",
                                {k: [v] for k, v in lam_fixed.items()} if lam_fixed else None)
    is_t = ev["kind"] == "決算"
    train = (ev["R_date"] <= "2019-12-31")
    L = []
    A = L.append
    A("# 発表前に買う検証 第1弾: 自動生成の表\n")
    A(f"生成: `python3 -m src.research.pre_earnings_drivers{' --holdout' if args.holdout else ''}`。"
      f"最終ホールドアウト(2024年〜)の集計: **{'あり' if args.holdout else 'なし(目的変数を伏せている)'}**\n")

    # λ の選択(学習期間のみ)
    if lam_fixed is None:
        lam_fixed = {}
        A("## リッジ λ の選択(学習期間 2012〜2019 の決算イベント、順位相関)\n")
        A("| スコア | λ | 件数 | 順位相関 |\n|---|---:|---:|---:|")
        for sc, lams in LAMBDAS.items():
            best = None
            for lam in lams:
                d = ev[is_t & train][[f"{sc}_{lam}", "y"]].dropna()
                ic = spearman(d.iloc[:, 0], d["y"]) if len(d) > 50 else np.nan
                A(f"| {sc} | {lam} | {len(d):,} | {num(ic, 4)} |")
                if np.isfinite(ic) and (best is None or ic > best[1]):
                    best = (lam, ic)
            lam_fixed[sc] = best[0]
        A(f"\n選んだ λ: {lam_fixed}(学習期間の順位相関が最大のもの。以後固定)\n")
        LAMBDA_FILE.write_text(json.dumps(lam_fixed))
        (ROOT / "data" / "research" / "pre_lambda_table.md").write_text("\n".join(L[2:]))
    else:
        t = ROOT / "data" / "research" / "pre_lambda_table.md"
        if t.exists():
            A(t.read_text())
    for sc in LAMBDAS:
        ev[sc] = ev[f"{sc}_{lam_fixed[sc]}"]

    ev.to_parquet(OUT_EV)

    # ---- ここから集計。ホールドアウトを見ない場合は目的変数を伏せる
    ycols = ["y", "y_P_R5", "y_P5_R", "y_P5_R5"]
    an = ev.copy()
    if not args.holdout:
        an.loc[an["R_date"] >= HOLD_START, ycols] = np.nan
    lo, hi = an.loc[is_t & train, "y"].quantile([0.005, 0.995])
    for c in ycols:
        l2, h2 = an.loc[is_t & train, c].quantile([0.005, 0.995])
        an[c + "_w"] = an[c].clip(l2, h2)
    an["month"] = an["R_date"].dt.to_period("M").astype(str)
    an["year"] = an["R_date"].dt.year
    for sc in SCORES:
        an[f"q_{sc}"], an[f"z_{sc}"] = trailing_quintile(an, sc, is_t)

    periods = {k: v for k, v in PERIODS.items() if args.holdout or not k.startswith("最終")}

    def pmask(k):
        a, b = PERIODS[k]
        return (an["R_date"] >= a) & (an["R_date"] <= b)

    A("## 0. 件数と、何もせず持ち越したときの平均\n")
    A(f"- イベント(銘柄×反応日): 決算 {int(is_t.sum()):,} 件、修正単独 {int((~is_t).sum()):,} 件。"
      f"y の打ち切り点(学習期間の決算の上下0.5%点): {pct(lo)} / {pct(hi)}")
    A(f"- ドライバーの開始日: " + "、".join(f"{j} {info['drv_start'][s]}" for s, j in zip(DRIVERS, DRV_JA)))
    A(f"- 株価感応度の推定回数(21営業日ごと): {info['n_grid']}\n")
    A("| 期間 | 種別 | 件数 | y 平均(打ち切り) | t(月クラスタ) | y 平均(打ち切りなし) | y の標準偏差 | y>0 の割合 |\n|---|---|---:|---:|---:|---:|---:|---:|")
    for k in periods:
        for kind in ["決算", "修正単独"]:
            d = an[pmask(k) & (an["kind"] == kind) & an["y"].notna()]
            m, t, n = mean_t(d["y_w"].values, d["month"].values)
            A(f"| {k} | {kind} | {n:,} | {pct(m)} | {num(t)} | {pct(d['y'].mean())} | {pct(d['y'].std())} | {num((d['y'] > 0).mean() * 100, 1)}% |")
    A("\nスコアが付いた決算イベントの件数(五分位が付いたもの)\n")
    A("| 期間 | " + " | ".join(SCORES) + " |\n|---|" + "---:|" * len(SCORES))
    for k in periods:
        A(f"| {k} | " + " | ".join(f"{int((pmask(k) & is_t & an[f'q_{sc}'].notna() & an['y'].notna()).sum()):,}" for sc in SCORES) + " |")

    def main_table(kind, title):
        A(f"\n## {title}\n")
        A("y = P引け→R引けの超過リターン(学習期間の上下0.5%点で打ち切り)。Q5−Q1 の t は暦月クラスタ(主)と反応日クラスタ(参考)。順位相関はスコアと y(打ち切りなし)。\n")
        for k in periods:
            A(f"\n**{k}**\n")
            A("| スコア | Q1件数 | Q5件数 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5−Q1 | t(月) | t(日) | Q5−Q1(打ち切りなし) | 順位相関 | Q5 コスト控除後 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for sc in SCORES:
                d = an[pmask(k) & (an["kind"] == kind) & an["y"].notna() & an[f"q_{sc}"].notna()].copy()
                d["q"] = d[f"q_{sc}"]
                if len(d) < 50:
                    A(f"| {SCORE_JA[sc]} | — |" + " — |" * 12); continue
                qm = d.groupby("q")["y_w"].mean().reindex([1, 2, 3, 4, 5])
                s, t = spread_t(d, "y_w", "month")
                _, t2 = spread_t(d.assign(dd=d["R"]), "y_w", "dd")
                sr, _ = spread_t(d, "y", "month")
                ic = spearman(d[sc], d["y"])
                d5 = d[d["q"] == 5]
                net = (d5["y_w"] - 2 * d5["cost1"]).mean()
                A(f"| {SCORE_JA[sc]} | {(d['q'] == 1).sum():,} | {(d['q'] == 5).sum():,} | " + " | ".join(pct(v) for v in qm) +
                  f" | **{pct(s)}** | **{num(t)}** | {num(t2)} | {pct(sr)} | {num(ic, 4)} | {pct(net)} |")

    main_table("決算", "1. 主指標: 決算イベントの五分位(買い=前営業日 P の引け、売り=反応日 R の引け)")

    A("\n## 2. 年別の Q5−Q1(決算、y 打ち切り、P引け→R引け)\n")
    years = sorted(y for y in an.loc[an["y"].notna(), "year"].unique() if y >= 2014)
    A("| スコア | " + " | ".join(str(y) for y in years) + " |\n|---|" + "---:|" * len(years))
    for sc in SCORES:
        row = []
        for y in years:
            d = an[(an["year"] == y) & is_t & an["y"].notna() & an[f"q_{sc}"].notna()].copy()
            d["q"] = d[f"q_{sc}"]
            s, t = spread_t(d, "y_w", "month") if len(d) > 50 else (np.nan, np.nan)
            row.append(pct(s))
        A(f"| {SCORE_JA[sc]} | " + " | ".join(row) + " |")
    A("\n年別の Q5 平均(同じ条件)\n")
    A("| スコア | " + " | ".join(str(y) for y in years) + " |\n|---|" + "---:|" * len(years))
    for sc in SCORES:
        row = []
        for y in years:
            d = an[(an["year"] == y) & is_t & an["y"].notna() & (an[f"q_{sc}"] == 5)]
            row.append(pct(d["y_w"].mean()) if len(d) >= 20 else "—")
        A(f"| {SCORE_JA[sc]} | " + " | ".join(row) + " |")

    A("\n## 3. 売買代金区分別(決算、P引け→R引け)\n")
    for k in periods:
        A(f"\n**{k}**: 各セルは Q5−Q1 (t 月クラスタ) / Q5 平均 / Q5 コスト控除後 / Q5 件数\n")
        A("| スコア | " + " | ".join(SIZE_LABELS) + " |\n|---|" + "---|" * len(SIZE_LABELS))
        for sc in SCORES:
            row = []
            for sz in SIZE_LABELS:
                d = an[pmask(k) & is_t & an["y"].notna() & an[f"q_{sc}"].notna() & (an["size"] == sz)].copy()
                d["q"] = d[f"q_{sc}"]
                if len(d) < 50:
                    row.append("—"); continue
                s, t = spread_t(d, "y_w", "month")
                d5 = d[d["q"] == 5]
                row.append(f"{pct(s)} ({num(t)}) / {pct(d5['y_w'].mean())} / {pct((d5['y_w'] - 2 * d5['cost1']).mean())} / {len(d5):,}")
            A(f"| {SCORE_JA[sc]} | " + " | ".join(row) + " |")

    A("\n## 4. 通期 / 四半期別の Q5−Q1 (t 月クラスタ)(決算、P引け→R引け)\n")
    A("| 期間 | スコア | 通期 | 四半期 |\n|---|---|---|---|")
    for k in periods:
        for sc in SCORES:
            row = []
            for fy in [True, False]:
                d = an[pmask(k) & is_t & (an["fy"] == fy) & an["y"].notna() & an[f"q_{sc}"].notna()].copy()
                d["q"] = d[f"q_{sc}"]
                s, t = spread_t(d, "y_w", "month") if len(d) > 50 else (np.nan, np.nan)
                row.append(f"{pct(s)} ({num(t)}) n={len(d):,}")
            A(f"| {k} | {SCORE_JA[sc]} | " + " | ".join(row) + " |")

    A("\n## 5. 買い2通り×売り2通り(決算)\n")
    A("各セル: Q5−Q1 (t 月クラスタ) / Q5 平均 / Q5 コスト控除後。P=発表前の最終営業日、R=反応日。スコアの締切はどれも P の6営業日前。\n")
    combos = [("y", "P引け→R引け"), ("y_P_R5", "P引け→R+5引け"), ("y_P5_R", "P−5引け→R引け"), ("y_P5_R5", "P−5引け→R+5引け")]
    for k in periods:
        A(f"\n**{k}**\n")
        A("| スコア | " + " | ".join(c[1] for c in combos) + " |\n|---|" + "---|" * len(combos))
        for sc in SCORES:
            row = []
            for yc, _ in combos:
                d = an[pmask(k) & is_t & an[yc].notna() & an[f"q_{sc}"].notna()].copy()
                d["q"] = d[f"q_{sc}"]
                if len(d) < 50:
                    row.append("—"); continue
                s, t = spread_t(d, yc + "_w", "month")
                d5 = d[d["q"] == 5]
                row.append(f"{pct(s)} ({num(t)}) / {pct(d5[yc + '_w'].mean())} / {pct((d5[yc + '_w'] - 2 * d5['cost1']).mean())}")
            A(f"| {SCORE_JA[sc]} | " + " | ".join(row) + " |")

    A("\n## 6. 対照(モメンタム・前回反応)を入れた回帰(決算、y 打ち切り、月クラスタ)\n")
    A("y = a + b1·z(スコア) + b2·z(C1) + b3·z(C2)。z は直前4四半期の分布で基準化し ±5 で打ち切り。係数は z が1標準偏差動いたときの y の差。「単独」は z(スコア) だけの回帰。\n")
    A("| 期間 | スコア | 件数 | 単独 b (t) | 対照つき b1 (t) | b2 モメンタム (t) | b3 前回反応 (t) |\n|---|---|---:|---|---|---|---|")
    for k in periods:
        for sc in SCORES:
            d = an[pmask(k) & is_t & an["y"].notna()]
            zs = d[f"z_{sc}"].clip(-5, 5).values
            z1 = d["z_C1"].clip(-5, 5).values; z2 = d["z_C2"].clip(-5, 5).values
            one = np.ones(len(d))
            b0, t0, n0 = cl_ols(d["y_w"].values, np.column_stack([one, zs]), d["month"].values)
            if sc in ("C1", "C2"):
                b, t, n = cl_ols(d["y_w"].values, np.column_stack([one, z1, z2]), d["month"].values)
                A(f"| {k} | {SCORE_JA[sc]} | {n0:,} | {pct(b0[1], 3)} ({num(t0[1])}) | (C1とC2の同時回帰 n={n:,}) | {pct(b[1], 3)} ({num(t[1])}) | {pct(b[2], 3)} ({num(t[2])}) |")
                continue
            b, t, n = cl_ols(d["y_w"].values, np.column_stack([one, zs, z1, z2]), d["month"].values)
            A(f"| {k} | {SCORE_JA[sc]} | {n:,} | {pct(b0[1], 3)} ({num(t0[1])}) | {pct(b[1], 3)} ({num(t[1])}) | {pct(b[2], 3)} ({num(t[2])}) | {pct(b[3], 3)} ({num(t[3])}) |")

    main_table("修正単独", "7. 参考: 修正単独イベントの五分位(発表日は事前に分からない。実際の発表日を使った先読みあり)")

    # 発表日の予測可能性
    A("\n## 8. 決算発表日は前年からどの程度予測できるか\n")
    t = ev[is_t][["code", "R", "R_date"]].sort_values(["code", "R"]).reset_index(drop=True)
    diffs = np.full(len(t), np.nan)
    for _, idx in t.groupby("code").indices.items():
        dts = t["R_date"].values[idx]
        for j, i in enumerate(idx):
            target = dts[j] - np.timedelta64(364, "D")
            prev = dts[:j]
            if len(prev) == 0:
                continue
            dd = (prev - target) / np.timedelta64(1, "D")
            m = np.argmin(np.abs(dd))
            if abs(dd[m]) <= 45:
                diffs[i] = -dd[m]          # 実際 − 予測(暦日)
    t["diff"] = diffs
    t["year"] = t["R_date"].dt.year
    d = t.dropna(subset=["diff"])
    A(f"予測日 = 前年同四半期の反応日 + 364日。前年の対応イベントが見つかった決算 {len(d):,} 件 / 全 {len(t):,} 件。差 = 実際 − 予測(暦日)。\n")
    A("| 期間 | 件数 | 差0日 | ±1日以内 | ±3日以内 | ±7日以内 | ±14日以内 | 予測より7日超早い | 中央値 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, (a, b) in PERIODS.items():
        x = d[(d["R_date"] >= a) & (d["R_date"] <= b)]["diff"]
        if len(x) == 0:
            continue
        A(f"| {k} | {len(x):,} | " + " | ".join(f"{(x.abs() <= w).mean() * 100:.1f}%" for w in [0, 1, 3, 7, 14]) +
          f" | {(x < -7).mean() * 100:.1f}% | {x.median():+.0f} |")

    TABLES.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
