"""customs-scan v2: 学習期間だけで (会社, 官署×品目, lag) の対応を総当たりで探し、時間ずらしの並べ替えで偶然を見積もる。

出力: data/frontier/customs_scan/{pairs_real.parquet, pairs_placebo.parquet, discover_summary.json}
使い方: python -m src.frontier.customs_scan_discover [--dominant] [--ext](無印=集合A、--dominant=B、--ext=C、両方=D)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .customs_scan_lib import CONF_END, LEARN_END, OUT, Series, common_factor, mi, quarters, sector_table, universe

THETAS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
MINQ, HALF_MIN, RAW_MIN, MAXS = 12, 0.3, 0.5, 3


def ccorr(y: np.ndarray, X: np.ndarray, minn: int) -> np.ndarray:
    """列ごとの相関(NaN は対ごとに除く)。y: (n,), X: (n, C)。"""
    ok = np.isfinite(X) & np.isfinite(y)[:, None]
    n = ok.sum(0)
    Xz = np.where(ok, X, 0.0)
    Y = np.where(ok, y[:, None], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = Xz.sum(0) / n, Y.sum(0) / n
        sxy = (Xz * Y).sum(0) - n * mx * my
        sxx = (Xz ** 2).sum(0) - n * mx ** 2
        syy = (Y ** 2).sum(0) - n * my ** 2
        r = sxy / np.sqrt(sxx * syy)
    r[(n < minn) | ~np.isfinite(r)] = np.nan
    return r


def evaluate(gs, g, Xs, Xr, h1, lowest):
    """採用条件を通る列の r*(通らない列は NaN)。"""
    r = ccorr(gs, Xs, MINQ)
    cand = np.where(r >= lowest)[0]
    out = np.full(Xs.shape[1], np.nan)
    if len(cand) == 0:
        return out, None
    ra = ccorr(gs[h1], Xs[np.ix_(h1, cand)], 4)
    rb = ccorr(gs[~h1], Xs[np.ix_(~h1, cand)], 4)
    rr = ccorr(g, Xr[:, cand], MINQ)
    ok = (ra >= HALF_MIN) & (rb >= HALF_MIN) & (rr >= RAW_MIN)
    out[cand[ok]] = r[cand[ok]]
    return out, pd.DataFrame({"col": cand[ok], "r_star": r[cand[ok]], "r_h1": ra[ok], "r_h2": rb[ok], "r_raw": rr[ok]})


def pick(df: pd.DataFrame, grp: np.ndarray, C: int) -> pd.DataFrame:
    """r* の高い順に、同じ官署×HS4 は1本、最大3本。col は [lag0 の C 列, lag1 の C 列]。"""
    df = df.sort_values("r_star", ascending=False)
    seen, keep = set(), []
    for i, c in zip(df.index, df.col.values):
        gk = grp[c % C]
        if gk in seen:
            continue
        seen.add(gk)
        keep.append(i)
        if len(keep) == MAXS:
            break
    return df.loc[keep]


def main(dom: float | None = None, ext: bool = False) -> None:
    """ext=False: 学習期間(集合A/B)。ext=True: 学習+確認期間で探す(集合C/D。最終期間だけが未使用)。"""
    global MINQ
    sfx = {(False, False): "", (True, False): "_B", (False, True): "_C", (True, True): "_D"}[(dom is not None, ext)]
    S = Series(202409, 3) if ext else Series()
    train_end, split = (CONF_END, 202103) if ext else (LEARN_END, 201912)
    MINQ = 20 if ext else 12
    x = S.yoy_full()
    w0, w1 = S.w0, S.w1
    val = S.M[w0:w1 + 1].sum(0)
    share = val / pd.Series(val).groupby(S.hs).transform("sum").values   # その官署が全国の当該品目に占める割合(学習窓)
    dom_ok = np.ones(len(S.keys), bool) if dom is None else share >= dom
    xt = S.total_yoy()
    xs = x - xt[:, None]
    q = quarters()
    uni = universe()
    sec = sector_table()
    cf = common_factor(q, uni.Code)
    ql = q[(q.ts <= train_end) & q.g.notna() & q.Code.isin(set(uni.Code))].copy()
    ql["gs"] = ql.g - ql.ymend.map(cf)
    s33 = dict(zip(uni.Code, uni.S33))
    real, plac, mism = [], [], []
    stat = {"n_series": int(len(S.keys)), "n_series_hs6": int((np.char.str_len(S.hs) == 6).sum()), "n_series_hs4": int((np.char.str_len(S.hs) == 4).sum()),
            "n_customs": int(len(set(S.custom))), "n_universe": int(len(uni)), "n_companies": 0, "n_series_dom": int(dom_ok.sum()), "n_pairs": 0, "n_pairs_mismatch": 0, "n_shift_runs": 0,
            "pass_pairs_real": {str(t): 0 for t in THETAS}, "pass_pairs_mismatch": {str(t): 0 for t in THETAS}}
    for code, d in ql.groupby("Code"):
        if len(d) < MINQ:
            continue
        d = d.sort_values("t")
        t = d.t.values
        if t.min() < 15 or t.max() >= S.T:
            d = d[(d.t >= 15) & (d.t < S.T)]
            t = d.t.values
            if len(d) < MINQ:
                continue
        g, gs = d.g.values, d.gs.values
        n = len(d)
        h1 = d.ymend.values <= split
        if h1.sum() < 4 or (~h1).sum() < 4:
            continue
        ratio = S.s3[t].sum(0) * 1000 / d.q_sales.sum()
        size_ok = (ratio >= 0.02) & (ratio <= 1.0)
        in_sec = np.isin(S.hs2, list(sec[s33[code]]))
        size_ok = size_ok & dom_ok
        stat["n_companies"] += 1
        for label, cmask in (("match", size_ok & in_sec), ("mismatch", size_ok & ~in_sec)):
            cols = np.where(cmask)[0]
            C = len(cols)
            if C == 0:
                continue
            Xs = np.hstack([xs[t][:, cols], xs[t - 1][:, cols]])
            Xr = np.hstack([x[t][:, cols], x[t - 1][:, cols]])
            rstar, df = evaluate(gs, g, Xs, Xr, h1, THETAS[0])
            if label == "mismatch":
                stat["n_pairs_mismatch"] += 2 * C
                for th in THETAS:
                    stat["pass_pairs_mismatch"][str(th)] += int((rstar >= th).sum())
                continue
            stat["n_pairs"] += 2 * C
            for th in THETAS:
                stat["pass_pairs_real"][str(th)] += int((rstar >= th).sum())
            if df is not None and len(df):
                p = pick(df, S.grp[cols], C)
                p = p.assign(Code=code, key=S.keys[cols[p.col.values % C]], lag=p.col.values // C, ratio=ratio[cols[p.col.values % C]], share=share[cols[p.col.values % C]], n=n,
                             n_pass=len(df), n_cand=2 * C)
                real.append(p)
            for k in range(4, n - 3):
                Xs_k, Xr_k = np.roll(Xs, k, axis=0), np.roll(Xr, k, axis=0)
                rs_k, dfk = evaluate(gs, g, Xs_k, Xr_k, h1, THETAS[0])
                row = {"Code": code, "k": k, "n": n}
                for th in THETAS:
                    row[f"pairs_{th}"] = int((rs_k >= th).sum())
                    row[f"co_{th}"] = int((rs_k >= th).any())
                plac.append(row)
                if k == 4 and dfk is not None and len(dfk):
                    pk = pick(dfk, S.grp[cols], C)
                    mism.append(pk.assign(Code=code, key=S.keys[cols[pk.col.values % C]], lag=pk.col.values // C, n=n, share=share[cols[pk.col.values % C]]))
    real = pd.concat(real, ignore_index=True).drop(columns="col")
    real.to_parquet(OUT / f"pairs_real{sfx}.parquet", index=False)
    pl = pd.DataFrame(plac)
    pl.to_parquet(OUT / f"placebo_counts{sfx}.parquet", index=False)
    pd.concat(mism, ignore_index=True).drop(columns="col").to_parquet(OUT / f"pairs_placebo_k4{sfx}.parquet", index=False)
    # θ の表
    rows = []
    # 並べ替えは会社ごとにずらしの回数が違う(n−7 回)ので、会社ごとの平均を足して期待値にする
    per_co = pl.groupby("Code").mean(numeric_only=True)
    for th in THETAS:
        nco = int(real[real.r_star >= th].Code.nunique())
        npair = int(stat["pass_pairs_real"][str(th)])
        e_co = float(per_co[f"co_{th}"].sum())
        e_pair = float(per_co[f"pairs_{th}"].sum())
        rows.append({"theta": th, "pass_pairs": npair, "exp_pairs_shift": e_pair, "companies": nco, "exp_companies_shift": e_co,
                     "ratio_co": e_co / nco if nco else np.nan, "adopted_series": int((real.r_star >= th).sum()),
                     "pass_rate_match": npair / stat["n_pairs"], "pass_rate_mismatch": stat["pass_pairs_mismatch"][str(th)] / max(stat["n_pairs_mismatch"], 1)})
    tb = pd.DataFrame(rows)
    okk = tb[tb.ratio_co <= 0.5]
    if len(okk):
        theta, how = float(okk.theta.min()), "比 ≤ 0.5 の最小の θ"
    else:
        c = tb[tb.companies >= 30]
        theta, how = float(c.sort_values("ratio_co").theta.iloc[0]), "比 ≤ 0.5 にならず。30社以上で比が最小の θ"
    stat.update({"theta": theta, "theta_rule": how, "table": rows, "n_shift_runs": int(len(pl))})
    json.dump(stat, open(OUT / f"discover_summary{sfx}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stat.items() if k != "table"}, ensure_ascii=False, indent=1))
    print(tb.round(4).to_string())


if __name__ == "__main__":
    import sys
    main(0.4 if "--dominant" in sys.argv else None, "--ext" in sys.argv)
