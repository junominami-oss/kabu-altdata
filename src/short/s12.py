"""short-v1 S1(モデル下位の空売り+TOPIX買い)・S2(ロング・ショート)。仕様: docs/experiments.md の short-v1 節。

  python3 -m src.short.s12     → data/short/runs/S1_*.parquet, S2_*.parquet, data/short/s12_universe.json
ml-v2 の予測値(data/ml/preds/B2)と有効行(data/ml/wide/_valid.npy)は読むだけ。
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .lib import Env, run_model, save
from .panel import SH, ROOT

ML = ROOT / "data" / "ml"


def ml_scores(env, run="B2", h=20):
    mcal = pd.DatetimeIndex(pd.read_parquet(ML / "px" / "cal.parquet")["date"])
    meta = pd.read_parquet(ML / "px" / "meta.parquet")
    valid = np.load(ML / "wide" / "_valid.npy")
    Sm = np.full(valid.shape, np.nan, np.float32)
    for Y in range(2016, 2027):
        f = ML / "preds" / run / f"lgb_h{h}_{Y}.npy"
        if f.exists():
            Sm[np.load(ML / "preds" / run / f"days_{Y}.npy")] = np.load(f)
    Sm[~valid] = np.nan
    ti = mcal.get_indexer(env.cal); ci = pd.Index(env.codes).get_indexer([str(c) + "0" for c in meta["code"]])
    S = np.full((env.T, env.N), np.nan, np.float32)
    okc = ci >= 0; okt = ti >= 0
    S[np.ix_(np.where(okt)[0], ci[okc])] = Sm[np.ix_(ti[okt], np.where(okc)[0])]
    print("ml→J-Quants 対応: 銘柄", int(okc.sum()), "/", len(ci), "日", int(okt.sum()), "/", env.T)
    return S


def main():
    env = Env()
    S = ml_scores(env)
    has = np.isfinite(S)
    start = int(np.searchsorted(env.cal.values, np.datetime64("2017-01-04")))
    tk = env.shortable("taishaku") & has; sd = env.shortable("seido") & has
    # 空売り可能銘柄の割合(週末ごと)
    uni = []
    for t in env.we[env.we >= start - 1]:
        s = S[t]; n = int(has[t].sum())
        if n < 100:
            continue
        rk = pd.Series(s).rank(pct=True).values
        d1 = rk <= 0.10; d10 = rk > 0.90
        row = dict(date=str(env.cal[t].date()), n=n, tk=int(tk[t].sum()), sd=int(sd[t].sum()), d1_tk=float(tk[t][d1].mean()), d10_tk=float(tk[t][d10].mean()),
                   d1_sd=float(sd[t][d1].mean()), gy_in_tk=float(env.GY[t][tk[t]].mean()))
        for k, nm in enumerate(["lo", "mid", "hi"]):
            b = has[t] & (env.band[t] == k)
            row[f"n_{nm}"] = int(b.sum()); row[f"tk_{nm}"] = float(tk[t][b].mean()) if b.sum() else np.nan
            row[f"d1_{nm}"] = float((env.band[t][d1 & has[t]] == k).mean())
            dtk = tk[t] & (pd.Series(np.where(tk[t], s, np.nan)).rank(pct=True).values <= 0.10)
            row[f"d1tk_{nm}"] = float((env.band[t][dtk] == k).mean())
        uni.append(row)
    (SH / "s12_universe.json").write_text(json.dumps(uni))
    runs = {
        "S1_main": dict(elig_s=tk),
        "S1_seido": dict(elig_s=sd),
        "S1_gy": dict(elig_s=tk, excl=env.GY),
        "S1_stop": dict(elig_s=tk, stop=True),
        "S1_gy_stop": dict(elig_s=tk, excl=env.GY, stop=True),
        "S1_hi": dict(elig_s=tk & (env.band == 2)),
        "S1_mid": dict(elig_s=tk & (env.band == 1)),
        "S1_lo": dict(elig_s=tk & (env.band == 0)),
        "S1_nohedge": dict(elig_s=tk, hedge=False),
        "S1_allvirtual": dict(elig_s=has),
        "S2_tk": dict(elig_s=tk, univ_l=tk, hedge=False),
        "S2_all": dict(elig_s=tk, univ_l=has, hedge=False),
        "S2_tk_seido": dict(elig_s=sd, univ_l=sd, hedge=False),
        "S2_tk_gy": dict(elig_s=tk, univ_l=tk, hedge=False, excl=env.GY),
        "S2_tk_stop": dict(elig_s=tk, univ_l=tk, hedge=False, stop=True),
        "S2_hi": dict(elig_s=tk & (env.band == 2), univ_l=tk & (env.band == 2), hedge=False),
        "S2_longonly_tk": dict(elig_s=np.zeros_like(tk), univ_l=tk, hedge=False),
        "S2_longonly_all": dict(elig_s=np.zeros_like(tk), univ_l=has, hedge=False),
    }
    for cap_yen, K in [(1e6, 10), (1e7, 20)]:
        per = cap_yen / K
        aff = tk & (100 * env.p["C"] <= per * 1.2) & (per <= 0.01 * np.nan_to_num(env.TV20))
        runs[f"S1_cap{int(cap_yen/1e4)}"] = dict(elig_s=aff, K=K)
        runs[f"S1_cap{int(cap_yen/1e4)}_stop"] = dict(elig_s=aff, K=K, stop=True)
        print("資金", cap_yen, "対象銘柄数の平均", float(aff[start:].sum(1).mean()))
        # 後付けの追加(docs/experiments.md の short-v1「仕様への追加」): S2 の少数銘柄版(売り K + 買い K、買いは全銘柄から同じ条件で買えるもの)
        affl = has & (100 * env.p["C"] <= per * 1.2) & (per <= 0.01 * np.nan_to_num(env.TV20))
        runs[f"S2_cap{int(cap_yen/1e4)}"] = dict(elig_s=aff, K=K, univ_l=affl, K_l=K, hedge=False)
        runs[f"S2_cap{int(cap_yen/1e4)}_stop"] = dict(elig_s=aff, K=K, univ_l=affl, K_l=K, hedge=False, stop=True)
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, kw in runs.items():
        if only and only not in name:
            continue
        df, tr = run_model(env, S, start=start, **kw)
        save(name, df, tr)
        ann = (1 + df["ret"]).prod() ** (245 / len(df)) - 1
        print(name, f"年率 {ann*100:+.2f}%  建玉 {len(tr)}  平均銘柄数 {df['n_s'].mean():.0f}/{df['n_l'].mean():.0f}", flush=True)


if __name__ == "__main__":
    main()
