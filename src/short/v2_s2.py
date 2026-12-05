"""short-v2: 権利落ちの影響を除いた S2 の再集計。仕様: docs/experiments.md の short-v2 節。

  python3 -m src.short.v2_s2 [名前の一部]   → data/short/v2/runs/<モデル>_<版>.{daily,trades}.parquet
売買の規則は short-v1 の lib.run_model をそのまま呼ぶ(変えていない)。違うのはスコアだけ。
モデル: B2(short-v1 と同じ)、Y17 / T / TX(data/ml/v2tr/preds)。開始は2018年の最初の営業日。
版: tk=(i)貸借内、all=(ii)買いは全銘柄、hi/mid/lo=売買代金区分ごと、x10=権利落ち10営業日以内は新規売りしない、m=月次判断。
"""
from __future__ import annotations
import copy, sys
import numpy as np
import pandas as pd
from .lib import Env, run_model
from .panel import SH, ROOT
from .s12 import ml_scores
from .exdiv import load as exd_load

ML = ROOT / "data" / "ml"
V2 = SH / "v2"
RUNS = V2 / "runs"
START = "2018-01-04"


def v2_scores(env, run, h=20):
    """data/ml/v2tr/preds/<run> を J-Quants の行列(T×N)に置く。"""
    mcal = pd.DatetimeIndex(pd.read_parquet(ML / "px" / "cal.parquet")["date"])
    meta = pd.read_parquet(ML / "px" / "meta.parquet")
    valid = np.load(ML / "wide" / "_valid.npy")
    Sm = np.full(valid.shape, np.nan, np.float32)
    for Y in range(2018, 2027):
        f = ML / "v2tr" / "preds" / run / f"lgb_h{h}_{Y}.npy"
        if f.exists():
            Sm[np.load(f.parent / f"days_{Y}.npy")] = np.load(f)
    Sm[~valid] = np.nan
    ti = mcal.get_indexer(env.cal); ci = pd.Index(env.codes).get_indexer([str(c) + "0" for c in meta["code"]])
    S = np.full((env.T, env.N), np.nan, np.float32)
    okc = ci >= 0; okt = ti >= 0
    S[np.ix_(np.where(okt)[0], ci[okc])] = Sm[np.ix_(ti[okt], np.where(okc)[0])]
    return S


def month_env(env):
    e = copy.copy(env)
    ym = env.cal.year.values * 100 + env.cal.month.values
    e.we = np.where(np.r_[ym[1:] != ym[:-1], True])[0]
    return e


def scores(env, model):
    return ml_scores(env, "B2") if model == "B2" else v2_scores(env, model)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    env = Env(); envm = month_env(env)
    EXD, _ = exd_load()
    x10 = EXD <= 10                                    # NaN は False
    start = int(np.searchsorted(env.cal.values, np.datetime64(START)))
    RUNS.mkdir(parents=True, exist_ok=True)
    for model in ["B2", "Y17", "T", "TX"]:
        S = scores(env, model); has = np.isfinite(S)
        tk = env.shortable("taishaku") & has
        runs = {"tk": dict(elig_s=tk, univ_l=tk), "all": dict(elig_s=tk, univ_l=has)}
        if model in ("B2", "T"):
            for k, nm in enumerate(["lo", "mid", "hi"]):
                b = tk & (env.band == k); runs[nm] = dict(elig_s=b, univ_l=b)
            runs["tk_x10"] = dict(elig_s=tk, univ_l=tk, excl=x10); runs["all_x10"] = dict(elig_s=tk, univ_l=has, excl=x10)
        if model in ("B2", "T"):          # 台帳の比較用(仕様への追加。関門の判定には使わない): 資金1,000万円・売り20+買い20(short-v1 の S2_cap1000 と同じ条件)
            per = 1e7 / 20
            ok = (100 * env.p["C"] <= per * 1.2) & (per <= 0.01 * np.nan_to_num(env.TV20))
            runs["cap1000"] = dict(elig_s=tk & ok, univ_l=has & ok, K=20, K_l=20)
            runs["cap1000_x10"] = dict(elig_s=tk & ok, univ_l=has & ok, K=20, K_l=20, excl=x10)
        if model == "T":
            runs["tk_m"] = dict(elig_s=tk, univ_l=tk, _env=envm); runs["all_m"] = dict(elig_s=tk, univ_l=has, _env=envm)
        for nm, kw in runs.items():
            name = f"{model}_{nm}"
            if only and only not in name:
                continue
            e = kw.pop("_env", env)
            df, tr = run_model(e, S, start=start, hedge=False, **kw)
            df.to_parquet(RUNS / f"{name}.daily.parquet"); tr.to_parquet(RUNS / f"{name}.trades.parquet")
            ann = (1 + df["ret"]).prod() ** (245 / len(df)) - 1
            print(name, f"年率 {ann*100:+.2f}%  建玉 {len(tr)}  平均銘柄数 {df['n_s'].mean():.0f}/{df['n_l'].mean():.0f}  スプレッド年 {df['spread'].sum()/len(df)*245*100:.1f}%", flush=True)
    print("V2_S2 DONE")


if __name__ == "__main__":
    main()
