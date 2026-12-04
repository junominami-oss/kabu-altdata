"""short-v1 S4(低進捗の空売り)・S5(下方修正後の空売り)。仕様: docs/experiments.md の short-v1 節。

  python3 -m src.short.s45    → data/short/s4_in.parquet, s5_in.parquet, data/short/runs/S4_*.parquet, S5_*.parquet
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .lib import Env, run_events, save
from .panel import SH, ROOT, JQ

MAXHOLD = 130


def first_close_after(env, ts):
    """開示時刻 ts のあと最初の引けの位置(大引け前の開示は当日、それ以外は翌営業日)。"""
    ts = pd.to_datetime(ts)
    day = ts.dt.normalize().values.astype("datetime64[ns]")
    i_ge = np.searchsorted(env.cal.values, day, side="left")
    is_bd = (i_ge < env.T) & (env.cal.values[np.minimum(i_ge, env.T - 1)] == day)
    cutoff = np.where(day < np.datetime64("2024-11-05"), 15 * 60, 15 * 60 + 30)
    mins = (ts.dt.hour * 60 + ts.dt.minute).values
    intraday = is_bd & (mins < cutoff)
    return np.where(intraday, i_ge, np.searchsorted(env.cal.values, day, side="right"))


def evdf(g, prio, sign=1):
    return pd.DataFrame({"j": g["jj"].values, "e": g["e"].values, "x": g["x"].values, "prio": sign * g[prio].values})


def go(env, runs, start):
    for name, kw in runs.items():
        dd, tr = run_events(env, start=start, **kw)
        save(name, dd, tr)
        ann = (1 + dd["ret"]).prod() ** (245 / len(dd)) - 1
        print(name, f"年率 {ann*100:+.2f}%  建玉 {len(tr)}  平均建玉比率 {dd['g_s'].mean():.2f}", flush=True)


def s4(env):
    ev = pd.read_parquet(JQ / "progress_events.parquet")
    edges = np.nanquantile(ev.loc[ev["half"] == "学習", "x_main"].values.astype(float), [0.2, 0.4, 0.6, 0.8])
    ev["q"] = np.searchsorted(edges, ev["x_main"].values.astype(float), side="right") + 1.0
    ev.loc[ev["x_main"].isna(), "q"] = np.nan
    ev["jj"] = pd.Index(env.codes).get_indexer(ev["Code"])
    day = pd.to_datetime(ev["DiscDate"]).values.astype("datetime64[ns]")
    ev["e"] = np.searchsorted(env.cal.values, day, side="right")
    nx = first_close_after(env, ev["next_ts"].fillna(pd.Timestamp("2100-01-01")))
    ev["x"] = np.where(ev["next_ts"].notna(), np.minimum(nx, ev["e"] + MAXHOLD), ev["e"] + MAXHOLD)
    ev["x"] = np.minimum(ev["x"], env.T - 1)
    ev = ev[(ev["jj"] >= 0) & (ev["e"] >= 1) & (ev["e"] < env.T - 1) & ev["q"].notna()].copy()
    ev = ev[pd.to_datetime(ev["DiscDate"]) >= "2017-01-01"]
    dec = ev["e"].values - 1
    ev["mr"] = env.MR[dec, ev["jj"].values]; ev["band"] = env.band[dec, ev["jj"].values]
    ev[["Code", "DiscDate", "CurPerType", "x_main", "q", "jj", "e", "x", "mr", "band", "has_next", "S33Nm"]].to_parquet(SH / "s4_in.parquet")
    q1 = ev["q"] == 1; q5 = ev["q"] == 5
    print("S4 Q1", int(q1.sum()), "貸借", float((ev.loc[q1, "mr"] == 2).mean()), "全体の貸借", float((ev["mr"] == 2).mean()))
    tk = evdf(ev[q1 & (ev["mr"] == 2)], "x_main"); sd = evdf(ev[q1 & (ev["mr"].isin([1, 2]))], "x_main"); al = evdf(ev[q1], "x_main")
    lq5 = evdf(ev[q5], "x_main", -1); hi = evdf(ev[q1 & (ev["mr"] == 2) & (ev["band"] == 2)], "x_main")
    U = dict(size=1e-5, gross_cap=None, hedge=False)
    runs = {
        "S4_main": dict(ev_s=tk, size=0.005), "S4_ls": dict(ev_s=tk, ev_l=lq5, size=0.005),
        "S4_seido": dict(ev_s=sd, size=0.005), "S4_gy": dict(ev_s=tk, size=0.005, excl=env.GY),
        "S4_stop": dict(ev_s=tk, size=0.005, stop=True), "S4_nohedge": dict(ev_s=tk, size=0.005, hedge=False),
        "S4_hi": dict(ev_s=hi, size=0.005),
        "S4_evt": dict(ev_s=tk, ev_l=lq5, **U), "S4_evt_seido": dict(ev_s=sd, **U), "S4_evt_gy": dict(ev_s=tk, excl=env.GY, **U),
        "S4_evt_stop": dict(ev_s=tk, stop=True, **U), "S4_evt_allvirtual": dict(ev_s=al, **U),
    }
    go(env, runs, int(ev["e"].min()) - 1)


def s5(env):
    rv = pd.read_parquet(JQ / "forecast_revisions.parquet")
    rv = rv[rv["direction"] == "down"].copy()
    rv["jj"] = pd.Index(env.codes).get_indexer(rv["Code"])
    day = pd.to_datetime(rv["DiscDate"]).values.astype("datetime64[ns]")
    rv["e"] = np.searchsorted(env.cal.values, day, side="right")
    rv = rv[(rv["jj"] >= 0) & (rv["e"] >= 1) & (rv["e"] < env.T - 1) & (pd.to_datetime(rv["DiscDate"]) >= "2017-01-01")].copy()
    dec = rv["e"].values - 1
    rv = rv[env.CM[dec, rv["jj"].values]].copy(); dec = rv["e"].values - 1
    rv["mr"] = env.MR[dec, rv["jj"].values]; rv["band"] = env.band[dec, rv["jj"].values]
    rv["bucket"] = np.select([rv["rev_pct"] <= -0.30, rv["rev_pct"] <= -0.10], ["−30%以下", "−30〜−10%"], "−10%超")
    rv = rv.sort_values(["e", "rev_pct"]).drop_duplicates(["jj", "e"])
    rv[["Code", "DiscDate", "rev_pct", "bucket", "via", "jj", "e", "mr", "band"]].to_parquet(SH / "s5_in.parquet")
    print("S5 下方修正", len(rv), "貸借", float((rv["mr"] == 2).mean()), "制度信用以上", float((rv["mr"].isin([1, 2])).mean()))
    U = dict(size=1e-5, gross_cap=None, hedge=False)
    runs = {}
    for h in (5, 20, 60):
        rv["x"] = np.minimum(rv["e"] + h, env.T - 1)
        size = 0.005 if h == 60 else 0.01
        tk = evdf(rv[rv["mr"] == 2], "rev_pct"); sd = evdf(rv[rv["mr"].isin([1, 2])], "rev_pct"); al = evdf(rv, "rev_pct")
        hi = evdf(rv[(rv["mr"] == 2) & (rv["band"] == 2)], "rev_pct")
        runs.update({
            f"S5_h{h}_main": dict(ev_s=tk, size=size), f"S5_h{h}_seido": dict(ev_s=sd, size=size),
            f"S5_h{h}_gy": dict(ev_s=tk, size=size, excl=env.GY), f"S5_h{h}_stop": dict(ev_s=tk, size=size, stop=True),
            f"S5_h{h}_nohedge": dict(ev_s=tk, size=size, hedge=False), f"S5_h{h}_hi": dict(ev_s=hi, size=size),
            f"S5_h{h}_evt": dict(ev_s=tk, **U), f"S5_h{h}_evt_seido": dict(ev_s=sd, **U), f"S5_h{h}_evt_gy": dict(ev_s=tk, excl=env.GY, **U),
            f"S5_h{h}_evt_stop": dict(ev_s=tk, stop=True, **U), f"S5_h{h}_evt_allvirtual": dict(ev_s=al, **U),
        })
    go(env, runs, int(rv["e"].min()) - 1)


if __name__ == "__main__":
    env = Env()
    s4(env); s5(env)
