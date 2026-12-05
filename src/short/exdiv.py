"""short-v2: 権利落ちまでの営業日数(予想配当が判断時点で開示済みのものだけ)。仕様: docs/experiments.md の short-v2 節。

  python3 -m src.short.exdiv   → data/short/v2/EXD.npy(T×N、権利落ち日までの営業日数 1〜60、無ければ NaN)、EXY.npy(予想配当÷終値、6%打ち切り)
t の値は「t の前営業日までに開示された予想配当(>0)」だけから作る(実績配当は使わない)。将来の営業日は J-Quants の取引カレンダー。
前提: python3 -m src.short.panel が流してあること(行列の並びは panel と同じ)。
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .panel import Panel, SH, JQ, DIV_CAP

V2 = SH / "v2"
WIN = 60


def future_days(cal):
    c = json.loads((JQ / "calendar.json").read_text())
    d = pd.DatetimeIndex(sorted(pd.Timestamp(r["Date"]) for r in c if str(r["HolDiv"]) in ("1", "2")))
    return d[d > cal[-1]]


def build():
    V2.mkdir(parents=True, exist_ok=True)
    p = Panel(); cal, T, N = p.cal, p.T, p.N
    calx = cal.append(future_days(cal)[:90]).values
    Cf = p["C"]
    f = pd.read_parquet(JQ / "fins_summary.parquet")
    f = f[~f["DocType"].str.contains("REIT", na=False)]
    for c in ["DiscDate", "CurFYEn", "NxtFYEn"]:
        f[c] = pd.to_datetime(f[c], errors="coerce")
    obs = []
    for kind, mon in [("1Q", 9), ("2Q", 6), ("3Q", 3), ("FY", 0)]:
        for col, fy in [(f"FDiv{kind}", "CurFYEn"), (f"NxFDiv{kind}", "NxtFYEn")]:
            v = pd.to_numeric(f[col], errors="coerce")
            x = pd.DataFrame({"Code": f["Code"], "FY": f[fy], "Disc": f["DiscDate"], "v": v, "kind": kind, "mon": mon})
            obs.append(x[x["v"].notna() & x["FY"].notna() & x["Disc"].notna()])
    obs = pd.concat(obs, ignore_index=True)
    cidx = pd.Index(p.codes)
    obs["j"] = cidx.get_indexer(obs["Code"]); obs = obs[obs["j"] >= 0]
    key = obs[["FY", "mon"]].drop_duplicates()
    rec = pd.Series([d - pd.DateOffset(months=int(m)) for d, m in zip(key["FY"], key["mon"])], index=key.index)
    rec = rec.where(~key["FY"].dt.is_month_end, rec + pd.offsets.MonthEnd(0))
    key["rec"] = rec.values
    ri = np.searchsorted(calx, key["rec"].values.astype("datetime64[ns]"), side="right") - 1
    lag = np.where(key["rec"].values.astype("datetime64[ns]") < np.datetime64("2019-07-16"), 2, 1)
    key["exi"] = ri - lag
    key = key[(key["rec"] >= cal[0]) & (key["rec"] <= pd.Timestamp(calx[-1]) - pd.Timedelta(days=7))]
    obs = obs.merge(key, on=["FY", "mon"])
    obs["vf"] = np.searchsorted(calx, obs["Disc"].values.astype("datetime64[ns]"), side="right")     # 開示日の翌営業日から使える
    obs = obs[obs["vf"] < obs["exi"]].sort_values(["j", "FY", "kind", "vf"])
    EXD = np.full((T, N), np.nan, np.float32); EXY = np.zeros((T, N), np.float32)
    n_ev = 0
    for (j, fy, kind), g in obs.groupby(["j", "FY", "kind"], sort=False):
        exi = int(g["exi"].iloc[0]); vf = g["vf"].values; v = g["v"].values
        lo = max(exi - WIN, 0)
        used = False
        for k in range(len(vf)):
            a = max(int(vf[k]), lo); b = min(int(vf[k + 1]) if k + 1 < len(vf) else exi, exi, T)
            if a >= b or not v[k] > 0:
                continue
            tt = np.arange(a, b); dd = (exi - tt).astype(np.float32)
            cur = EXD[tt, j]; w = ~(cur <= dd)                         # 既に近い権利落ちが入っていれば残す
            EXD[tt[w], j] = dd[w]
            EXY[tt[w], j] = np.minimum(v[k] / Cf[tt[w], j], DIV_CAP)
            used = True
        n_ev += used
    EXY[~np.isfinite(EXY)] = 0.0
    np.save(V2 / "EXD.npy", EXD); np.save(V2 / "EXY.npy", EXY)
    last = EXD[-1]
    print("exdiv", T, N, "権利落ちイベント(予想あり)", n_ev, "最終日", cal[-1].date(), "に 1〜10営業日以内:", int((last <= 10).sum()), " 1〜60:", int(np.isfinite(last).sum()))
    # 照合: short-v1 の権利落ち表(実現した権利落ち)の前日に exd=1 が立っている割合
    dv = pd.read_parquet(SH / "div_events.parquet")
    jj = cidx.get_indexer(dv["Code"]); ok = (jj >= 0) & (dv["ex_i"].values >= 1) & (dv["ex_i"].values < T)
    hit = EXD[dv["ex_i"].values[ok] - 1, jj[ok]] == 1
    print("照合: v1 の権利落ち", int(ok.sum()), "件のうち前日に exd=1:", f"{hit.mean():.3f}", "(予想由来だけ:", f"{hit[(dv['src'].values[ok] == '予想')].mean():.3f}", ")")


def load():
    return np.load(V2 / "EXD.npy"), np.load(V2 / "EXY.npy")


if __name__ == "__main__":
    build()
