"""short-v1 の土台: J-Quants 日足の行列、貸借区分、信用残フラグ、予想配当の権利落ち。仕様: docs/experiments.md の short-v1 節。

  python3 -m src.short.panel      → data/short/px/*.npy(営業日 T × 銘柄 N)、cal.parquet、codes.json、div_events.parquet
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JQ = ROOT / "data" / "jquants"
SH = ROOT / "data" / "short"
PXD = SH / "px"
COMMON_MKT = {"0101", "0102", "0104", "0106", "0107", "0111", "0112", "0113"}
GYAKU_RATIO = 1.5
DIV_CAP = 0.06


def build():
    PXD.mkdir(parents=True, exist_ok=True)
    fr = []
    for p in sorted(JQ.glob("bars_daily_2*.parquet")):
        fr.append(pd.read_parquet(p, columns=["Date", "Code", "C", "UL", "LL", "Vo", "Va", "AdjC", "MktCap"]))
    b = pd.concat(fr, ignore_index=True); del fr
    b["Date"] = pd.to_datetime(b["Date"])
    tpx = pd.read_parquet(JQ / "topix.parquet"); tpx["Date"] = pd.to_datetime(tpx["Date"])
    cal = pd.DatetimeIndex(sorted(b.loc[b["C"].notna(), "Date"].unique()))
    codes = sorted(b["Code"].unique())
    T, N = len(cal), len(codes)
    ti = pd.Index(cal).get_indexer(b["Date"]); ci = pd.Index(codes).get_indexer(b["Code"])
    ok = ti >= 0
    b, ti, ci = b[ok], ti[ok], ci[ok]

    def mat(col, dtype=np.float64, fill=np.nan):
        m = np.full((T, N), fill, dtype=dtype); m[ti, ci] = b[col].values.astype(dtype); return m
    C = mat("C"); AC = mat("AdjC"); VA = mat("Va"); VO = mat("Vo"); MC = mat("MktCap")
    UL = np.zeros((T, N), bool); UL[ti, ci] = (b["UL"].astype(str) == "1").values
    LL = np.zeros((T, N), bool); LL[ti, ci] = (b["LL"].astype(str) == "1").values
    TRD = np.isfinite(C) & (np.nan_to_num(VO) > 0)
    first = np.where(TRD.any(0), TRD.argmax(0), T)
    last = np.where(TRD.any(0), T - 1 - TRD[::-1].argmax(0), -1)
    ACf = pd.DataFrame(AC).ffill().values.copy(); Cf = pd.DataFrame(C).ffill().values.copy()
    idx = np.arange(T)[:, None]
    dead = idx > last[None, :]
    ACf[dead] = np.nan; Cf[dead] = np.nan
    prev = np.vstack([np.full((1, N), np.nan), ACf[:-1]])
    R = np.nan_to_num(ACf / prev - 1, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    va0 = np.nan_to_num(VA)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(va0, axis=0)])
    n20 = np.minimum(np.arange(1, T + 1), 20)
    TV20 = (cs[1:] - cs[np.maximum(np.arange(1, T + 1) - 20, 0)]) / 20.0
    TV20[idx < (first[None, :] + 4)] = np.nan; TV20[dead] = np.nan
    tp = tpx.set_index("Date")["C"].reindex(cal).ffill().values
    RB = np.r_[0.0, tp[1:] / tp[:-1] - 1]

    # 貸借区分・市場区分(判断日以前の最新の月初一覧)
    m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "Mkt", "Mrgn", "S33"])
    m["Date"] = pd.to_datetime(m["Date"])
    snaps = sorted(m["Date"].unique())
    MR = np.zeros((T, N), np.int8); CM = np.zeros((T, N), bool)
    cidx = pd.Index(codes)
    pos = np.searchsorted(np.array(snaps, dtype="datetime64[ns]"), cal.values, side="right") - 1
    for k, s in enumerate(snaps):
        g = m[m["Date"] == s]; j = cidx.get_indexer(g["Code"]); okj = j >= 0
        row_m = np.zeros(N, np.int8); row_m[j[okj]] = pd.to_numeric(g["Mrgn"], errors="coerce").fillna(0).astype(np.int8).values[okj]
        row_c = np.zeros(N, bool); row_c[j[okj]] = g["Mkt"].isin(COMMON_MKT).values[okj]
        rows = np.where(pos == k)[0]
        MR[rows] = row_m; CM[rows] = row_c

    # 信用残 → 逆日歩の恐れフラグ(申込日の3営業日後から有効、次の週の値が有効になるまで。最長10営業日)
    GY = np.zeros((T, N), bool); MGN_OK = np.zeros((T, N), bool)
    mp = SH / "margin.parquet"
    if mp.exists():
        mg = pd.read_parquet(mp)
        for dte, g in mg.groupby("Date"):
            a = int(np.searchsorted(cal.values, np.datetime64(dte), side="left")) + 3
            if a >= T:
                continue
            j = cidx.get_indexer(g["Code"]); okj = j >= 0
            fl = ((g["ShrtStdVol"].fillna(0) > 0) & (g["LongStdVol"].fillna(0) < GYAKU_RATIO * g["ShrtStdVol"].fillna(0))).values
            e = min(a + 10, T)
            GY[a:e] = False; MGN_OK[a:e] = False
            GY[a:e, j[okj]] = fl[okj][None, :]; MGN_OK[a:e, j[okj]] = True

    # 予想配当 → 権利落ち日の配当利回り
    f = pd.read_parquet(JQ / "fins_summary.parquet")
    f = f[~f["DocType"].str.contains("REIT", na=False)]
    for c in ["DiscDate", "CurFYEn", "NxtFYEn"]:
        f[c] = pd.to_datetime(f[c], errors="coerce")
    obs = []
    for kind, mon in [("1Q", 9), ("2Q", 6), ("3Q", 3), ("FY", 0)]:
        for col, fy, src in [(f"FDiv{kind}", "CurFYEn", 0), (f"NxFDiv{kind}", "NxtFYEn", 0), (f"Div{kind}", "CurFYEn", 1)]:
            v = pd.to_numeric(f[col], errors="coerce")
            x = pd.DataFrame({"Code": f["Code"], "FY": f[fy], "Disc": f["DiscDate"], "v": v, "kind": kind, "mon": mon, "actual": src})
            obs.append(x[x["v"].notna() & x["FY"].notna()])
    obs = pd.concat(obs, ignore_index=True)
    key = obs[["Code", "FY", "kind", "mon"]].drop_duplicates().reset_index(drop=True)
    fy = key["FY"]
    is_me = fy.dt.is_month_end
    rec = [(d - pd.DateOffset(months=int(mm))) for d, mm in zip(fy, key["mon"])]
    rec = pd.Series(rec)
    rec = rec.where(~is_me.values, rec + pd.offsets.MonthEnd(0))
    key["rec"] = rec.values
    ri = np.searchsorted(cal.values, key["rec"].values.astype("datetime64[ns]"), side="right") - 1      # 基準日以前の最後の営業日
    lag = np.where(key["rec"].values.astype("datetime64[ns]") < np.datetime64("2019-07-16"), 2, 1)
    exi = ri - lag                            # 権利落ち日 = 基準日(休日なら直前の営業日)の1営業日前(2019-07-16 より前は2営業日前)
    key["ex_i"] = exi
    key = key[(exi >= 1) & (exi < T) & (key["rec"] >= cal[0]) & (key["rec"] <= cal[-1] + pd.Timedelta(days=5))].copy()
    key["ex_date"] = cal[key["ex_i"].values]
    o = obs.merge(key, on=["Code", "FY", "kind", "mon"])
    fc = o[(o["actual"] == 0) & (o["Disc"] < o["ex_date"])].sort_values("Disc").groupby(["Code", "FY", "kind"]).tail(1)
    ac = o[o["actual"] == 1].sort_values("Disc").groupby(["Code", "FY", "kind"]).head(1)
    dv = key.merge(fc[["Code", "FY", "kind", "v"]], on=["Code", "FY", "kind"], how="left").merge(
        ac[["Code", "FY", "kind", "v"]].rename(columns={"v": "va"}), on=["Code", "FY", "kind"], how="left")
    dv["src"] = np.where(dv["v"].notna(), "予想", "実績")
    dv["amt"] = dv["v"].fillna(dv["va"])
    dv = dv[dv["amt"] > 0].copy()
    j = cidx.get_indexer(dv["Code"]); dv = dv[j >= 0].copy(); j = j[j >= 0]
    px = Cf[dv["ex_i"].values - 1, j]
    dv["px"] = px; dv["yld_raw"] = dv["amt"] / dv["px"]
    dv = dv[np.isfinite(dv["yld_raw"])].copy()
    dv["yld"] = dv["yld_raw"].clip(upper=DIV_CAP)
    DY = np.zeros((T, N), np.float32)
    np.add.at(DY, (dv["ex_i"].values, cidx.get_indexer(dv["Code"])), dv["yld"].values.astype(np.float32))
    dv.drop(columns=["v", "va"]).to_parquet(SH / "div_events.parquet")

    for k, v in dict(AC=ACf, C=Cf.astype(np.float32), R=R, TV20=TV20, MC=MC.astype(np.float32), UL=UL, LL=LL, TRD=TRD, MR=MR, CM=CM, GY=GY,
                     MGN_OK=MGN_OK, DY=DY, RB=RB, TPX=tp, FIRST=first, LAST=last).items():
        np.save(PXD / f"{k}.npy", v)
    pd.Series(cal).to_frame("date").to_parquet(PXD / "cal.parquet")
    (PXD / "codes.json").write_text(json.dumps(codes))
    yr = cal.year.values
    print("panel", T, N, cal[0].date(), cal[-1].date())
    print("配当イベント", len(dv), "打ち切り", int((dv["yld_raw"] > DIV_CAP).sum()), "予想/実績", dv["src"].value_counts().to_dict())
    for y in (2018, 2022, 2025):
        mk = yr == y; live = TRD[mk].any(0) & CM[mk].any(0)
        print(y, "普通株", int(live.sum()), "年間配当利回り平均", float(DY[mk][:, live].sum(0).mean()), "貸借割合(年末)", float((MR[mk][-1][live] == 2).mean()),
              "逆日歩フラグ割合(貸借内, 年末)", float(GY[mk][-1][live & (MR[mk][-1] == 2)].mean()), "信用残あり", float(MGN_OK[mk][-1][live].mean()))


class Panel:
    def __init__(self):
        self.cal = pd.DatetimeIndex(pd.read_parquet(PXD / "cal.parquet")["date"])
        self.codes = json.loads((PXD / "codes.json").read_text())
        self.T, self.N = len(self.cal), len(self.codes)
        self._c = {}

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = np.load(PXD / f"{k}.npy")
        return self._c[k]


if __name__ == "__main__":
    build()
