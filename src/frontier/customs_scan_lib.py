"""customs-scan v2 の共通部品(系列行列、前年同期比、会社の四半期、母集団)。仕様: docs/experiments.md。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import FD, ROOT

OUT = FD / "customs_scan"
JQ = ROOT / "data" / "jquants"
LEARN_END = pd.Timestamp("2021-12-31 23:59")
CONF_END = pd.Timestamp("2024-12-31 23:59")
M0 = 2015 * 12  # 月の通し番号の原点(2015-01 = 0)


def mi(ym) -> np.ndarray:
    ym = np.asarray(ym)
    return (ym // 100) * 12 + (ym % 100 - 1) - M0


def ym_of(i) -> np.ndarray:
    i = np.asarray(i) + M0
    return (i // 12) * 100 + i % 12 + 1


def period_of(ts) -> str:
    return "学習" if ts <= LEARN_END else ("確認" if ts <= CONF_END else "最終")


class Series:
    """候補系列の月次行列 M[月, 系列](千円)。keys = 'custom|hs'。"""

    def __init__(self, w1ym: int = 202109, maxzero: int = 2) -> None:
        s = pd.read_parquet(OUT / "series_long.parquet")
        s["m"] = mi(s.ym.values)
        self.T = int(s.m.max()) + 1
        w0, w1 = mi(201701), mi(w1ym)
        self.w0, self.w1 = w0, w1
        win = s[(s.m >= w0) & (s.m <= w1) & (s.value_kyen > 0)]
        st = win.groupby(["custom", "hs"]).value_kyen.agg(["size", "sum"])
        nmon = w1 - w0 + 1
        ok = st[(st["size"] >= nmon - maxzero) & (st["sum"] / nmon * 12 >= 100_000)].index
        s = s.set_index(["custom", "hs"]).loc[ok].reset_index()
        s["key"] = s.custom + "|" + s.hs
        self.keys = np.array(sorted(s.key.unique()))
        kidx = pd.Series(np.arange(len(self.keys)), index=self.keys)
        M = np.zeros((self.T, len(self.keys)))
        M[s.m.values, kidx[s.key].values] = s.value_kyen.values
        self.M = M
        self.custom = np.array([k.split("|")[0] for k in self.keys])
        self.hs = np.array([k.split("|")[1] for k in self.keys])
        self.hs2 = np.array([h[:2] for h in self.hs])
        self.grp = np.array([c + "|" + h[:4] for c, h in zip(self.custom, self.hs)])  # 同じ官署×HS4 は1本だけ
        t = pd.read_parquet(OUT / "total_monthly.parquet")
        self.total = np.zeros(self.T)
        self.total[mi(t.ym.values)] = t.total_kyen.values
        ch = set(pd.read_csv(OUT / "hs6_changed_2022.csv", dtype=str).hs6)
        # HS2022 改正: 改正のあった HS6 は、2022年の月が絡む前年比(窓の末月 2022-01〜2023-02)で親 HS4 を使う
        self.parent = np.arange(len(self.keys))
        for j, (c, h) in enumerate(zip(self.custom, self.hs)):
            if len(h) == 6 and h in ch:
                p = c + "|" + h[:4]
                if p in kidx.index:
                    self.parent[j] = kidx[p]
        self.kidx = kidx
        self.sub0, self.sub1 = mi(202201), mi(202302)

    def cols(self, js, t_end: int):
        """窓の末月 t_end のとき実際に使う列(HS 改正の置き換え込み)。"""
        js = np.asarray(js)
        return self.parent[js] if self.sub0 <= t_end <= self.sub1 else js

    def yoy_full(self) -> np.ndarray:
        """x[t, j] = log(3か月合計 ÷ 前年の同じ3か月)(±1 打ち切り)。t は窓の末月。"""
        c = np.cumsum(np.vstack([np.zeros((1, self.M.shape[1])), self.M]), axis=0)
        s3 = np.full_like(self.M, np.nan)
        s3[2:] = c[3:] - c[:-3]
        x = np.full_like(self.M, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            x[12:] = np.log(s3[12:] / s3[:-12])
            for t in range(max(self.sub0, 12), min(self.sub1, self.T - 1) + 1):
                x[t] = np.log(s3[t, self.parent] / s3[t - 12, self.parent])
        x[~np.isfinite(x)] = np.nan
        self.s3 = s3
        return np.clip(x, -1, 1)

    def total_yoy(self) -> np.ndarray:
        c = np.concatenate([[0], np.cumsum(self.total)])
        s3 = np.full(self.T, np.nan)
        s3[2:] = c[3:] - c[:-3]
        x = np.full(self.T, np.nan)
        x[12:] = np.log(s3[12:] / s3[:-12])
        return x

    def combo(self, js, lags, t_end: int, avail: int | None = None):
        """採用系列の合計(系列ごとの lag)の当年・前年の合計と使えた月数。avail = 使える最新月(通し番号)。"""
        cur = base = 0.0
        nm = 3
        for j, lg in zip(js, lags):
            te = t_end - lg
            months = [m for m in (te - 2, te - 1, te) if (avail is None or m <= avail) and m < self.T]
            nm = min(nm, len(months))
            jj = self.cols([j], te)[0]
            for m in months:
                cur += self.M[m, jj]
                base += self.M[m - 12, jj]
        return cur, base, nm

    def combo_x(self, js, lags, t_end: int, avail: int | None = None, min_months: int = 3) -> float:
        cur, base, nm = self.combo(js, lags, t_end, avail)
        if nm < min_months or cur <= 0 or base <= 0:
            return np.nan
        return float(np.clip(np.log(cur / base), -1, 1))


def sector_table() -> dict[str, set[str]]:
    t = pd.read_csv(ROOT / "src" / "frontier" / "customs_scan_s33_hs2.csv", dtype=str)
    return {r.s33: set(r.hs2.split()) for r in t.itertuples()}


def universe() -> pd.DataFrame:
    """学習期間末の銘柄一覧で対応表の業種にある会社(Code, CoName, S33, S33Nm)。"""
    m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "CoName", "S33", "S33Nm"])
    m = m[m.Date <= "2021-12-31"].sort_values("Date").drop_duplicates("Code", keep="last")
    return m[m.S33.isin(set(sector_table()))].reset_index(drop=True)


def quarters() -> pd.DataFrame:
    q = pd.read_parquet(OUT / "quarters.parquet")
    q["t"] = mi(q.ymend.values)
    return q


def common_factor(q: pd.DataFrame, uni_codes) -> pd.Series:
    """期末月ごとの母集団の g の中央値(30社未満の期末月は最も近い暦四半期末の値)。index = ymend。"""
    u = q[q.Code.isin(set(uni_codes)) & q.g.notna()]
    st = u.groupby("ymend").g.agg(["median", "size"])
    big = st[(st["size"] >= 30) & (st.index % 100 % 3 == 0)]["median"]
    out = {}
    bt = mi(big.index.values)
    for ym in st.index:
        if st.loc[ym, "size"] >= 30:
            out[ym] = st.loc[ym, "median"]
        else:
            d = np.abs(bt - mi(ym))
            out[ym] = big.iloc[int(np.argmin(d))]
    return pd.Series(out)
