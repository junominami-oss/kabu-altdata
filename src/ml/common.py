"""ml-v2 共通: パス、価格行列(キャッシュ)、値幅制限、期間区分。

価格行列は data/ml/px/*.npy(営業日 T × 銘柄 N)。株価を取り直したら data/ml/px を消して作り直す。
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ML = DATA / "ml"
PXD = ML / "px"
WIDE = ML / "wide"          # 特徴量: 1特徴量 = 1ファイル(T×N float32)
PRED = ML / "preds"
BENCH_ETFS = ["1306", "1305", "1308", "1348", "1475"]
HORIZONS = [5, 20, 60]
MIN_HIST = 250
TUNE_YEARS = list(range(2016, 2022))
CONF_YEARS = [2022, 2023, 2024]
HOLD_YEARS = [2025, 2026]
HOLD_START = pd.Timestamp("2025-01-01")
COST_BINS = [1e8, 1e9]
COST_VALS = np.array([0.005, 0.003, 0.001])
LIQ_LABELS = ["1億円未満", "1〜10億円", "10億円以上"]

_LIMITS = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500),
           (5000, 700), (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000),
           (70000, 10000), (100000, 15000), (150000, 30000), (200000, 40000), (300000, 50000), (500000, 70000),
           (700000, 100000), (1000000, 150000), (1500000, 300000), (np.inf, 400000)]


def limit_width(prev_raw: np.ndarray) -> np.ndarray:
    """東証の制限値幅(前日終値 → 上下の幅)。"""
    edges = np.array([a for a, _ in _LIMITS]); w = np.array([b for _, b in _LIMITS], dtype=float)
    idx = np.searchsorted(edges, np.nan_to_num(prev_raw, nan=0.0), side="right")
    return w[np.minimum(idx, len(w) - 1)]


def build_px():
    PXD.mkdir(parents=True, exist_ok=True)
    pdir = DATA / "prices" / "daily"
    bench = pd.read_parquet(pdir / "1306.parquet").set_index("date")
    cal = bench.index[bench["open"].notna() & (bench["volume"].fillna(0) > 0)]
    listed = pd.read_parquet(DATA / "universe" / "listed.parquet").drop_duplicates("code").set_index("code")
    files = sorted(pdir.glob("*.parquet"))
    stocks = [f.stem for f in files if f.stem not in BENCH_ETFS and f.stem in listed.index
              and "内国株式" in listed.loc[f.stem, "market"]]
    T, N = len(cal), len(stocks)
    mats = {k: np.full((T, N), np.nan, dtype=np.float64) for k in ["AO", "AC", "AH", "AL", "RAW", "VOL", "TV"]}
    TRD = np.zeros((T, N), dtype=bool)

    def one(code):
        d = pd.read_parquet(pdir / f"{code}.parquet").set_index("date")
        d = d[~d.index.duplicated()].reindex(cal)
        fadj = d["adjclose"] / d["close"]
        traded = d["open"].notna() & (d["volume"].fillna(0) > 0)
        first, last = d["adjclose"].first_valid_index(), d["adjclose"].last_valid_index()
        c = d["adjclose"].ffill()
        tv = (d["close"] * d["volume"]).fillna(0.0)
        if first is not None:
            c[c.index > last] = np.nan
            tv[(tv.index < first) | (tv.index > last)] = np.nan
        # 分割調整を戻した実際の株価
        raw = d["close"].ffill().copy()
        ca = DATA / "prices" / "corp_actions" / f"{code}.json"
        if ca.exists():
            for s in json.loads(ca.read_text()).get("splits", []):
                sd = pd.Timestamp(s["date"], unit="s").normalize()
                ratio = s["numerator"] / s["denominator"]
                if ratio > 0:
                    raw[raw.index < sd] *= ratio
        return dict(AO=(d["open"] * fadj).where(traded), AC=c, AH=(d["high"] * fadj).where(traded),
                    AL=(d["low"] * fadj).where(traded), RAW=raw, VOL=d["volume"].where(traded, 0.0), TV=tv), traded

    for j, code in enumerate(stocks):
        m, tr = one(code)
        for k in mats:
            mats[k][:, j] = m[k].values
        TRD[:, j] = tr.values
    # ベンチマーク(ETF 5本の日次リターン中央値)
    cc, on = [], []
    for e in BENCH_ETFS:
        m, _ = one(e)
        cc.append(m["AC"] / m["AC"].shift() - 1); on.append(m["AO"] / m["AC"].shift() - 1)
    cc, on = pd.concat(cc, axis=1, keys=BENCH_ETFS), pd.concat(on, axis=1, keys=BENCH_ETFS)
    ok = (cc.abs() < 0.2) & (on.abs() < 0.2)
    cc_m, on_m = cc.where(ok).median(axis=1).fillna(0.0), on.where(ok).median(axis=1).fillna(0.0)
    bc = (1 + cc_m).cumprod().values
    bo = np.r_[1.0, bc[:-1]] * (1 + on_m.values)
    r = mats["AC"] / np.vstack([np.full((1, N), np.nan), mats["AC"][:-1]]) - 1
    BAD = (r > 1.0) | (r < -0.5)
    for k, v in mats.items():
        np.save(PXD / f"{k}.npy", v)
    np.save(PXD / "TRD.npy", TRD); np.save(PXD / "BAD.npy", BAD)
    np.save(PXD / "BC.npy", bc); np.save(PXD / "BO.npy", bo)
    pd.Series(cal).to_frame("date").to_parquet(PXD / "cal.parquet")
    meta = listed.loc[stocks, ["name", "market", "sector33_code", "sector33"]].reset_index()
    meta.to_parquet(PXD / "meta.parquet")
    print("px built", T, N, "bad days", int(BAD.sum()))


class PX:
    """価格行列の入れ物(必要なものだけ読み込む)。"""
    def __init__(self):
        if not (PXD / "meta.parquet").exists():
            build_px()
        self.cal = pd.DatetimeIndex(pd.read_parquet(PXD / "cal.parquet")["date"])
        self.meta = pd.read_parquet(PXD / "meta.parquet")
        self.codes = self.meta["code"].tolist()
        self.T, self.N = len(self.cal), len(self.codes)
        self._c = {}

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = np.load(PXD / f"{k}.npy")
        return self._c[k]

    def drop(self, *ks):
        for k in ks:
            self._c.pop(k, None)


def wide_save(name: str, arr: np.ndarray):
    WIDE.mkdir(parents=True, exist_ok=True)
    np.save(WIDE / f"{name}.npy", np.asarray(arr, dtype=np.float32))


def wide_load(name: str, mmap=True):
    return np.load(WIDE / f"{name}.npy", mmap_mode="r" if mmap else None)


def week_ends(cal: pd.DatetimeIndex) -> np.ndarray:
    """各週の最終営業日の位置"""
    wk = cal.isocalendar().year.values * 100 + cal.isocalendar().week.values
    return np.where(np.r_[wk[1:] != wk[:-1], True])[0]


def month_ends(cal: pd.DatetimeIndex) -> np.ndarray:
    ym = cal.year * 100 + cal.month
    return np.where(np.r_[ym[1:] != ym[:-1], True])[0]


if __name__ == "__main__":
    build_px()
