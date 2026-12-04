"""フロンティア検証の共通部品(期間区分、打ち切り、日付クラスタの t値、価格の読み込みキャッシュ)。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FD = ROOT / "data" / "frontier"
PERIODS = {"学習": (2012, 2019), "確認": (2020, 2023), "最終": (2024, 2026)}
SIZES = ["1億円未満", "1〜10億円", "10億円以上"]
COST1 = {"1億円未満": 0.005, "1〜10億円": 0.003, "10億円以上": 0.001}


def period_of(year: int) -> str:
    for k, (a, b) in PERIODS.items():
        if a <= year <= b:
            return k
    return ""


def size_of(tv20) -> pd.Series:
    tv = pd.Series(tv20, dtype=float)
    return pd.Series(np.where(tv.isna(), None, np.where(tv < 1e8, SIZES[0], np.where(tv < 1e9, SIZES[1], SIZES[2]))), index=tv.index)


def wins(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return s.clip(lo, hi)


def cmean(y, cl) -> tuple[float, float, int]:
    """平均と日付クラスタの t値。"""
    d = pd.DataFrame({"y": np.asarray(y, float), "c": np.asarray(cl)}).dropna()
    n = len(d)
    if n < 5:
        return (np.nan, np.nan, n)
    m = d.y.mean()
    g = (d.y - m).groupby(d.c).sum()
    G = len(g)
    se = np.sqrt((g ** 2).sum()) / n * np.sqrt(G / max(G - 1, 1))
    return (m, m / se if se > 0 else np.nan, n)


def cdiff(y, x, cl) -> tuple[float, float, int, int]:
    """x(0/1)による平均の差(1−0)と日付クラスタの t値。"""
    d = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float), "c": np.asarray(cl)}).dropna()
    n1, n0 = int((d.x == 1).sum()), int((d.x == 0).sum())
    if n1 < 5 or n0 < 5:
        return (np.nan, np.nan, n1, n0)
    X = np.column_stack([np.ones(len(d)), d.x.values])
    b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]
    e = d.y.values - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    sc = pd.DataFrame(X * e[:, None]).groupby(d.c.values).sum().values
    G = len(sc)
    V = XtXi @ (sc.T @ sc) @ XtXi * (G / max(G - 1, 1))
    return (b[1], b[1] / np.sqrt(V[1, 1]), n1, n0)


def pct(v, d=2) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:+.{d}f}%"


def tf(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def prices():
    """(cal, AO, AC, TV20)。基準検証の load_prices をそのまま使い、結果をキャッシュする。"""
    p = FD / "px_cache.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    from src.research.baseline_revision_drift import load_prices
    cal, AO, AC, TV20, BAD, info = load_prices()
    AC = AC.where(~BAD.reindex(columns=AC.columns).fillna(False).astype(bool))
    out = (pd.DatetimeIndex(cal), AO.astype("float32"), AC.astype("float32"), TV20.astype("float32"))
    FD.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(p, "wb"))
    return out
