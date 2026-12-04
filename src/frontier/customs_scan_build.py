"""customs-scan v2 の下ごしらえ(仕様: docs/experiments.md「税関官署別×品目 → 個別企業 第2弾」)。

1) 官署×HS6 / 官署×HS4 の月次輸出額(国は合算)と、日本の輸出総額、HS2022 改正のあった HS6 の一覧
2) 会社の単四半期売上と前年同期比(J-Quants 決算サマリー、最初の開示)
出力: data/frontier/customs_scan/{series_long.parquet, total_monthly.parquet, hs6_changed_2022.csv, quarters.parquet}
使い方: python -m src.frontier.customs_scan_build
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import FD, ROOT

OUT = FD / "customs_scan"
TC = FD / "trade_customs" / "long"
JQ = ROOT / "data" / "jquants"


def build_series() -> None:
    parts, tot, sets = [], [], {}
    for f in sorted(TC.glob("exp_*.parquet")):
        y = int(f.stem.split("_")[1])
        if y < 2015:
            continue
        d = pd.read_parquet(f, columns=["custom", "code", "ym", "value_kyen"])
        tot.append(d.groupby("ym").value_kyen.sum())
        d = d[~d.code.str.startswith("00")]
        if y in (2021, 2022):
            sets[y] = d.groupby(d.code.str[:6]).code.agg(lambda s: frozenset(s.unique()))
        d["hs"] = d.code.str[:6]
        g6 = d.groupby(["custom", "hs", "ym"], as_index=False).value_kyen.sum()
        d["hs"] = d.code.str[:4]
        g4 = d.groupby(["custom", "hs", "ym"], as_index=False).value_kyen.sum()
        parts += [g6, g4]
        print(y, len(g6), len(g4), flush=True)
    s = pd.concat(parts, ignore_index=True)
    s["value_kyen"] = s.value_kyen.astype("int64")
    s.to_parquet(OUT / "series_long.parquet", index=False)
    pd.concat(tot).rename("total_kyen").reset_index().to_parquet(OUT / "total_monthly.parquet", index=False)
    a, b = sets[2021], sets[2022]
    allk = sorted(set(a.index) | set(b.index))
    ch = [k for k in allk if a.get(k) != b.get(k)]
    pd.DataFrame({"hs6": ch}).to_csv(OUT / "hs6_changed_2022.csv", index=False)
    print("HS6 数", len(allk), "うち 2021→2022 で配下9桁が変わったもの", len(ch))


def build_quarters() -> None:
    f = pd.read_parquet(JQ / "fins_summary.parquet", columns=["DiscDate", "DiscTime", "Code", "DocType", "CurPerType", "CurPerSt", "CurPerEn",
                                                              "CurFYSt", "CurFYEn", "Sales", "NCSales", "FSales", "FNCSales"])
    f = f[f.DocType.str.contains("FinancialStatements") & f.CurPerType.isin(["1Q", "2Q", "3Q", "FY"])].copy()
    f = f[~f.DocType.str.contains("REIT")]
    f["cons"] = f.Sales.notna()
    f["sales"] = f.Sales.where(f.cons, f.NCSales)
    f["fsales_stmt"] = f.FSales.where(f.cons, f.FNCSales)
    f = f[f.sales.notna() & (f.CurPerSt != "") & (f.CurPerEn != "")]
    f["ts"] = pd.to_datetime(f.DiscDate + " " + f.DiscTime.str[:5].where(f.DiscTime.str.len() >= 5, "15:00"), errors="coerce")
    st, en = pd.to_datetime(f.CurPerSt), pd.to_datetime(f.CurPerEn)
    f["months"] = np.round((en - st).dt.days / 30.44).astype(int)
    f = f[f.months.isin([3, 6, 9, 12]) & (f.CurPerSt == f.CurFYSt)]
    f["ymend"] = en.dt.year * 100 + en.dt.month
    f = f.sort_values("ts").drop_duplicates(["Code", "CurFYSt", "months"], keep="first")
    prev = f[["Code", "CurFYSt", "months", "sales", "cons"]].copy()
    prev["months"] += 3
    f = f.merge(prev.rename(columns={"sales": "cum_prev", "cons": "cons_prev"}), on=["Code", "CurFYSt", "months"], how="left")
    f["q_sales"] = np.where(f.months == 3, f.sales, np.where(f.cons_prev == f.cons, f.sales - f.cum_prev, np.nan))
    f.loc[f.q_sales <= 0, "q_sales"] = np.nan
    f = f.sort_values("ts").drop_duplicates(["Code", "ymend"], keep="first")
    ly = f[["Code", "ymend", "q_sales", "cons", "ts", "sales", "months", "CurFYEn"]].copy()
    ly["ymend"] += 100
    ly.columns = ["Code", "ymend", "q_sales_ly", "cons_ly", "ts_ly", "cum_ly", "months_ly", "fyen_ly"]
    f = f.merge(ly, on=["Code", "ymend"], how="left")
    ok = (f.cons_ly == f.cons) & f.q_sales.notna() & f.q_sales_ly.notna()
    f["g"] = np.where(ok, np.log(f.q_sales / f.q_sales_ly), np.nan).clip(-0.7, 0.7)
    f.to_parquet(OUT / "quarters.parquet", index=False)
    print("四半期行", len(f), "g あり", int(f.g.notna().sum()), "会社", f.Code.nunique())
    print(f[f.g.notna()].groupby(f.ymend // 100).size().to_string())
    print(f.groupby("months").size().to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_quarters()
    build_series()
