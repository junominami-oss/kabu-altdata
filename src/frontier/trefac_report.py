"""トレファク(3093)の日次 入荷・値下げ点数(自前測定 M5)を月次に集計し、会社の月次売上概況・四半期売上と並べる。

出力: reports/frontier-trefac.md(表は毎回作り直す。所感は SHOKAN に手で書いたもの)
入力: snapshots/frontier/inventory/trefac_daily.csv(日次)、trefac_monthly_disclosed.csv(月次開示の前年同月比。手入力)、
      data/jquants/fins_summary.parquet(四半期の連結売上。あれば読むだけ)
重なる月数が少ないので、相関などの統計量は出さない(並べて眺めるための表)。
使い方: python -m src.frontier.trefac_report
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "snapshots" / "frontier" / "inventory"
OUT = ROOT / "reports" / "frontier-trefac.md"
WD = "月火水木金土日"


def f0(v):
    return "" if pd.isna(v) else f"{v:,.0f}"


def yo(v):
    return "" if pd.isna(v) else f"{v:.1f}%"


def main(shokan: str = "") -> int:
    d = pd.read_csv(INV / "trefac_daily.csv", parse_dates=["date"]).sort_values("date")
    d["m"] = d.date.dt.to_period("M")
    g = d.groupby("m").agg(days=("date", "count"), arrive=("arrive", "sum"), markdown=("markdown", "sum"),
                           a_day=("arrive", "mean"), m_day=("markdown", "mean"))
    g["dim"] = g.index.days_in_month
    g["full"] = g.days >= 0.9 * g.dim
    g["ratio"] = g.markdown / g.arrive
    for c in ("a_day", "m_day", "ratio"):
        prev = pd.Series({m: (g[c][m - 12] if (m - 12) in g.index and g.full[m - 12] and g.full[m] else float("nan"))
                          for m in g.index})
        g[c + "_yoy"] = g[c] / prev * 100
    dis = pd.read_csv(INV / "trefac_monthly_disclosed.csv")
    dis["m"] = pd.PeriodIndex(dis.month, freq="M")
    g = g.join(dis.set_index("m")[["all_yoy", "same_yoy"]])
    last = d.date.max()
    L = ["# トレファク(3093) 日次の入荷・値下げ点数と、月次売上・四半期売上の突き合わせ", "",
         f"データ: www.trefac.jp `/newarrival/` に会社が出している日次の「N点入荷しました」「N点値下げしました」"
         f"({d.date.min().date()}〜{last.date()}、{len(d)}日。欠けた日 {len(pd.date_range(d.date.min(), last).difference(d.date))})。"
         "衣料・服飾 EC(TREFAC FASHION)の出品点数で、会社全体の売上の主体は総合リユース店舗。", "",
         "**重なる月数が少ないので、以下は並べて眺めるための表と所感で、統計的な主張はしない。**", "",
         "## 1. 月別の合計と前年同月比、会社の月次売上概況(単体・前年同月比)", "",
         "前年同月比は「1日あたり点数」の比(両年とも日数の9割以上が取れた月だけ)。月次売上は全店/既存店の前年同月比(%)。", "",
         "| 月 | 日数 | 入荷 合計 | 値下げ 合計 | 入荷/日 | 値下げ/日 | 値下げ÷入荷 | 入荷/日 前年比 | 値下げ/日 前年比 | 値下げ÷入荷 前年比 | 月次売上 全店 | 既存店 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in g.iterrows():
        L.append(f"| {m}{'' if r.full else '(一部)'} | {r.days:.0f} | {f0(r.arrive)} | {f0(r.markdown)} | {f0(r.a_day)} | {f0(r.m_day)} | "
                 f"{r.ratio:.2f} | {yo(r.a_day_yoy)} | {yo(r.m_day_yoy)} | {yo(r.ratio_yoy)} | {yo(r.all_yoy)} | {yo(r.same_yoy)} |")
    both = g.dropna(subset=["a_day_yoy", "all_yoy"])
    L += ["", f"自前の前年同月比と月次売上の前年同月比が両方ある月: **{len(both)}か月**"
              + (f"({both.index.min()}〜{both.index.max()})" if len(both) else "") + "。", ""]
    if len(both) >= 3:
        hi = both[both.all_yoy >= both.all_yoy.median()]
        lo = both[both.all_yoy < both.all_yoy.median()]
        L += ["月次売上(全店)の前年同月比が中央値以上の月と未満の月で、自前の指標の平均を並べただけの表(検定はしない):", "",
              "| 区分 | 月数 | 全店 前年比 平均 | 入荷/日 前年比 平均 | 値下げ/日 前年比 平均 | 値下げ÷入荷 前年比 平均 |", "|---|---|---|---|---|---|"]
        for nm, x in (("売上の伸びが高い月", hi), ("売上の伸びが低い月", lo)):
            L.append(f"| {nm} | {len(x)} | {yo(x.all_yoy.mean())} | {yo(x.a_day_yoy.mean())} | {yo(x.m_day_yoy.mean())} | {yo(x.ratio_yoy.mean())} |")
        L.append("")
    # 四半期(2月決算: 3-5, 6-8, 9-11, 12-2)
    L += ["## 2. 四半期(2月決算)の合計と、連結売上(J-Quants の決算短信サマリー)", ""]
    d["fq"] = (d.date - pd.DateOffset(months=2)).dt.to_period("Q")  # 3-5月→Q1
    q = d.groupby("fq").agg(days=("date", "count"), arrive=("arrive", "sum"), markdown=("markdown", "sum"),
                            start=("date", "min"), end=("date", "max"))
    q["label"] = [f"{(e + pd.offsets.MonthEnd(0)).strftime('%Y-%m')}期末の四半期" for e in q.end]
    q["qend"] = [(pd.Timestamp(p.end_time.date()) + pd.DateOffset(months=2) + pd.offsets.MonthEnd(0)).normalize() for p in q.index]
    q["full"] = q.days >= 85
    sales = {}
    fp = ROOT / "data" / "jquants" / "fins_summary.parquet"
    if fp.exists():
        f = pd.read_parquet(fp, columns=["DiscDate", "Code", "DocType", "CurPerType", "CurPerEn", "Sales"])
        f = f[(f.Code.astype(str).str[:4] == "3093") & f.Sales.notna() & f.DocType.str.contains("FinancialStatements")]
        f = f.sort_values("DiscDate").drop_duplicates("CurPerEn", keep="last")
        f["CurPerEn"] = pd.to_datetime(f.CurPerEn)
        cum = f.set_index("CurPerEn").Sales
        typ = f.set_index("CurPerEn").CurPerType
        for e in cum.index:
            prev = e - pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
            sales[e] = cum[e] if typ[e] == "1Q" else (cum[e] - cum[prev] if prev in cum.index else float("nan"))
    L += ["| 四半期(期末月) | 日数 | 入荷 合計 | 値下げ 合計 | 値下げ÷入荷 | 入荷 前年同期比 | 値下げ 前年同期比 | 連結売上(億円) | 連結売上 前年同期比 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, r in q.iterrows():
        pv = q.loc[p - 4] if (p - 4) in q.index else None
        ok = pv is not None and r.full and pv.full
        s, s0 = sales.get(r.qend, float("nan")), sales.get(r.qend - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0), float("nan"))
        L.append(f"| {r.qend.strftime('%Y-%m')}{'' if r.full else '(一部)'} | {r.days} | {f0(r.arrive)} | {f0(r.markdown)} | {r.markdown / r.arrive:.2f} | "
                 f"{yo(r.arrive / pv.arrive * 100) if ok else ''} | {yo(r.markdown / pv.markdown * 100) if ok else ''} | "
                 f"{'' if pd.isna(s) else f'{s / 1e8:.1f}'} | {yo(s / s0 * 100) if s == s and s0 == s0 else ''} |")
    # 癖
    d["wd"] = d.date.dt.dayofweek
    w = d.groupby("wd")[["arrive", "markdown"]].mean()
    L += ["", "## 3. 曜日・月内・季節の癖", "", "曜日別の平均(点/日):", "", "| | " + " | ".join(WD) + " |", "|---|" + "---|" * 7,
          "| 入荷 | " + " | ".join(f0(w.arrive.get(i)) for i in range(7)) + " |",
          "| 値下げ | " + " | ".join(f0(w.markdown.get(i)) for i in range(7)) + " |", ""]
    d["dom"] = pd.cut(d.date.dt.day, [0, 5, 10, 15, 20, 25, 31], labels=["1-5日", "6-10日", "11-15日", "16-20日", "21-25日", "26日-月末"])
    z = d.groupby("dom", observed=True)[["arrive", "markdown"]].mean()
    L += ["月内の位置別の平均(点/日):", "", "| | " + " | ".join(z.index) + " |", "|---|" + "---|" * len(z),
          "| 入荷 | " + " | ".join(f0(v) for v in z.arrive) + " |", "| 値下げ | " + " | ".join(f0(v) for v in z.markdown) + " |", ""]
    d["moy"] = d.date.dt.month
    s = d.groupby("moy").agg(n=("date", "count"), arrive=("arrive", "mean"), markdown=("markdown", "mean"))
    L += ["暦月別の平均(点/日。全年をまとめたもの):", "", "| 月 | " + " | ".join(f"{i}月" for i in s.index) + " |", "|---|" + "---|" * len(s),
          "| 日数 | " + " | ".join(str(v) for v in s.n) + " |",
          "| 入荷 | " + " | ".join(f0(v) for v in s.arrive) + " |", "| 値下げ | " + " | ".join(f0(v) for v in s.markdown) + " |", ""]
    for col, nm in (("markdown", "値下げ"), ("arrive", "入荷")):
        t = d.nlargest(10, col)
        L.append(f"{nm}点数の多い日 上位10: " + "、".join(f"{r.date.date()}({WD[r.wd]}){getattr(r, col):,.0f}" for r in t.itertuples()))
        t = d.nsmallest(10, col)
        L.append(f"{nm}点数の少ない日 下位10: " + "、".join(f"{r.date.date()}({WD[r.wd]}){getattr(r, col):,.0f}" for r in t.itertuples()))
        L.append("")
    if shokan:
        L += ["## 4. 所感(手書き)", "", shokan.strip(), ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} を作成({len(d)}日、月次 {len(g)}、重なり {len(both)}か月)")
    return 0


SHOKAN = ""

if __name__ == "__main__":
    sys.exit(main(SHOKAN))
