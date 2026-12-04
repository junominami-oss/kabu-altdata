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


SHOKAN = """
(2026-12-04 記。重なりは月次10か月・四半期2期だけなので、以下は見たままの記述で、関係の有無は主張しない。)

- **水準は近いが、月ごとの動きは合っていない。** 2026年の入荷/日の前年同月比は +8〜+29%、月次売上(全店)は +10〜+24% で、伸びの大きさは同程度。
  しかし月ごとに並べると対応していない: 売上が最も強かった 2026-05(全店 123.7%)は入荷の伸びが最も低く(107.6%)、
  売上の伸びが高い5か月と低い5か月で入荷の前年比の平均はほぼ同じ(117.2% と 120.2%、むしろ逆)。
  **この10か月を見る限り、入荷点数の前年比から同じ月の月次売上を言い当てることはできていない。**
  理由の候補: 測っているのは衣料 EC の出品点数で売上の主体は総合リユース店舗/入荷は「仕入れ」で売上は「販売」なので時間差がある/
  出品対象店舗の拡大(店舗数は1年で約230→250)が入荷の伸びに混ざる。時間差(入荷→翌月以降の売上)は月数が足りず見ていない。
- **値下げが入荷より速く増えている。** 値下げ÷入荷の前年比は 2026年1〜3月は 95〜99% だったが、4月以降は 8月を除いて 107〜119%、
  10月 118.6%、11月 115.7%。値下げ点数そのものは 10月 +42.9%、11月 +49.3%、12月の最初の3日は前年の約2倍。
  在庫が重くなって値下げを増やしているのか、値下げの運用(頻度・対象)を変えただけなのかは、この数字だけでは分からない。
  確かめる先は 3Q決算(2027年1月中旬)の粗利率と棚卸資産。**いま最も気になる観測はこれ**(悪い方向の可能性がある)。
- **四半期**: 入荷の前年同期比 117.6%・117.8% に対し連結売上 116.4%・114.1%。2期だけで、近いのは偶然の範囲。
  2026年9〜11月期は入荷 121.7%、値下げ 142.1%(連結売上は1月中旬に開示)。
- **曜日**: 日曜が少ない(入荷 1,743点、平日は 2,050〜2,260点。値下げ 1,459点、金曜が最多 2,495点)。
  祝日と年末年始は極端に少ない(1/1〜1/2 は入荷 200点前後、値下げ 100〜500点。祝日の月曜も 400〜1,000点)。
  → 月の途中で前年と比べるときは、同じ日付ではなく曜日をそろえる(364日前)。日曜・祝日の数が違う月は前年比が数%ずれる。
- **月内**: 入荷は月内でほぼ一定。値下げは月の前半(1〜10日)が多く、21〜25日が少ない。月初3日だけで月全体を推し量ると値下げを過大に見る。
- **季節**: 入荷は 6〜7月が山、1〜2月と8月が谷。値下げは 6〜7月(夏物)と 10〜12月(秋冬物・年末)が山。
  10〜12月に値下げ÷入荷が1を超えるのは前年も同じ(2025年 1.02→1.17→1.25)で、今年(1.21→1.35)は同じ形のまま水準が上がっている。
- **11月分の月次(2026-12-09 前後)の前に記録しておく観測**: 11月の入荷/日は前年比 +29.1%(2026年で最大)、値下げ/日は +49.3%。
  上のとおり入荷の前年比と同月の売上は対応してこなかったので、これを「11月の月次は強い」という予想には使わない。開示後に1行足して対応を見続ける。
"""

if __name__ == "__main__":
    sys.exit(main(SHOKAN))
