"""F2: 貿易統計の税関官署別×品目 → 個別企業(仕様は docs/experiments.md「フロンティア検証 第1弾」)。

使い方: python -m src.frontier.f2_customs [--final]
出力: data/frontier/f2_series.parquet(会社別の月次輸出系列)、reports/frontier-v1.f2.tables.md(--final は .final.md)
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from .common import COST1, FD, PERIODS, ROOT, cdiff, cmean, pct, period_of, prices, size_of, tf

TC = FD / "trade_customs" / "long"


def build_series() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "src" / "frontier" / "customs_company_map.csv", dtype=str)
    out = []
    for f in sorted(TC.glob("exp_*.parquet")):
        d = pd.read_parquet(f, columns=["custom", "code", "value_kyen", "ym"])
        d = d[d.custom.isin(set(m.custom3))]
        for r in m.itertuples():
            x = d[(d.custom == r.custom3) & d.code.str.startswith(r.hs_prefix)]
            if len(x):
                g = x.groupby("ym").value_kyen.sum().reset_index()
                g["stock"] = r.code
                out.append(g)
    s = pd.concat(out).groupby(["stock", "ym"], as_index=False).value_kyen.sum()
    yms = sorted(s.ym.unique())
    full = pd.MultiIndex.from_product([sorted(s.stock.unique()), yms], names=["stock", "ym"])
    s = s.set_index(["stock", "ym"]).reindex(full, fill_value=0).reset_index()
    s.to_parquet(FD / "f2_series.parquet", index=False)
    return s


def signals(s: pd.DataFrame) -> pd.DataFrame:
    """月 ym を最新月としたときの S と A(銘柄×ym)。"""
    w = s.pivot(index="ym", columns="stock", values="value_kyen").sort_index()
    s3 = w.rolling(3).sum()
    S = np.log(s3 / s3.shift(12)).where((s3 > 0) & (s3.shift(12) > 0)).clip(-1.5, 1.5)
    A = S - S.shift(3)
    o = S.stack().rename("S").to_frame().join(A.stack().rename("A")).reset_index()
    return o


def avail_month(dates: pd.DatetimeIndex) -> np.ndarray:
    """その日(の寄り前)までに使える最新の月(ym)。月 m は m+2 月の第1営業日から使える → 日付 d の月の2か月前。"""
    y, mo = dates.year.values, dates.month.values
    k = y * 12 + (mo - 1) - 2
    return (k // 12) * 100 + (k % 12) + 1


def terc(x: pd.Series, cuts) -> pd.Series:
    return pd.Series(np.where(x.isna(), np.nan, np.where(x <= cuts[0], 0, np.where(x <= cuts[1], 1, 2))), index=x.index)


def main(final: bool) -> None:
    s = build_series()
    sg = signals(s)
    m = pd.read_csv(ROOT / "src" / "frontier" / "customs_company_map.csv", dtype=str)
    conf = m.groupby("code").confidence.first()
    cal, AO, AC, TV20 = prices()
    periods = list(PERIODS) if final else ["学習", "確認"]
    L = []
    A_ = L.append
    A_(f"# F2 税関官署別×品目→個別企業 集計表({'最終期間を含む' if final else '学習・確認のみ'})\n")
    # 整合の確認
    A_("## データの確認\n")
    A_("| 年 | 税関別の合計(兆円) | 全国分の合計(兆円) | 差(千円) |\n|---|---|---|---|")
    for f in sorted(TC.glob("exp_*.parquet")):
        y = f.stem.split("_")[1]
        a = pd.read_parquet(f, columns=["value_kyen"]).value_kyen.sum()
        b = pd.read_parquet(ROOT / "data" / "drivers" / "trade" / "long" / "hs9_country" / f"exp_{y}.parquet", columns=["value_kyen"]).value_kyen.sum()
        A_(f"| {y} | {a/1e9:.4f} | {b/1e9:.4f} | {a-b:,} |")
    yr = s.assign(y=s.ym // 100).groupby(["stock", "y"]).value_kyen.sum().unstack() / 1e5
    A_("\n会社別の対応系列の年額(億円):\n")
    cols = [c for c in yr.columns if c in (2012, 2015, 2018, 2021, 2024, 2025)]
    A_("| コード | 会社 | 確度 | " + " | ".join(str(c) for c in cols) + " |\n|---|---|---|" + "---|" * len(cols))
    nm = m.groupby("code").company.first()
    for k in yr.index:
        A_(f"| {k} | {nm[k]} | {conf[k]} | " + " | ".join(f"{yr.loc[k, c]:,.0f}" for c in cols) + " |")

    # ---- F2-a / F2-b: 決算イベント
    ev = pd.read_parquet(ROOT / "data" / "research" / "pre_events.parquet",
                         columns=["code", "R", "P", "R_date", "first_pub", "tanshin", "y", "y_P5_R", "tv20"])
    ev = ev[ev.tanshin & ev.code.isin(set(m.code))].copy()
    assert (cal[ev.R.values] == pd.DatetimeIndex(ev.R_date)).all(), "カレンダー不一致"
    ev["year"] = pd.DatetimeIndex(ev.R_date).year
    ev["period"] = ev.year.map(period_of)
    ev["size3"] = size_of(ev.tv20.values).values
    ev["conf"] = ev.code.map(conf)
    for col, back in [("a", 0), ("b", 5)]:
        ent = cal[(ev.P.values - back).clip(0)]            # この日の引けで買う → この日の寄り前に使える月
        ev["ym_" + col] = avail_month(ent)
        ev = ev.merge(sg.rename(columns={"stock": "code", "ym": "ym_" + col, "S": "S_" + col, "A": "A_" + col}), on=["code", "ym_" + col], how="left")
    tr = ev[ev.period == "学習"]
    cuts = {c: tr["S_" + c].quantile([1 / 3, 2 / 3]).values for c in "ab"}
    A_(f"\n## F2-a / F2-b 決算イベント(対応24社の決算短信 {len(ev):,} 件、S のある件数 {int(ev.S_a.notna().sum()):,})\n")
    A_(f"三分位の境界は学習期間で固定: S ≤ {cuts['a'][0]:+.3f} / ≤ {cuts['a'][1]:+.3f} / それ以上。\n")
    A_("| 指標 | 対象 | 期間 | 件数(上位/下位) | 上位−下位 | t値 | 上位平均 | 下位平均 | 順位相関 |\n|---|---|---|---|---|---|---|---|---|")

    def ev_rows(label, d0, c, ycol, plist):
        for p in plist:
            d = d0[d0.period == p] if p != "全期間" else d0[d0.period.isin(periods)]
            t3 = terc(d["S_" + c], cuts[c])
            dd = d[t3.isin([0, 2])]
            x = (t3[dd.index] == 2).astype(float)
            df, tv, n1, n0 = cdiff(dd[ycol], x, dd["R_date"])
            ok = d[["S_" + c, ycol]].dropna()
            ic = ok["S_" + c].rank().corr(ok[ycol].rank()) if len(ok) > 10 else np.nan
            A_(f"| {label} | | {p} | {n1}/{n0} | {pct(df)} | {tf(tv)} | {pct(dd.loc[x==1, ycol].mean())} | {pct(dd.loc[x==0, ycol].mean())} | {tf(ic)} |")

    ev_rows("F2-a 前日引け→発表後最初の引け", ev, "a", "y", periods)
    ev_rows("F2-b 5営業日前引け→発表後最初の引け", ev, "b", "y_P5_R", periods)
    for cf in ["高", "中", "低"]:
        ev_rows(f"(副) F2-b 確度{cf}", ev[ev.conf == cf], "b", "y_P5_R", periods)
    ev_rows("(副) F2-b 混雑(マツダ・三菱自)を除く", ev[~ev.code.isin(["7261", "7211"])], "b", "y_P5_R", periods)

    # ---- F2-c / F2-d: 月次
    first = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first().values
    first = pd.DatetimeIndex(first)
    idx = cal.get_indexer(first)
    bo = AO["BENCH"].values
    rows = []
    codes = [c for c in sorted(set(m.code)) if c in AO.columns]
    for i in range(len(first) - 1):
        e, x = idx[i], idx[i + 1]
        ym = int(avail_month(first[i:i + 1])[0])
        for c in codes:
            o, o2 = AO[c].values[e], AO[c].values[x]
            if not (o > 0 and o2 > 0):
                continue
            rows.append({"date": first[i], "code": c, "ym": ym, "ret": (o2 / o - 1) - (bo[x] / bo[e] - 1), "tv20": TV20[c].values[e - 1]})
    mo = pd.DataFrame(rows).merge(sg.rename(columns={"stock": "code"}), on=["code", "ym"], how="left")
    mo["year"] = mo.date.dt.year
    mo["period"] = mo.year.map(period_of)
    mo["size3"] = size_of(mo.tv20.values).values
    mo["conf"] = mo.code.map(conf)
    mo.to_parquet(FD / "f2_monthly.parquet", index=False)

    def ls(d, key):
        out = []
        for dt, g in d.dropna(subset=[key, "ret"]).groupby("date"):
            if len(g) < 9:
                continue
            r = g[key].rank(pct=True)
            top, bot = g[r > 2 / 3], g[r <= 1 / 3]
            cost = top["size3"].map(COST1).astype(float).mean() * 2
            out.append({"date": dt, "top": top.ret.mean(), "bot": bot.ret.mean(), "n": len(g), "cost": cost})
        o = pd.DataFrame(out)
        if len(o):
            o["ls"] = o.top - o.bot
            o["year"] = o.date.dt.year
            o["period"] = o.year.map(period_of)
        return o

    def tstat(x):
        x = pd.Series(x).dropna()
        return (x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan, len(x))

    A_("\n## F2-c / F2-d 月次(各月第1営業日の寄り→翌月第1営業日の寄り、対TOPIX超過、銘柄横断の三分位)\n")
    A_("| 指標 | 対象 | 期間 | 月数 | 銘柄数(平均) | 上位−下位(月) | t値 | 上位の平均(月) | t値 | 上位 コスト控除後(毎月入替と仮定) | 下位の平均(月) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for key, lab in [("S", "F2-c S(前年比)"), ("A", "F2-d A(加速)")]:
        for sub, d in [("全24社", mo), ("確度 高・中", mo[mo.conf.isin(["高", "中"])]), ("混雑(マツダ・三菱自)を除く", mo[~mo.code.isin(["7261", "7211"])])]:
            o = ls(d, key)
            res[(key, sub)] = o
            for p in periods:
                q = o[o.period == p] if len(o) else o
                if not len(q):
                    A_(f"| {lab} | {sub} | {p} | 0 | | | | | | | |")
                    continue
                a, b, c = tstat(q.ls), tstat(q.top), tstat(q.bot)
                A_(f"| {lab} | {sub} | {p} | {a[2]} | {q.n.mean():.1f} | {pct(a[0])} | {tf(a[1])} | {pct(b[0])} | {tf(b[1])} | {pct(b[0] - q.cost.mean())} | {pct(c[0])} |")
    A_("\n### 年別(全24社)\n\n| 年 | 月数 | S: 上位−下位(月平均) | t | A: 上位−下位(月平均) | t | F2-b イベント 上位−下位 | 件数 |\n|---|---|---|---|---|---|---|---|")
    oS, oA = res[("S", "全24社")], res[("A", "全24社")]
    for y in sorted(oS.year.unique()):
        if period_of(y) not in periods:
            continue
        a, b = tstat(oS[oS.year == y].ls), tstat(oA[oA.year == y].ls)
        d = ev[ev.year == y]
        t3 = terc(d["S_b"], cuts["b"])
        dd = d[t3.isin([0, 2])]
        x = (t3[dd.index] == 2).astype(float)
        df = dd.loc[x == 1, "y_P5_R"].mean() - dd.loc[x == 0, "y_P5_R"].mean()
        A_(f"| {y} | {a[2]} | {pct(a[0])} | {tf(a[1])} | {pct(b[0])} | {tf(b[1])} | {pct(df)} | {int((x==1).sum())}/{int((x==0).sum())} |")
    A_("\n### 売買代金区分(月次の銘柄×月、S の上位三分位の平均)\n\n| 区分 | 期間 | 銘柄×月 | 平均超過(月) | コスト控除後 |\n|---|---|---|---|---|")
    d = mo.dropna(subset=["S", "ret"]).copy()
    d["r"] = d.groupby("date").S.rank(pct=True)
    for sz in COST1:
        for p in periods:
            g = d[(d.r > 2 / 3) & (d.size3 == sz) & (d.period == p)]
            if len(g):
                A_(f"| {sz} | {p} | {len(g)} | {pct(g.ret.mean())} | {pct(g.ret.mean() - 2*COST1[sz])} |")

    # ---- 副次: 四半期売上との相関(J-Quants が読める範囲)
    try:
        fr = []
        for f in sorted((ROOT / "data" / "jquants" / "fins_summary").glob("*.json.gz")):
            js = json.load(gzip.open(f, "rt", encoding="utf-8"))
            recs = js if isinstance(js, list) else next((v for v in js.values() if isinstance(v, list)), [])
            for r in recs:
                c = str(r.get("Code", r.get("LocalCode", "")))[:4]
                if c in set(m.code):
                    fr.append({"code": c, "type": r.get("CurPerType", r.get("TypeOfCurrentPeriod")), "st": r.get("CurPerSt", r.get("CurrentPeriodStartDate")),
                               "en": r.get("CurPerEn", r.get("CurrentPeriodEndDate")), "sales": r.get("Sales", r.get("NetSales")), "disc": r.get("DiscDate", r.get("DisclosedDate"))})
        fs = pd.DataFrame(fr)
        fs["sales"] = pd.to_numeric(fs.sales, errors="coerce")
        fs = fs.dropna(subset=["sales"]).drop_duplicates(["code", "st", "en"], keep="last")
        fs["st"], fs["en"] = pd.to_datetime(fs.st), pd.to_datetime(fs.en)
        w = s.assign(d=pd.to_datetime(s.ym.astype(str) + "01", format="%Y%m%d")).set_index("d")
        out = []
        for r in fs.itertuples():   # 累計期間(期首〜当期末)の輸出合計と累計売上を、前年同期比で比べる
            x = w[(w.stock == r.code)]
            cur = x[(x.index >= r.st.replace(day=1)) & (x.index <= r.en)].value_kyen.sum()
            prv = x[(x.index >= (r.st - pd.DateOffset(years=1)).replace(day=1)) & (x.index <= r.en - pd.DateOffset(years=1))].value_kyen.sum()
            out.append({"code": r.code, "st": r.st, "en": r.en, "sales": r.sales, "exp": cur, "exp_prev": prv})
        q = pd.DataFrame(out).sort_values(["code", "en"])
        q["key"] = q.st.dt.month * 100 + q.en.dt.month
        q["sales_prev"] = q.groupby(["code", "key"]).sales.shift()
        q["en_prev"] = q.groupby(["code", "key"]).en.shift()
        q = q[(q.en - q.en_prev).dt.days.between(360, 370)]
        q["g_sales"] = np.log(q.sales / q.sales_prev)
        q["g_exp"] = np.log(q.exp / q.exp_prev).replace([np.inf, -np.inf], np.nan)
        A_(f"\n## 副次: 対応づけの妥当性(J-Quants の累計売上の前年同期比 と 同じ累計期間の対応輸出額の前年同期比。取得済みの {fs.disc.min()}〜{fs.disc.max()} 開示分)\n")
        A_("| コード | 会社 | 確度 | 期数 | 相関 | 輸出額÷売上(中央値) |\n|---|---|---|---|---|---|")
        for k, g in q.dropna(subset=["g_sales", "g_exp"]).groupby("code"):
            if len(g) >= 4:
                A_(f"| {k} | {nm[k]} | {conf[k]} | {len(g)} | {tf(g.g_sales.corr(g.g_exp))} | {(g.exp*1000/g.sales).median():.2f} |")
        qq = q.dropna(subset=["g_sales", "g_exp"])
        A_(f"\n全社をまとめた相関: {tf(qq.g_sales.corr(qq.g_exp))}({len(qq)} 期)。\n")
    except Exception as e:  # 別担当が取得中のデータなので、読めなければ飛ばす
        A_(f"\n(J-Quants の売上との突き合わせは実行できず: {type(e).__name__}: {e})\n")

    out = ROOT / "reports" / ("frontier-v1.f2.final.md" if final else "frontier-v1.f2.tables.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main("--final" in sys.argv)
