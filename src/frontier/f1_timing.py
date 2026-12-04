"""F1: 決算発表日の前倒し/後ろ倒し、発表時刻の変化(仕様は docs/experiments.md「フロンティア検証 第1弾」)。

使い方: python -m src.frontier.f1_timing            # 学習・確認のみ
        python -m src.frontier.f1_timing --final    # 最終期間も含める(仕様固定・記録後に1回)
出力: reports/frontier-v1.f1.tables.md(--final のときは同 .final.md)、data/frontier/f1_events.parquet
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .common import COST1, FD, PERIODS, ROOT, SIZES, cdiff, cmean, pct, period_of, prices, size_of, tf

SHIFT_LABELS = ["大幅前倒し(≤−7)", "前倒し(−6〜−2)", "ほぼ同じ(±1)", "後ろ倒し(+2〜+6)", "大幅後ろ倒し(≥+7)"]


def build() -> pd.DataFrame:
    d = pd.read_parquet(ROOT / "data" / "research" / "baseline_events.parquet")
    t = d[d.is_tanshin & d.tanshin_kind.isin(["fy", "q1", "q2", "q3"])].sort_values("pubdate")
    t = t.drop_duplicates(["code", "tanshin_kind", "date"]).copy()
    t = t.sort_values(["code", "tanshin_kind", "date"])
    g = t.groupby(["code", "tanshin_kind"])
    t["prev_date"] = g["date"].shift()
    t["prev_time"] = g["time_hm"].shift()
    t["prev_session"] = g["session"].shift()
    gap = (t["date"] - t["prev_date"]).dt.days
    t = t[(gap >= 330) & (gap <= 400)].copy()
    t["shift"] = (t["date"] - t["prev_date"]).dt.days - 364
    t["shift_bin"] = pd.cut(t["shift"], [-999, -7, -2, 1, 6, 999], labels=SHIFT_LABELS).astype(str)
    mins = lambda s: s.str[:2].astype(int) * 60 + s.str[3:5].astype(int)
    t["tshift"] = mins(t["time_hm"]) - mins(t["prev_time"])
    t["t_bin"] = np.where(t.tshift <= -60, "早くなった", np.where(t.tshift >= 60, "遅くなった", "同じ"))
    t["sess_chg"] = np.where((t.prev_session == "intraday") & (t.session == "after"), "場中→引け後",
                             np.where((t.prev_session == "after") & (t.session == "intraday"), "引け後→場中", "変化なし"))
    t["size3"] = size_of(t["tv20"].values).values
    t["period"] = t["year"].map(period_of)
    for c in ["react_ex", "ex20", "ex60"]:
        lo, hi = t[c].quantile(0.005), t[c].quantile(0.995)
        t[c + "_w"] = t[c].clip(lo, hi)
    return t


def late_pending(t: pd.DataFrame) -> pd.DataFrame:
    """F1-c: 前年日付+364日から暦日4日過ぎても未発表 → 翌営業日寄り〜発表後最初の引け。"""
    cal, AO, AC, TV20 = prices()
    x = t[t["shift"] > 4].copy()
    trig = x["prev_date"] + pd.Timedelta(days=368)
    ei = np.searchsorted(cal.values, trig.values.astype("datetime64[ns]"), side="right")  # 判定日より後の最初の営業日
    ri = x["react_idx"].values.astype(int)
    # react_idx は基準検証の営業日カレンダーの位置。同じカレンダーであることを日付で確認する
    di = np.searchsorted(cal.values, x["date"].values.astype("datetime64[ns]"), side="left")
    assert ((ri - di >= 0) & (ri - di <= 1)).mean() > 0.999, "カレンダーの不一致"
    ok = (ei <= ri) & (ei < len(cal))
    x, ei, ri = x[ok], ei[ok], ri[ok]
    bo, bc = AO["BENCH"].values, AC["BENCH"].values
    out = []
    for code, e, r in zip(x["code"].values, ei, ri):
        if code not in AO.columns:
            out.append(np.nan)
            continue
        o, c = AO[code].values[e], AC[code].values[r]
        out.append((c / o - 1) - (bc[r] / bo[e] - 1) if o > 0 and c > 0 else np.nan)
    x["lp_ex"] = out
    x["lp_days"] = ri - ei + 1
    x["lp_entry"] = cal.values[ei]
    lo, hi = x["lp_ex"].quantile(0.005), x["lp_ex"].quantile(0.995)
    x["lp_ex_w"] = x["lp_ex"].clip(lo, hi)
    return x


def row(name, s, cl):
    m, tv, n = cmean(s, cl)
    return f"| {name} | {n:,} | {pct(m)} | {tf(tv)} |"


def main(final: bool) -> None:
    t = build()
    FD.mkdir(parents=True, exist_ok=True)
    t.to_parquet(FD / "f1_events.parquet", index=False)
    lp = late_pending(t)
    periods = list(PERIODS) if final else ["学習", "確認"]
    L = []
    A = L.append
    A(f"# F1 発表タイミング 集計表({'最終期間を含む' if final else '学習・確認のみ'})\n")
    A(f"前年同種別と照合できた決算短信 {len(t):,} 件(学習 {int((t.period=='学習').sum()):,} / 確認 {int((t.period=='確認').sum()):,} / 最終 {int((t.period=='最終').sum()):,})。\n")
    A("ずれの分布(全期間): " + "、".join(f"{k} {v/len(t)*100:.1f}%" for k, v in t.shift_bin.value_counts().reindex(SHIFT_LABELS).items()) + "\n")
    A("時刻の変化: " + "、".join(f"{k} {v/len(t)*100:.1f}%" for k, v in t.t_bin.value_counts().items())
      + "。場の変化: " + "、".join(f"{k} {v/len(t)*100:.1f}%" for k, v in t.sess_chg.value_counts().items()) + "\n")
    early, late = t["shift"] <= -2, t["shift"] >= 2
    tE, tL = t.t_bin == "早くなった", t.t_bin == "遅くなった"
    A("## 主指標\n")
    A("| 指標 | 期間 | 件数(前/後) | 差 | t値 | 前側の平均 | 後側の平均 |")
    A("|---|---|---|---|---|---|---|")
    for nm, a, b, col in [("F1-a 前倒し−後ろ倒し 初日反応", early, late, "react_ex_w"), ("F1-b 前倒し−後ろ倒し ex20", early, late, "ex20_w"),
                          ("(副) 同 ex60", early, late, "ex60_w"),
                          ("F1-d 時刻が早く−遅く 初日反応", tE, tL, "react_ex_w"), ("F1-e 時刻が早く−遅く ex20", tE, tL, "ex20_w")]:
        for p in periods:
            s = t[(t.period == p) & (a | b)]
            x = a[s.index].astype(float)
            df, tv, n1, n0 = cdiff(s[col], x, s["date"])
            A(f"| {nm} | {p} | {n1:,}/{n0:,} | {pct(df)} | {tf(tv)} | {pct(s.loc[x==1, col].mean())} | {pct(s.loc[x==0, col].mean())} |")
    A("\n| 指標 | 期間 | 件数 | 平均 | t値 | 保有営業日(中央値) |")
    A("|---|---|---|---|---|---|")
    for p in periods:
        s = lp[lp.period == p]
        m, tv, n = cmean(s["lp_ex_w"], s["lp_entry"])
        A(f"| F1-c 遅れ確定→発表後最初の引け | {p} | {n:,} | {pct(m)} | {tf(tv)} | {s.lp_days.median():.0f} |")
    A("\n## 区分別の平均(ずれ5区分)\n")
    for col, lab in [("react_ex_w", "初日反応"), ("ex20_w", "翌営業日寄り→20日"), ("ex60_w", "翌営業日寄り→60日")]:
        A(f"### {lab}\n\n| 区分 | " + " | ".join(f"{p} 件数 | {p} 平均 | {p} t" for p in periods) + " |")
        A("|---|" + "---|" * (3 * len(periods)))
        for k in SHIFT_LABELS:
            cells = []
            for p in periods:
                s = t[(t.period == p) & (t.shift_bin == k)]
                m, tv, n = cmean(s[col], s["date"])
                cells += [f"{n:,}", pct(m), tf(tv)]
            A(f"| {k} | " + " | ".join(cells) + " |")
        A("")
    A("## 区分別の平均(時刻の変化・場の変化)\n")
    for key, labs in [("t_bin", ["早くなった", "同じ", "遅くなった"]), ("sess_chg", ["引け後→場中", "変化なし", "場中→引け後"])]:
        for col, lab in [("react_ex_w", "初日反応"), ("ex20_w", "ex20")]:
            A(f"### {key} × {lab}\n\n| 区分 | " + " | ".join(f"{p} 件数 | {p} 平均 | {p} t" for p in periods) + " |")
            A("|---|" + "---|" * (3 * len(periods)))
            for k in labs:
                cells = []
                for p in periods:
                    s = t[(t.period == p) & (t[key] == k)]
                    m, tv, n = cmean(s[col], s["date"])
                    cells += [f"{n:,}", pct(m), tf(tv)]
                A(f"| {k} | " + " | ".join(cells) + " |")
            A("")
    yrs = [y for y in sorted(t.year.unique()) if period_of(y) in periods]
    A("## 年別(前倒し−後ろ倒し、時刻 早く−遅く、遅れ確定の平均)\n")
    A("| 年 | 前倒し件数 | 後ろ倒し件数 | 初日反応の差 (t) | ex20 の差 (t) | ex60 の差 (t) | 時刻: 初日反応の差 (t) | 遅れ確定 件数 | 遅れ確定 平均 (t) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for y in yrs:
        s = t[(t.year == y) & (early | late)]
        x = early[s.index].astype(float)
        r = [cdiff(s[c], x, s["date"]) for c in ["react_ex_w", "ex20_w", "ex60_w"]]
        s2 = t[(t.year == y) & (tE | tL)]
        r2 = cdiff(s2["react_ex_w"], tE[s2.index].astype(float), s2["date"])
        l = lp[lp.year == y]
        m, tv, n = cmean(l["lp_ex_w"], l["lp_entry"])
        A(f"| {y} | {r[0][2]:,} | {r[0][3]:,} | {pct(r[0][0])} ({tf(r[0][1])}) | {pct(r[1][0])} ({tf(r[1][1])}) | {pct(r[2][0])} ({tf(r[2][1])}) | "
          f"{pct(r2[0])} ({tf(r2[1])}) | {n:,} | {pct(m)} ({tf(tv)}) |")
    A("\n## 売買代金区分別\n")
    A("| 区分 | 期間 | 前倒し件数/後ろ倒し件数 | 初日反応の差 (t) | ex20 の差 (t) | 前倒しの ex20 平均 | 同 コスト控除後(往復) | 遅れ確定 件数 | 遅れ確定 平均 (t) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for sz in SIZES:
        for p in periods:
            s = t[(t.period == p) & (t.size3 == sz) & (early | late)]
            x = early[s.index].astype(float)
            r = [cdiff(s[c], x, s["date"]) for c in ["react_ex_w", "ex20_w"]]
            em = s.loc[x == 1, "ex20_w"].mean()
            l = lp[(lp.period == p) & (lp.size3 == sz)]
            m, tv, n = cmean(l["lp_ex_w"], l["lp_entry"])
            A(f"| {sz} | {p} | {r[0][2]:,}/{r[0][3]:,} | {pct(r[0][0])} ({tf(r[0][1])}) | {pct(r[1][0])} ({tf(r[1][1])}) | {pct(em)} | {pct(em - 2*COST1[sz])} | {n:,} | {pct(m)} ({tf(tv)}) |")
    A("\n## 通期/四半期別(前倒し−後ろ倒し)\n")
    A("| 種別 | 期間 | 件数(前/後) | 初日反応の差 (t) | ex20 の差 (t) |")
    A("|---|---|---|---|---|")
    for k in ["fy", "q1", "q2", "q3"]:
        for p in periods:
            s = t[(t.period == p) & (t.tanshin_kind == k) & (early | late)]
            x = early[s.index].astype(float)
            r = [cdiff(s[c], x, s["date"]) for c in ["react_ex_w", "ex20_w"]]
            A(f"| {k} | {p} | {r[0][2]:,}/{r[0][3]:,} | {pct(r[0][0])} ({tf(r[0][1])}) | {pct(r[1][0])} ({tf(r[1][1])}) |")
    out = ROOT / "reports" / ("frontier-v1.f1.final.md" if final else "frontier-v1.f1.tables.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main("--final" in sys.argv)
