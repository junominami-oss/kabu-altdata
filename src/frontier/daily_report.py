"""自前測定 M4・M5 の日次まとめ: reports/frontier-daily.md を作り直す(取得はしない。snapshots/ を読むだけ)。

目的: 月次開示・決算の前に「今月の測定値は前年・前月と比べてどうか」を1行で言えるようにする。
  - トレファク(3093): 入荷点数・値下げ点数の 当月累計(1日あたり)を、前月の同じ日数・前年の同じ日付範囲と比べる。
    曜日の偏り(日曜は少ない)を消すため、直近28日 と 364日前の28日 の比も出す。直近の完了月(月次開示待ち)も1行。
  - ネクステージ(3186)・ココナラ(4176): 最新値、前日差、7日差、測定開始からの差。
使い方: python -m src.frontier.daily_report   (inventory と listings の後)
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "snapshots" / "frontier"
OUT = ROOT / "reports" / "frontier-daily.md"
LABEL = {"stock_total": "掲載台数(全体)", "stock_import": "輸入車", "stock_kei": "軽", "stock_compact": "コンパクト",
         "stock_minivan": "ミニバン", "stock_suv": "SUV", "stock_hybrid": "ハイブリッド",
         "services_total": "出品サービス総数", "providers_total": "出品者(プロ人材)", "requests_total": "単発の仕事(公開依頼)",
         "jobs_continuous": "継続(時給/月給)の仕事", "services_uranai": "占いカテゴリの出品"}


def trefac() -> pd.DataFrame:
    d = pd.read_csv(SNAP / "inventory" / "trefac_daily.csv", parse_dates=["date"]).sort_values("date")
    return d.set_index("date")[["arrive", "markdown"]]


def pc(a, b) -> str:
    return "—" if not b or pd.isna(a) or pd.isna(b) else f"{(a / b - 1) * 100:+.1f}%"


def rng_mean(d: pd.DataFrame, a, b, col):
    x = d.loc[a:b, col]
    n = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
    return x.mean() if len(x) >= 0.9 * n and len(x) else float("nan")  # 欠測が1割を超える範囲は比べない


def trefac_lines(d: pd.DataFrame) -> list[str]:
    last = d.index.max()
    m0 = last.replace(day=1)
    pm0 = (m0 - pd.Timedelta(days=1)).replace(day=1)
    nd = last.day
    out = [f"### トレファク(3093) 入荷・値下げ点数(最新 {last.date()}、履歴 {d.index.min().date()}〜、{len(d)}日)", ""]

    def cmp_line(title, a, b):
        ly_a, ly_b = a - pd.DateOffset(years=1), b - pd.DateOffset(years=1)
        r = []
        for col, nm in (("arrive", "入荷"), ("markdown", "値下げ")):
            cur = rng_mean(d, a, b, col)
            r.append(f"{nm} {cur:,.0f}点/日(前年同期比 {pc(cur, rng_mean(d, ly_a, ly_b, col))})")
        ra = d.loc[a:b, "markdown"].sum() / d.loc[a:b, "arrive"].sum()
        ly = d.loc[ly_a:ly_b]
        rl = ly["markdown"].sum() / ly["arrive"].sum() if len(ly) else float("nan")
        r.append(f"値下げ÷入荷 {ra:.2f}(前年 {rl:.2f})" if rl == rl else f"値下げ÷入荷 {ra:.2f}")
        return f"- **{title}**({a.date()}〜{b.date()}): " + "、".join(r)

    out.append(cmp_line(f"今月 {m0.strftime('%Y-%m')} の{nd}日まで", m0, last))
    pa, pb = pm0, min(pm0 + pd.Timedelta(days=nd - 1), m0 - pd.Timedelta(days=1))
    out.append("  - 前月の同じ日数との比: " + "、".join(
        f"{nm} {pc(rng_mean(d, m0, last, col), rng_mean(d, pa, pb, col))}" for col, nm in (("arrive", "入荷"), ("markdown", "値下げ"))))
    out.append(cmp_line(f"直近の完了月 {pm0.strftime('%Y-%m')}(月次開示は翌月7営業日目が目処)", pm0, m0 - pd.Timedelta(days=1)))
    a28 = last - pd.Timedelta(days=27)
    out.append("- 直近28日 ÷ 364日前の28日(曜日をそろえた比): " + "、".join(
        f"{nm} {pc(rng_mean(d, a28, last, col), rng_mean(d, a28 - pd.Timedelta(days=364), last - pd.Timedelta(days=364), col))}"
        for col, nm in (("arrive", "入荷"), ("markdown", "値下げ"))))
    p = SNAP / "inventory" / "trefac_monthly_disclosed.csv"
    if p.exists():
        m = pd.read_csv(p).iloc[-1]
        out.append(f"- 参考: 開示済みの最新月次 {m['month']} 全店 {m['all_yoy']}% / 既存店 {m['same_yoy']}%(前年同月比。新しい月次が出たら {p.relative_to(ROOT)} に1行足す)")
    out.append("- 読み方: 衣料 EC の出品点数で、会社の売上の主体は総合リユース店舗。月次売上との関係は未検証(reports/frontier-trefac.md)。")
    return out


def counts_lines(meter: str, site: str, title: str) -> list[str]:
    fs = sorted((SNAP / meter).glob("2*.csv.gz"))
    if not fs:
        return [f"### {title}", "", "データなし"]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.site == site]
    d["day"] = pd.to_datetime(d.ts.str[:10])
    ok = d[d.status == "ok"].pivot_table(index="day", columns="metric", values="value", aggfunc="last")
    out = [f"### {title}", ""]
    if ok.empty:
        return out + ["取得できた値なし"]
    last = ok.index.max()
    out += [f"最新 {last.date()}、測定開始 {ok.index.min().date()}、{len(ok)}日分", "",
            "| 項目 | 最新値 | 前日差 | 7日差 | 開始からの差 |", "|---|---|---|---|---|"]
    for mt in [c for c in LABEL if c in ok.columns]:
        s = ok[mt].dropna()
        if s.empty:
            continue
        v = s.iloc[-1]

        def diff(days):
            t = s.index[-1] - pd.Timedelta(days=days)
            return f"{v - s[t]:+,.0f}({pc(v, s[t])})" if t in s.index else "—"
        first = f"{v - s.iloc[0]:+,.0f}({pc(v, s.iloc[0])})" if len(s) > 1 else "—"
        out.append(f"| {LABEL[mt]} | {v:,.0f} | {diff(1)} | {diff(7)} | {first} |")
    bad = d[(d.day == d.day.max()) & (d.status != "ok")]
    if len(bad):
        out += ["", f"**最新日の失敗 {len(bad)} 項目**: " + "、".join(f"{b.metric}={b.status}" for _, b in bad.iterrows()) +
                f"(理由は snapshots/frontier/{meter}/log.txt)"]
    return out


def main() -> int:
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    L = ["# 自前測定 M4・M5 の日次まとめ", "",
         f"作成 {now.strftime('%Y-%m-%d %H:%M')} JST。`python -m src.frontier.daily_report` が snapshots/frontier/ から作り直す。"
         "測定の定義と規約確認は docs/frontier.md 1-4。較正前の生の測定値で、売買の根拠にはまだ使えない。", ""]
    try:
        L += trefac_lines(trefac())
    except Exception as e:
        L += ["### トレファク(3093)", "", f"作成失敗: {type(e).__name__}: {e}"]
    L += [""] + counts_lines("inventory", "nextage", "ネクステージ(3186) 中古車掲載台数")
    L += [""] + counts_lines("listings", "coconala", "ココナラ(4176) 掲載件数")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:9]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
