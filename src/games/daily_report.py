"""ゲーム売上順位の日次レポートを作る(取得はしない。snapshots/ と対応表だけから計算する)。

  python -m src.games.daily_report

入力:
  snapshots/googleplay, snapshots/appstore200(無い日は snapshots/appstore の上位100)  feed=grossing_games(ゲーム総合セールス)
  src/games/title_company.csv   タイトル→上場会社
  data/events.parquet           決算短信の発表日(あれば src/games/earnings_calendar.csv を作り直す。無ければ既存の csv を使う)
出力:
  reports/games-daily.md
  src/games/earnings_calendar.csv   各社の決算月と次回決算発表の推定日(過去の発表日からの推定。会社の予定ではない)

指数の定義(docs/games-method.md)。**金額ではない。較正前の仮の指数**:
  1タイトル1日の取り分 = rank^(-ALPHA) / Σ_{k=1..200} k^(-ALPHA)   (そのストアのゲーム上位200の合計を1としたときの割合)
  200位圏外は 0(下限。実際は 0 より大きい)。1日に複数回取得した日は、その日の最後の取得を使う。
  会社の指数 = relation が self / dev で確度が low でないタイトルの取り分の合計。ip / affil / low は合計に入れず、タイトル欄にだけ出す。
  両ストア合算 = W_IOS × iOS + W_GP × Google Play(比率は仮置き。較正で決める)。
  期間の値は「観測できた日」の平均。観測日数を必ず併記する。
"""
from __future__ import annotations

import csv
import datetime as dt
import re
import unicodedata

import pandas as pd

from src.collect.drivers.common import ROOT

from . import store
from .build_title_company import COMPANY_NOTES

ALPHA = 0.8          # 仮置き。較正前
W_IOS, W_GP = 0.5, 0.5   # 仮置き。較正前
DEPTH = 200
FEED = "grossing_games"
JST = dt.timezone(dt.timedelta(hours=9))
OUT = ROOT / "reports" / "games-daily.md"
CAL = ROOT / "src" / "games" / "earnings_calendar.csv"
CAL_COLS = ["code", "name", "fy_end_month", "last_kind", "last_period_end", "last_date", "next_kind", "next_period_end",
            "next_date_est", "basis"]
KINDS = ["q1", "q2", "q3", "fy"]


# ---------- 決算カレンダー ----------
def _add_months(y: int, m: int, k: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def _fy_from_title(title: str) -> tuple[int, int] | None:
    t = unicodedata.normalize("NFKC", title or "")
    m = re.search(r"(\d{4})年\s*(\d{1,2})月期", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"令和\s*(\d{1,2}|元)年\s*(\d{1,2})月期", t)
    if m:
        return 2018 + (1 if m.group(1) == "元" else int(m.group(1))), int(m.group(2))
    return None


def build_calendar(codes: list[str]) -> list[dict]:
    """data/events.parquet の決算短信の発表日から、次回発表日を「1年前の同じ四半期の発表日+364日」で推定する。"""
    p = ROOT / "data" / "events.parquet"
    if not p.exists():
        return []
    e = pd.read_parquet(p, columns=["code", "name", "date", "title", "is_tanshin", "tanshin_kind", "is_correction"])
    e = e[e.code.isin(codes) & e.is_tanshin & ~e.is_correction & e.tanshin_kind.isin(KINDS)].sort_values("date")
    out = []
    for code, g in e.groupby("code"):
        last = g.iloc[-1]
        fy = _fy_from_title(last["title"])
        if fy is None:
            continue
        k = KINDS.index(last["tanshin_kind"])
        ly, lm = _add_months(fy[0], fy[1], -3 * (3 - k))          # 直近短信が対象とする四半期の末月
        ny, nm = _add_months(ly, lm, 3)
        nk = KINDS[(k + 1) % 4]
        prev = g[(g.tanshin_kind == nk) & (g.date < last["date"])]
        if len(prev):
            est = prev.iloc[-1]["date"] + pd.Timedelta(days=364)
            basis = f"前年の同四半期の発表日 {prev.iloc[-1]['date']:%Y-%m-%d} + 364日"
        else:
            est = last["date"] + pd.Timedelta(days=91)
            basis = "直近発表日 + 91日(前年の同四半期が無い)"
        out.append({"code": code, "name": re.sub(r"^[A-Z]-", "", last["name"]), "fy_end_month": fy[1],
                    "last_kind": last["tanshin_kind"], "last_period_end": f"{ly}-{lm:02d}", "last_date": f"{last['date']:%Y-%m-%d}",
                    "next_kind": nk, "next_period_end": f"{ny}-{nm:02d}", "next_date_est": f"{est:%Y-%m-%d}", "basis": basis})
    return out


def load_calendar(codes: list[str]) -> dict[str, dict]:
    rows = build_calendar(codes)
    if rows:
        with open(CAL, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CAL_COLS)
            w.writeheader()
            w.writerows(rows)
    elif CAL.exists():
        with open(CAL, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    return {r["code"]: r for r in rows}


# ---------- 順位 → 取り分 ----------
def daily_ranks() -> pd.DataFrame:
    """[store, date, app_id, rank]。ゲーム総合セールス、各日最後の取得。appstore200 が無い日は旧 RSS(上位100)で補う。"""
    parts = []
    for st, label in (("googleplay", "googleplay"), ("appstore200", "appstore"), ("appstore", "appstore")):
        d = store.load_ranks(st)
        d = d[d.feed == FEED]
        if d.empty:
            continue
        d = d.assign(date=d.snapshot_jst.str[:10], store=label, src=st)
        parts.append(d[["store", "src", "date", "snapshot_jst", "app_id", "rank"]])
    if not parts:
        return pd.DataFrame(columns=["store", "date", "app_id", "rank", "depth"])
    d = pd.concat(parts, ignore_index=True)
    # 同じ日・同じストアでは appstore200 を優先し、その中で最後の取得だけ残す
    d["pri"] = (d.src != "appstore").astype(int)
    key = d.groupby(["store", "date"]).apply(lambda g: g.sort_values(["pri", "snapshot_jst"]).iloc[-1][["src", "snapshot_jst"]],
                                             include_groups=False).reset_index()
    d = d.merge(key, on=["store", "date", "src", "snapshot_jst"])
    d["depth"] = d.groupby(["store", "date"])["rank"].transform("max")
    return d[["store", "date", "app_id", "rank", "depth", "snapshot_jst"]]


def share(rank: pd.Series) -> pd.Series:
    norm = sum(k ** -ALPHA for k in range(1, DEPTH + 1))
    return rank.astype(float) ** -ALPHA / norm


def tkey(title: str) -> str:
    """両ストアの同じタイトルを突き合わせるための粗いキー(先頭12文字、記号・空白を除く)。"""
    t = unicodedata.normalize("NFKC", title or "").lower()
    t = re.sub(r"^line[:: ]*", "", t)
    return re.sub(r"[^0-9a-zぁ-んァ-ヶー一-龥]", "", t)[:12]


def quarter_bounds(day: dt.date, fy_end_month: int) -> tuple[dt.date, dt.date]:
    """day を含む会計四半期の初日と末日。"""
    for k in range(4):
        y, m = _add_months(day.year, day.month, k)
        if (m - fy_end_month) % 3 == 0:
            sy, sm = _add_months(y, m, -2)
            ey, em = _add_months(y, m, 1)
            return dt.date(sy, sm, 1), dt.date(ey, em, 1) - dt.timedelta(days=1)
    raise AssertionError


def fmt(x, nd=2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{nd}f}"


def main(argv=None) -> None:
    tc = pd.read_csv(ROOT / "src" / "games" / "title_company.csv", dtype=str).fillna("")
    cal = load_calendar(sorted(set(tc.code)))
    dr = daily_ranks()
    if dr.empty:
        print("スナップショットが無い")
        return
    dr["share"] = share(dr["rank"])
    days = sorted(dr.date.unique())
    today = days[-1]
    tday = dt.date.fromisoformat(today)
    stores_today = dr[dr.date == today].groupby("store").agg(depth=("depth", "max"), snap=("snapshot_jst", "max"))

    m = dr.merge(tc[["store", "app_id", "title", "code", "company", "relation", "confidence"]], on=["store", "app_id"])
    core = m[m.relation.isin(["self", "dev"]) & (m.confidence != "low")]   # 確度 low は合計に入れない
    # 会社×日×ストアの取り分。観測のあるストア・日だけ(観測が無い日は欠測のまま)
    obs = dr[["store", "date"]].drop_duplicates()
    comp = core.groupby(["code", "store", "date"])["share"].sum().reset_index()
    codes = sorted(set(tc.code))
    names = tc.drop_duplicates("code").set_index("code")["company"].to_dict()
    grid = obs.merge(pd.DataFrame({"code": codes}), how="cross").merge(comp, on=["code", "store", "date"], how="left").fillna({"share": 0.0})
    wide = grid.pivot_table(index=["code", "date"], columns="store", values="share").reset_index()
    for c in ("appstore", "googleplay"):
        if c not in wide:
            wide[c] = float("nan")
    wide["both"] = W_IOS * wide["appstore"] + W_GP * wide["googleplay"]   # 片方が欠測の日は欠測
    wide["d"] = pd.to_datetime(wide["date"]).dt.date

    def window(code: str, a: dt.date, b: dt.date):
        w = wide[(wide.code == code) & (wide.d >= a) & (wide.d <= b)]["both"].dropna()
        return (w.mean() if len(w) else None), len(w)

    rows = []
    for code in codes:
        t = wide[(wide.code == code) & (wide.date == today)]
        ios = t["appstore"].iloc[0] if len(t) else None
        gp = t["googleplay"].iloc[0] if len(t) else None
        both = t["both"].iloc[0] if len(t) else None
        c = cal.get(code, {})
        fym = int(c["fy_end_month"]) if c.get("fy_end_month") else None
        w7, n7 = window(code, tday - dt.timedelta(days=6), tday)
        w30, n30 = window(code, tday - dt.timedelta(days=29), tday)
        q = pq = None
        nq = npq = 0
        qtxt = "—"
        if fym:
            qs, qe = quarter_bounds(tday, fym)
            q, nq = window(code, qs, tday)
            ps, pe = quarter_bounds(qs - dt.timedelta(days=1), fym)
            pq, npq = window(code, ps, pe)
            qtxt = f"{qs:%m/%d}〜{qe:%m/%d}(観測 {nq}/{(tday - qs).days + 1}日)"
        ntop = core[(core.code == code) & (core.date == today)].groupby("store")["app_id"].nunique()
        rows.append({"code": code, "company": names[code], "fym": fym, "ios": ios, "gp": gp, "both": both, "w7": w7, "n7": n7,
                     "w30": w30, "n30": n30, "q": q, "nq": nq, "pq": pq, "npq": npq, "qtxt": qtxt,
                     "n_ios": int(ntop.get("appstore", 0)), "n_gp": int(ntop.get("googleplay", 0)),
                     "next": (f"{c['next_date_est']}({c['next_period_end']}期末の{c['next_kind'].upper()})" if c else "不明"),
                     "dep": COMPANY_NOTES.get(code, ("", ""))[1]})
    rows.sort(key=lambda r: -(r["both"] or 0))

    L = []
    L.append(f"# ゲーム売上順位 日次レポート({today})\n")
    L.append("`python -m src.games.daily_report` が自動生成。手で直さない。定義は `docs/games-method.md`。\n")
    L.append(f"- 蓄積日数: {len(days)} 日({days[0]}〜{today})。" +
             "、".join(f"{s}: 上位{int(r.depth)}位まで(取得 {r.snap[:16]})" for s, r in stores_today.iterrows()))
    L.append(f"- **指数は金額ではない**。そのストアのゲーム上位{DEPTH}の合計を100としたときの取り分(%)。"
             f"順位→取り分は rank^(-{ALPHA}) の仮置きで、会社開示での較正はまだ(関門を通っていない。売買の根拠にしない)。")
    L.append(f"- 合算 = iOS×{W_IOS} + Google Play×{W_GP}(仮置き)。{DEPTH}位圏外は 0 として数える(下限)。自社配信(self)と開発・運営(dev)を合計し、IP許諾(ip)・持分法(affil)と確度 low の対応は入れない。")
    L.append("- 7日・30日・四半期の値は観測できた日の平均。観測日数が少ないうちは比較に使えない。前四半期比は前四半期の観測が30日以上になるまで出さない。\n")
    L.append("## 会社別(今日の合算指数の大きい順)\n")
    L.append("| コード | 会社 | 決算月 | 上位200内の本数 iOS/GP | 今日 iOS | 今日 GP | 今日 合算 | 7日平均(日数) | 30日平均(日数) | 今四半期 累計平均 | 前四半期平均(日数) | 前四半期比 | 次の決算発表(推定) | 1タイトル依存度(記憶ベース・未確認) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        qoq = "—"
        if r["q"] and r["pq"] and r["npq"] >= 30 and r["nq"] >= 14:
            qoq = f"{(r['q'] / r['pq'] - 1) * 100:+.1f}%"
        L.append(f"| {r['code']} | {r['company']} | {str(r['fym']) + '月' if r['fym'] else '不明'} | {r['n_ios']}/{r['n_gp']} | {fmt(r['ios'])} | {fmt(r['gp'])} | "
                 f"{fmt(r['both'])} | {fmt(r['w7'])} ({r['n7']}) | {fmt(r['w30'])} ({r['n30']}) | {fmt(r['q'])} {r['qtxt']} | "
                 f"{fmt(r['pq'])} ({r['npq']}) | {qoq} | {r['next']} | {r['dep']} |")
    L.append("\n## 会社ごとの主力タイトル(今日の順位。ゲーム総合セールス)\n")
    L.append("「圏外」は上位200位に入っていない。関係: self=自社配信、dev=開発・運営、ip=IP許諾、affil=持分法・関連会社。\n")
    L.append("| コード | 会社 | タイトル | 関係 | 確度 | iOS 順位 | GP 順位 |")
    L.append("|---|---|---|---|---|---|---|")
    td = dr[dr.date == today].set_index(["store", "app_id"])["rank"].to_dict()
    best = tc.copy()
    best["rank_today"] = [td.get((s, a)) for s, a in zip(best.store, best.app_id)]
    best["hist"] = pd.to_numeric(best.best_rank_games, errors="coerce")
    best["key"] = best.title.map(tkey)
    for r in rows:
        g = best[best.code == r["code"]]
        t = g.groupby(["key", "relation"]).agg(
            title=("title", lambda x: min(x, key=len)), conf=("confidence", "first"),
            ios=("rank_today", lambda x: x[g.loc[x.index, "store"] == "appstore"].min()),
            gp=("rank_today", lambda x: x[g.loc[x.index, "store"] == "googleplay"].min()),
            hist=("hist", "min")).reset_index()
        t["o"] = t[["ios", "gp"]].min(axis=1).fillna(1000 + t["hist"].fillna(1000))
        t = t.sort_values("o").head(4)
        t = t[(t.o < 1000) | (t.index == t.index[0])] if len(t) else t   # 圏外だけの会社は1本だけ出す
        for _, x in t.iterrows():
            f = lambda v: "圏外" if pd.isna(v) else str(int(v))  # noqa: E731
            L.append(f"| {r['code']} | {r['company']} | {x.title[:40]} | {x.relation} | {x.conf} | {f(x.ios)} | {f(x.gp)} |")
    L.append("\n## 上場会社に結びつかない上位タイトル(今日のゲーム総合 上位30位以内)\n")
    L.append("海外勢・非上場が多い。順位の分母を占めるので、国内上場勢の取り分はこの分だけ薄まる。\n")
    meta = {"appstore": store.load_meta("appstore200"), "googleplay": store.load_meta("googleplay")}
    mapped = set(zip(tc.store, tc.app_id))
    L.append("| ストア | 順位 | タイトル | 販売元 |")
    L.append("|---|---|---|---|")
    for (s, a), rk in sorted(td.items(), key=lambda kv: (kv[0][0], kv[1])):
        if rk <= 30 and (s, a) not in mapped:
            mm = meta[s].get(a, {})
            L.append(f"| {s} | {rk} | {mm.get('name', '')[:40]} | {(mm.get('artist') or mm.get('developer') or '')[:40]} |")
    n_top = {s: sum(1 for (st, a), rk in td.items() if st == s and (st, a) in mapped) for s in ("appstore", "googleplay")}
    L.append(f"\n今日のゲーム総合上位200のうち対応表にあるもの: iOS {n_top['appstore']} 本、Google Play {n_top['googleplay']} 本。")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{OUT} を作成({len(rows)} 社、{len(days)} 日分)")


if __name__ == "__main__":
    main()
