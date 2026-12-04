"""財務省貿易統計(普通貿易統計・全国分)を e-Stat のファイル提供から鍵なしで取得する。

取得経路(2026-12-04 確認):
  1) 一覧: https://www.e-stat.go.jp/stat-search/files?...toukei=00350300&tstat=000001013141&tclass1=..&tclass2=..
     → 年ごとのリンク(year=YYYY0&month=241012MM。当年は最新月、過年は12月=年間ファイル)
  2) 年ページに statInfId と「公開(更新)日」が並ぶ
  3) 本体: https://www.e-stat.go.jp/stat-search/file-download?statInfId=<id>&fileKind=1  (CSV, 1年分・月別の横持ち)
API(api.e-stat.go.jp)の appId は不要。

表:
  hs9_country    品別国別表   (HS9桁 × 国 × 月; 数量1・数量2・金額[千円])  1988年〜
  gaikyo_country 概況品別国別表(概況品 × 国 × 月; 数量・金額[千円])

注意(先読み検証で重要):
  - ここで取れるのは「現時点の版」。過去月の値は確報・確々報・確定で改訂済みで、当時の速報値ではない。
  - 当年分は毎月ファイルが差し替わる。本スクリプトは statInfId と更新日を manifest に追記し、旧版の raw も残すので、
    今後は版の履歴(point-in-time)が貯まる。
  - 公表日: 月分の9桁データ(輸出確報・輸入9桁速報)は翌月末ごろ 9:30。release_calendar.csv 参照。

使い方:
  python -m src.collect.drivers.trade_estat                 # 当年と前年を更新(差分のみ)
  python -m src.collect.drivers.trade_estat --from-year 1988 # 過去分を埋める(済みは飛ばす)
  python -m src.collect.drivers.trade_estat --from-year 1988 --tables hs9_country --flows exp  # 分割実行
  python -m src.collect.drivers.trade_estat --build-only
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import html
import io
import re

import pandas as pd

from .common import DATA, Blocked, atomic_write_bytes, fetch, log, now_iso

SRC = "trade"
OUT = DATA / "trade"
BASE = "https://www.e-stat.go.jp"
TABLES = {
    "hs9_country": {"tclass1": "000001013180", "exp": "000001013181", "imp": "000001013182"},
    "gaikyo_country": {"tclass1": "000001013195", "exp": "000001013196", "imp": "000001013197"},
}
MANIFEST = OUT / "manifest.csv"
MAN_COLS = ["table", "flow", "year", "stat_inf_id", "title", "estat_updated", "filename", "bytes", "fetched_at"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def index_url(table: str, flow: str) -> str:
    t = TABLES[table]
    return (f"{BASE}/stat-search/files?page=1&layout=datalist&toukei=00350300&tstat=000001013141&cycle=1"
            f"&tclass1={t['tclass1']}&tclass2={t[flow]}&cycle_facet=cycle&tclass3val=0&metadata=1&data=1")


def list_years(table: str, flow: str) -> dict[int, str]:
    """年 → 年ページURL"""
    t = fetch(index_url(table, flow)).text
    out = {}
    for href in re.findall(r'href="(/stat-search/files\?[^"]*year=\d{5}[^"]*month=\d+[^"]*)"', t):
        href = html.unescape(href)
        y = int(re.search(r"year=(\d{4})0", href).group(1))
        out.setdefault(y, BASE + href)
    return out


def list_files(year_url: str) -> list[dict]:
    """年ページ(複数ページあり得る)から CSV の statInfId・表題・更新日を得る。"""
    out, page, seen = [], 1, set()
    while True:
        t = fetch(re.sub(r"page=\d+", f"page={page}", year_url)).text
        n0 = len(out)
        for a in t.split('<article class="stat-dataset_list-item">')[1:]:
            m = re.search(r'file-download\?statInfId=(\d+)&(?:amp;)?fileKind=(\d)"[^>]*?data-file_type="CSV"', a, re.S)
            if not m or m.group(1) in seen:
                continue
            seen.add(m.group(1))
            title = re.search(r'js-data"[^>]*>\s*(.*?)\s*</a>', a, re.S)
            upd = re.search(r"公開（更新）日(?:&nbsp;)*</span>\s*([\d-]+)", a)
            out.append({"stat_inf_id": m.group(1), "file_kind": m.group(2),
                        "title": re.sub(r"\s+", " ", html.unescape(title.group(1))) if title else "",
                        "estat_updated": upd.group(1) if upd else ""})
        if len(out) == n0 or f"page={page + 1}&" not in html.unescape(t):
            break
        page += 1
    return out


def load_manifest() -> pd.DataFrame:
    if MANIFEST.exists():
        return pd.read_csv(MANIFEST, dtype=str)
    return pd.DataFrame(columns=MAN_COLS)


def append_manifest(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MAN_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def raw_path(table, flow, year, sid, fname):
    return OUT / "raw" / table / flow / str(year) / f"{sid}_{fname}.gz"


def collect_year(table: str, flow: str, year: int, url: str, man: pd.DataFrame) -> bool:
    """差分があれば取得。変更があったら True。"""
    files = list_files(url)
    if not files:
        log(SRC, f"{table} {flow} {year}: CSV が見つからない")
        return False
    have = set(zip(man["stat_inf_id"], man["estat_updated"])) if len(man) else set()
    changed = False
    for f in files:
        if (f["stat_inf_id"], f["estat_updated"]) in have:
            continue
        r = fetch(f"{BASE}/stat-search/file-download?statInfId={f['stat_inf_id']}&fileKind={f['file_kind']}")
        if r.status_code != 200 or not r.content.startswith(b"Exp or Imp"):
            log(SRC, f"{table} {flow} {year} {f['stat_inf_id']}: 想定外の応答 status={r.status_code} head={r.content[:40]!r}")
            continue
        cd = r.headers.get("content-disposition", "")
        m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", cd)
        fname = m.group(1) if m else f"{f['stat_inf_id']}.csv"
        atomic_write_bytes(raw_path(table, flow, year, f["stat_inf_id"], fname), gzip.compress(r.content, 6))
        append_manifest({"table": table, "flow": flow, "year": year, "stat_inf_id": f["stat_inf_id"], "title": f["title"],
                         "estat_updated": f["estat_updated"], "filename": fname, "bytes": len(r.content), "fetched_at": now_iso()})
        changed = True
    if changed:
        log(SRC, f"{table} {flow} {year}: {len(files)} ファイル中 更新あり")
    return changed


def parse_raw(b: bytes, table: str) -> pd.DataFrame:
    """横持ち(年1行×12か月)→ 縦持ち(非ゼロの月だけ)。"""
    df = pd.read_csv(io.BytesIO(b), encoding="cp932", dtype=str, skipinitialspace=True)
    df.columns = [c.strip().replace("Apl", "Apr") for c in df.columns]
    code = "HS" if table == "hs9_country" else "Commodity"
    df[code] = df[code].str.strip().str.strip("'").str.strip()
    parts = []
    for i, mon in enumerate(MONTHS, 1):
        if table == "hs9_country":
            cols = {f"Quantity1-{mon}": "qty1", f"Quantity2-{mon}": "qty2", f"Value-{mon}": "value_kyen"}
            keep = ["Exp or Imp", "Year", code, "Country", "Unit1", "Unit2"]
        else:
            cols = {f"Quantity-{mon}": "qty", f"Value-{mon}": "value_kyen"}
            keep = ["Exp or Imp", "Year", code, "Country", "Unit"]
        if not set(cols) <= set(df.columns):
            continue
        p = df[keep + list(cols)].rename(columns=cols)
        for c in cols.values():
            p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0).astype("int64")
        p = p[(p[list(cols.values())] != 0).any(axis=1)].copy()
        p["month"] = i
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"Exp or Imp": "flow_code", "Year": "year", code: "code", "Country": "country",
                              "Unit1": "unit1", "Unit2": "unit2", "Unit": "unit"})
    out["year"] = out["year"].astype(int)
    out["ym"] = out["year"] * 100 + out["month"]
    for c in ("unit1", "unit2", "unit", "country"):
        if c in out:
            out[c] = out[c].fillna("").str.strip()
    return out.drop(columns=["flow_code", "month"])


def build_year(table: str, flow: str, year: int, man: pd.DataFrame) -> None:
    """その年の最新版(更新日が最新、同名ファイルごと)から縦持ち parquet を作る。"""
    m = man[(man.table == table) & (man.flow == flow) & (man.year.astype(int) == year)]
    if m.empty:
        return
    # 同じ部(ファイル名)について最後に取得した版を採用
    m = m.sort_values(["estat_updated", "fetched_at"]).groupby("filename", as_index=False).tail(1)
    # 当年は月が進むと statInfId もファイル名も同じとは限らないので、最新の更新日の集合に限定
    latest = m["estat_updated"].max()
    if table == "hs9_country" and (m["estat_updated"] != latest).any() and year >= dt.date.today().year - 1:
        m = m[m["estat_updated"] == latest]
    parts = []
    for _, r in m.iterrows():
        p = raw_path(table, flow, year, r.stat_inf_id, r.filename)
        if not p.exists():
            log(SRC, f"raw 欠落 {p}")
            continue
        parts.append(parse_raw(gzip.decompress(p.read_bytes()), table))
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "flow", flow)
    df["estat_updated"] = latest
    dst = OUT / "long" / table / f"{flow}_{year}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)


def build_world(flows=("exp", "imp")) -> None:
    """HS9 × 月 の世界計(国を合算)。業績との突合の入口用。"""
    for flow in flows:
        fs = sorted((OUT / "long" / "hs9_country").glob(f"{flow}_*.parquet"))
        if not fs:
            continue
        parts = []
        for f in fs:
            d = pd.read_parquet(f)
            g = d.groupby(["flow", "code", "ym", "unit1", "unit2"], as_index=False)[["qty1", "qty2", "value_kyen"]].sum()
            g["n_country"] = d.groupby(["flow", "code", "ym", "unit1", "unit2"]).size().values
            parts.append(g)
        pd.concat(parts, ignore_index=True).to_parquet(OUT / f"hs9_world_monthly_{flow}.parquet", index=False)


def update_release_calendar() -> None:
    """税関の公表予定ページから、月分の速報日・確報等(9桁データ)公表日を追記保存する。"""
    try:
        r = fetch("https://www.customs.go.jp/toukei/calendar/calend.htm")
    except Exception as e:  # noqa: BLE001
        log(SRC, f"公表予定の取得失敗: {e}")
        return
    t = r.content.decode("cp932", "replace")
    t = re.sub(r"<[^>]+>", "\n", t.split("普通貿易統計（確々報、確定）")[0])
    toks = [x.strip() for x in t.split("\n") if x.strip()]
    era_year = lambda s: 2018 + int(s)  # 令和n年 → 西暦

    def to_date(tok: str, default_year: int):
        m = re.fullmatch(r"(?:令和(\d+)年)?(\d+)月(\d+)日", tok)
        if not m:
            return None
        y = era_year(m.group(1)) if m.group(1) else default_year
        return dt.date(y, int(m.group(2)), int(m.group(3)))

    rows, stat_year, i = [], None, 0
    while i < len(toks):
        m = re.fullmatch(r"\((\d{4})年\)", toks[i])
        if m:
            stat_year = int(m.group(1))
        m = re.fullmatch(r"(\d+)月分", toks[i])
        if m and stat_year:
            mon = int(m.group(1))
            # 公表は翌月(12月分の「月分」「確報等」は翌年1月)。上旬分は当月下旬〜翌月。
            ds = []
            for tok in toks[i + 1:i + 5]:
                ds.append(tok)
            base = dt.date(stat_year, mon, 1)
            parsed = []
            for k, tok in enumerate(ds):
                d = to_date(tok, stat_year)
                if d is None:
                    parsed.append(None)
                    continue
                if not tok.startswith("令和") and d < base:  # 年またぎ(年の記載なし)
                    d = d.replace(year=stat_year + 1)
                parsed.append(d)
            if len(parsed) == 4 and all(parsed):
                rows.append({"stat_ym": stat_year * 100 + mon, "prelim_first10d": parsed[0], "prelim_first20d": parsed[1],
                             "prelim_month_0850": parsed[2], "hs9_detail_0930": parsed[3], "scraped_at": now_iso()})
            i += 4
        i += 1
    if not rows:
        log(SRC, "公表予定を解釈できなかった(ページ構造の変更?)")
        return
    new = pd.DataFrame(rows)
    p = OUT / "release_calendar.csv"
    if p.exists():
        old = pd.read_csv(p)
        new = pd.concat([old[~old.stat_ym.isin(new.stat_ym)], new]).sort_values("stat_ym")
    OUT.mkdir(parents=True, exist_ok=True)
    new.to_csv(p, index=False)
    atomic_write_bytes(OUT / "calendar_snapshots" / f"calend_{dt.date.today():%Y%m%d}.htm", r.content)
    log(SRC, f"公表予定 {len(rows)} か月分を保存")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=dt.date.today().year - 1)
    ap.add_argument("--to-year", type=int, default=dt.date.today().year)
    ap.add_argument("--tables", default="hs9_country,gaikyo_country")
    ap.add_argument("--flows", default="exp,imp")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(argv)
    tables = a.tables.split(",")
    flows = a.flows.split(",")
    if not a.build_only:
        update_release_calendar()
        try:
            for table in tables:
                for flow in flows:
                    years = list_years(table, flow)
                    for y in sorted(years, reverse=True):
                        if not (a.from_year <= y <= a.to_year):
                            continue
                        man = load_manifest()
                        dst = OUT / "long" / table / f"{flow}_{y}.parquet"
                        if collect_year(table, flow, y, years[y], man) or not dst.exists():
                            build_year(table, flow, y, load_manifest())
        except Blocked as e:
            log(SRC, f"拒否されたため停止: {e}")
    else:
        man = load_manifest()
        for (table, flow, y), _ in man.groupby(["table", "flow", "year"]):
            build_year(table, flow, int(y), man)
    build_world(flows)
    log(SRC, "完了")


if __name__ == "__main__":
    main()
