"""財務省貿易統計「税関別品別国別表」(税関官署 × HS9桁 × 国 × 月)を e-Stat から鍵なしで取得する。

全国分(src/collect/drivers/trade_estat.py)と同じ経路で、tstat=000001013143(貿易統計_税関別)を使う。
2009年以降は 1年あたり 17 ファイル(東京/成田/東京その他/横浜/…/沖縄)。CSV の Custom 列は官署(税関支署・出張所)
単位の3桁コード(例: 門司税関のファイルに 600,604,605,… が入る)。

出力:
  data/frontier/trade_customs/raw/<flow>/<year>/<statInfId>_<name>.csv.gz   原本
  data/frontier/trade_customs/long/<flow>_<year>.parquet                    縦持ち(custom, code, country, ym, qty1, qty2, value_kyen)
  data/frontier/trade_customs/manifest.csv

注意: 取れるのは現時点の版(過去月は確定値)。公表は全国分の9桁データと同じ翌月末ごろ(e-Stat 更新日で確認)。
使い方: python -m src.frontier.trade_customs --flow exp --from-year 2009
"""
from __future__ import annotations

import argparse
import csv
import gzip
import html
import io
import re
from pathlib import Path

import pandas as pd

from src.collect.drivers.common import atomic_write_bytes, fetch, log, now_iso
from src.collect.drivers.trade_estat import BASE, list_files

OUT = Path(__file__).resolve().parents[2] / "data" / "frontier" / "trade_customs"
TC = {"exp": ("000001013229", "000001013230"), "imp": ("000001013229", "000001013231")}
MANIFEST = OUT / "manifest.csv"
MAN_COLS = ["flow", "year", "stat_inf_id", "title", "estat_updated", "filename", "bytes", "fetched_at"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def index_url(flow: str) -> str:
    a, b = TC[flow]
    return (f"{BASE}/stat-search/files?page=1&layout=datalist&toukei=00350300&tstat=000001013143&cycle=1"
            f"&tclass1={a}&tclass2={b}&cycle_facet=cycle&tclass3val=0&metadata=1&data=1")


def list_years(flow: str) -> dict[int, str]:
    t = fetch(index_url(flow)).text
    out = {}
    for href in re.findall(r'href="(/stat-search/files\?[^"]*year=\d{5}[^"]*month=\d+[^"]*)"', t):
        href = html.unescape(href)
        out.setdefault(int(re.search(r"year=(\d{4})0", href).group(1)), BASE + href)
    return out


def to_long(content: bytes) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(content), encoding="shift_jis", dtype={"Custom": str, "HS": str, "Country": str})
    d.columns = [c.strip() for c in d.columns]
    d["HS"] = d["HS"].str.strip("'")
    parts = []
    cols = list(d.columns)  # 月の列名は年により表記ゆれ(Apr/Apl)があるので位置で読む: 10列目から 3列×12か月
    assert len(cols) == 46 and cols[9] == "Value-Year", cols
    for i in range(1, 13):
        q1, q2, v = cols[7 + 3 * i], cols[8 + 3 * i], cols[9 + 3 * i]
        assert q1.startswith("Quantity1-") and v.startswith("Value-"), (q1, v)
        p = d[["Year", "Custom", "HS", "Country", "Unit1", "Unit2", q1, q2, v]].copy()
        p.columns = ["year", "custom", "code", "country", "unit1", "unit2", "qty1", "qty2", "value_kyen"]
        p = p[(p.value_kyen != 0) | (p.qty1 != 0) | (p.qty2 != 0)]
        p["ym"] = p["year"] * 100 + i
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def collect(flow: str, y0: int, y1: int) -> None:
    years = list_years(flow)
    man = pd.read_csv(MANIFEST, dtype=str) if MANIFEST.exists() else pd.DataFrame(columns=MAN_COLS)
    have = set(zip(man["stat_inf_id"], man["estat_updated"]))
    for y in sorted(years):
        if not (y0 <= y <= y1):
            continue
        lp = OUT / "long" / f"{flow}_{y}.parquet"
        files = list_files(years[y])
        if lp.exists() and all((f["stat_inf_id"], f["estat_updated"]) in have for f in files):
            continue
        frames = []
        for f in files:
            r = fetch(f"{BASE}/stat-search/file-download?statInfId={f['stat_inf_id']}&fileKind={f['file_kind']}")
            if r.status_code != 200 or not r.content.startswith(b"Exp or Imp"):
                log("trade_customs", f"{flow} {y} {f['stat_inf_id']}: 想定外の応答 {r.status_code} {r.content[:40]!r}")
                continue
            m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", r.headers.get("content-disposition", ""))
            fname = m.group(1) if m else f"{f['stat_inf_id']}.csv"
            atomic_write_bytes(OUT / "raw" / flow / str(y) / f"{f['stat_inf_id']}_{fname}.gz", gzip.compress(r.content, 6))
            new = not MANIFEST.exists()
            with open(MANIFEST, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=MAN_COLS)
                if new:
                    w.writeheader()
                w.writerow({"flow": flow, "year": y, "stat_inf_id": f["stat_inf_id"], "title": f["title"],
                            "estat_updated": f["estat_updated"], "filename": fname, "bytes": len(r.content), "fetched_at": now_iso()})
            lf = to_long(r.content)
            lf["estat_updated"] = f["estat_updated"]
            frames.append(lf)
        if frames:
            lp.parent.mkdir(parents=True, exist_ok=True)
            df = pd.concat(frames, ignore_index=True)
            df.insert(0, "flow", flow)
            df.to_parquet(lp, index=False)
            log("trade_customs", f"{flow} {y}: {len(files)} ファイル, {len(df):,} 行, 合計 {df.value_kyen.sum()/1e9:.3f} 兆円")


def rebuild(flow: str) -> None:
    """raw から long を作り直す(通信なし)。"""
    man = pd.read_csv(MANIFEST, dtype=str)
    upd = dict(zip(man["stat_inf_id"], man["estat_updated"]))
    for yd in sorted((OUT / "raw" / flow).iterdir()):
        frames = []
        for f in sorted(yd.glob("*.gz")):
            lf = to_long(gzip.decompress(f.read_bytes()))
            lf["estat_updated"] = upd.get(f.name.split("_")[0], "")
            frames.append(lf)
        df = pd.concat(frames, ignore_index=True)
        df.insert(0, "flow", flow)
        df.to_parquet(OUT / "long" / f"{flow}_{yd.name}.parquet", index=False)
        print(yd.name, len(frames), f"{df.value_kyen.sum()/1e9:.3f} 兆円", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="exp")
    ap.add_argument("--from-year", type=int, default=2009)
    ap.add_argument("--to-year", type=int, default=2100)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild:
        rebuild(a.flow)
        raise SystemExit
    collect(a.flow, a.from_year, a.to_year)
