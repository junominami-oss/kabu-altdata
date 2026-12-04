"""TDnetの開示ファイル本体(PDF / XBRL zip)を www.release.tdnet.info から取得する。

重要: release.tdnet.info は公表から約1か月でファイルが消える(2026-12-04 時点で 10/2 公表分は 404、
10/30 公表分は 200)。過去分は取れないので、定期的に回して貯める必要がある。

- 対象(--kind):
    revision : 業績予想の修正(is_revision)・配当予想修正の PDF と XBRL(あれば)
    tanshin  : 決算短信の XBRL zip のみ(PDFは大きいので取らない)
- 新しい日付から古い方へ進み、404 が連続 STOP_404 件続いたら保存期限切れとみなして終了。
- 保存: data/tdnet/docs/YYYYMMDD/<元のファイル名>、結果は data/tdnet/docs/status.csv
- 取得済み(ok/gone)はスキップ。間隔1.2秒以上。403/429 は即停止。

使い方:
  python -m src.collect.tdnet_docs --kind revision --days 45
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "tdnet" / "docs"
STATUS = OUT / "status.csv"
UA = "Mozilla/5.0"
INTERVAL = 1.2
STOP_404 = 25


def read_status() -> dict[str, str]:
    if not STATUS.exists():
        return {}
    with STATUS.open(encoding="utf-8") as f:
        return {r["url"]: r["status"] for r in csv.DictReader(f)}


def log_status(url, status, path=""):
    new = not STATUS.exists()
    with STATUS.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "status", "path", "fetched_at"])
        w.writerow([url, status, path, dt.datetime.now().isoformat(timespec="seconds")])


def local_path(date: pd.Timestamp, url: str) -> Path:
    return OUT / f"{date:%Y%m%d}" / url.rsplit("/", 1)[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["revision", "tanshin"], default="revision")
    ap.add_argument("--days", type=int, default=45)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    ev = ev[(ev["date"] >= ev["date"].max() - pd.Timedelta(days=a.days)) & ~ev["is_fund"]]
    jobs = []
    if a.kind == "revision":
        s = ev[ev["is_revision"] | ev["is_div_revision"]]
        for r in s.itertuples():
            if isinstance(r.xbrl_url, str):
                jobs.append((r.pubdate, r.date, r.xbrl_url))
            if isinstance(r.pdf_url, str):
                jobs.append((r.pubdate, r.date, r.pdf_url))
    else:
        s = ev[ev["is_tanshin"] & ev["has_xbrl"]]
        jobs = [(r.pubdate, r.date, r.xbrl_url) for r in s.itertuples() if isinstance(r.xbrl_url, str)]
    jobs.sort(key=lambda x: x[0], reverse=True)
    done = read_status()
    jobs = [j for j in jobs if done.get(j[2]) not in ("ok", "gone")]
    print(f"{a.kind}: 未取得 {len(jobs)} ファイル", flush=True)
    last, n404, nok = 0.0, 0, 0
    for i, (_, date, url) in enumerate(jobs, 1):
        wait = INTERVAL - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=90)
        except requests.RequestException as ex:
            last = time.time()
            print(f"  接続エラー {url} {ex!r}", flush=True)
            time.sleep(20)
            continue
        last = time.time()
        if r.status_code in (403, 429):
            print(f"拒否されたため停止: HTTP {r.status_code} {url}", flush=True)
            return 2
        if r.status_code == 404:
            log_status(url, "gone")
            n404 += 1
            if n404 >= STOP_404:
                print(f"404 が {STOP_404} 件連続({date:%Y-%m-%d} 付近)。保存期限切れとみなして終了", flush=True)
                break
            continue
        if r.status_code != 200:
            log_status(url, f"http{r.status_code}")
            continue
        n404 = 0
        p = local_path(date, url)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        log_status(url, "ok", str(p.relative_to(ROOT)))
        nok += 1
        if i % 100 == 0:
            print(f"{i}/{len(jobs)} ok={nok} ({date:%Y-%m-%d})", flush=True)
    print(f"完了 ok={nok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
