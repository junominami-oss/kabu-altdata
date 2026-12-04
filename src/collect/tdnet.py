"""TDnet適時開示一覧の取得 (webapi.yanoshin.jp)。

- 日単位のファイル data/tdnet/daily/YYYY/YYYYMMDD.jsonl.gz に保存する(0件の日も空ファイルを置く)。
- 取得済みの日はスキップ(再開可能)。直近 REFRESH_DAYS 日は毎回取り直す(後から追加・訂正が入るため)。
- サーバ負荷を減らすため既定では7日分を1リクエストで取り、日別に分割して保存する
  (確認済み: ページングは無く limit だけが効く。limit=30000 で7日分 5,550件が全件返る)。
  返った件数が limit に達した場合は切り捨ての疑いがあるので1日単位に落として取り直す。
- リクエスト間隔は1.5秒以上。403/429 は即停止(再試行しない)。

使い方:
  python -m src.collect.tdnet --start 2012-01-01            # 新しい日付から過去へ
  python -m src.collect.tdnet --start 2021-12-01 --end 2026-12-04
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "tdnet" / "daily"
API = "https://webapi.yanoshin.jp/webapi/tdnet/list/{s}-{e}.json"
UA = "Mozilla/5.0"
LIMIT = 30000
INTERVAL = 1.5
REFRESH_DAYS = 3
JST = dt.timezone(dt.timedelta(hours=9))


class Blocked(RuntimeError):
    pass


def day_path(d: dt.date) -> Path:
    return OUT / f"{d.year}" / f"{d:%Y%m%d}.jsonl.gz"


_last = 0.0


def fetch(s: dt.date, e: dt.date) -> list[dict]:
    """s〜e(両端含む)の開示一覧。403/429 は Blocked。"""
    global _last
    url = API.format(s=f"{s:%Y%m%d}", e=f"{e:%Y%m%d}")
    for attempt in range(3):
        wait = INTERVAL - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(url, params={"limit": LIMIT}, headers={"User-Agent": UA}, timeout=180)
        except requests.RequestException as ex:  # タイムアウト等のみ間隔を空けて再試行
            _last = time.time()
            print(f"  接続エラー {ex!r} ({attempt + 1}/3)", flush=True)
            time.sleep(20 * (attempt + 1))
            continue
        _last = time.time()
        if r.status_code in (403, 429):
            raise Blocked(f"HTTP {r.status_code} {url}")
        if r.status_code >= 500:
            print(f"  HTTP {r.status_code} ({attempt + 1}/3)", flush=True)
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        j = r.json()
        return [it["Tdnet"] for it in j.get("items", [])]
    raise RuntimeError(f"3回失敗: {url}")


def save_days(items: list[dict], s: dt.date, e: dt.date) -> None:
    by: dict[str, list[dict]] = {}
    for it in items:
        by.setdefault(it["pubdate"][:10], []).append(it)
    d = s
    while d <= e:
        p = day_path(d)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(by.get(f"{d:%Y-%m-%d}", []), key=lambda x: (x["pubdate"], int(x["id"])))
        tmp = p.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        tmp.replace(p)
        d += dt.timedelta(days=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    today = dt.datetime.now(JST).date()
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=f"{today:%Y-%m-%d}")
    ap.add_argument("--chunk-days", type=int, default=7)
    ap.add_argument("--oldest-first", action="store_true")
    a = ap.parse_args()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    refresh_from = today - dt.timedelta(days=REFRESH_DAYS)

    need = []
    d = start
    while d <= end:
        if d >= refresh_from or not day_path(d).exists():
            need.append(d)
        d += dt.timedelta(days=1)
    if not a.oldest_first:
        need.reverse()
    print(f"対象 {start}〜{end}: 未取得 {len(need)} 日", flush=True)

    # 連続する未取得日を chunk にまとめる
    i, nreq, nitems = 0, 0, 0
    try:
        while i < len(need):
            j = i
            while (j + 1 < len(need) and j + 1 - i < a.chunk_days
                   and abs((need[j + 1] - need[j]).days) == 1):
                j += 1
            s, e = min(need[i], need[j]), max(need[i], need[j])
            items = fetch(s, e)
            nreq += 1
            if len(items) >= LIMIT and s != e:  # 切り捨ての疑い→1日ずつ
                print(f"  {s}〜{e}: {len(items)}件で上限到達、日単位で再取得", flush=True)
                dd = s
                while dd <= e:
                    one = fetch(dd, dd)
                    nreq += 1
                    if len(one) >= LIMIT:
                        raise RuntimeError(f"{dd}: 1日で上限 {LIMIT} 件に到達。LIMIT を見直すこと")
                    save_days(one, dd, dd)
                    nitems += len(one)
                    dd += dt.timedelta(days=1)
            else:
                # 範囲外の日付が混ざっていないことを確認
                bad = [it for it in items if not (f"{s:%Y-%m-%d}" <= it["pubdate"][:10] <= f"{e:%Y-%m-%d}")]
                if bad:
                    raise RuntimeError(f"範囲外の pubdate: {bad[0]['pubdate']} in {s}〜{e}")
                save_days(items, s, e)
                nitems += len(items)
            print(f"{s}〜{e}: {len(items)}件 (累計 {nreq}req / {nitems}件)", flush=True)
            i = j + 1
    except Blocked as ex:
        print(f"拒否されたため停止: {ex}", flush=True)
        return 2
    print("完了", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
