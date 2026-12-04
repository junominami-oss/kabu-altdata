"""日足株価の取得 (Yahoo Finance chart API, 非公式)。

- 対象: data/universe/listed.parquet のうち プライム/スタンダード/グロース の株式 + ベンチマークETF(1306)。
  --codes で任意の銘柄を指定可能。
- 保存: data/prices/daily/{code}.parquet (date, open, high, low, close, adjclose, volume)
        data/prices/corp_actions/{code}.json (splits, dividends)
        data/prices/status.csv (銘柄ごとの取得結果。404=Yahooにデータ無し=上場廃止等)
- Yahooの close/open/volume は「分割調整済み・配当未調整」、adjclose は「分割+配当調整済み」。
  (確認: 7203 の 2012-01-04 close=528.8 は当時の株価2,644円の1/5。2021-09 に 5:1 分割)
- 当日(場中の可能性がある日)の足は保存しない。
- 再開可能: status.csv に ok / notfound で記録済みの銘柄はスキップ(--refresh で取り直し)。
- リクエスト間隔は0.6秒以上(応答時間込みで概ね1秒に1件弱)。403/429 は即停止。

使い方:
  python -m src.collect.prices                # 全銘柄
  python -m src.collect.prices --codes 7203 1306
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "prices"
DAILY = OUT / "daily"
CA = OUT / "corp_actions"
STATUS = OUT / "status.csv"
API = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
UA = "Mozilla/5.0"
INTERVAL = 0.6
JST = dt.timezone(dt.timedelta(hours=9))
BENCH = ["1306"]
STOCK_MARKETS = ("プライム", "スタンダード", "グロース")


class Blocked(RuntimeError):
    pass


def load_universe() -> list[str]:
    u = pd.read_parquet(ROOT / "data" / "universe" / "listed.parquet")
    u = u[u["market"].str.startswith(STOCK_MARKETS)]
    return BENCH + sorted(u["code"].tolist())


def read_status() -> dict[str, dict]:
    if not STATUS.exists():
        return {}
    with STATUS.open(encoding="utf-8") as f:
        return {r["code"]: r for r in csv.DictReader(f)}


def append_status(row: dict) -> None:
    new = not STATUS.exists()
    with STATUS.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "status", "rows", "first", "last", "fetched_at"])
        if new:
            w.writeheader()
        w.writerow(row)


_last = 0.0


def fetch(code: str, start: dt.date, end: dt.date):
    """戻り値: (DataFrame|None, corp_actions dict, status文字列)"""
    global _last
    p1 = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp())
    p2 = int(dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc).timestamp()) + 86400
    for attempt in range(3):
        wait = INTERVAL - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(API.format(sym=f"{code}.T"),
                             params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,splits"},
                             headers={"User-Agent": UA}, timeout=60)
        except requests.RequestException as ex:
            _last = time.time()
            print(f"  接続エラー {code} {ex!r} ({attempt + 1}/3)", flush=True)
            time.sleep(15 * (attempt + 1))
            continue
        _last = time.time()
        if r.status_code in (403, 429):
            raise Blocked(f"HTTP {r.status_code} {code}")
        if r.status_code == 404:
            return None, {}, "notfound"
        if r.status_code >= 500:
            time.sleep(20 * (attempt + 1))
            continue
        r.raise_for_status()
        res = r.json()["chart"]["result"]
        if not res or not res[0].get("timestamp"):
            return None, {}, "empty"
        res = res[0]
        off = res["meta"].get("gmtoffset", 32400)
        q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
        df = pd.DataFrame({
            "date": [dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date() for t in res["timestamp"]],
            "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
            "adjclose": adj if adj is not None else q["close"], "volume": q["volume"]})
        df["date"] = pd.to_datetime(df["date"])
        today = pd.Timestamp(dt.datetime.now(JST).date())
        df = df[df["date"] < today]            # 当日足(場中の可能性)は捨てる
        df = df.dropna(subset=["close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        ev = res.get("events", {})
        ca = {"splits": sorted(ev.get("splits", {}).values(), key=lambda x: x["date"]),
              "dividends": sorted(ev.get("dividends", {}).values(), key=lambda x: x["date"])}
        return df, ca, "ok"
    return None, {}, "error"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--codes", nargs="*")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)
    CA.mkdir(parents=True, exist_ok=True)
    codes = a.codes or load_universe()
    done = {} if a.refresh else read_status()
    todo = [c for c in codes if done.get(c, {}).get("status") not in ("ok", "notfound", "empty")]
    print(f"対象 {len(codes)} 銘柄、未取得 {len(todo)}", flush=True)
    start, end = dt.date.fromisoformat(a.start), dt.datetime.now(JST).date()
    nerr = 0
    try:
        for i, c in enumerate(todo, 1):
            df, ca, st = fetch(c, start, end)
            if st == "ok":
                df.to_parquet(DAILY / f"{c}.parquet", index=False)
                (CA / f"{c}.json").write_text(json.dumps(ca))
                nerr = 0
            elif st == "error":
                nerr += 1
                if nerr >= 5:
                    print("連続5銘柄で失敗したため停止", flush=True)
                    return 1
            append_status({"code": c, "status": st, "rows": 0 if df is None else len(df),
                           "first": "" if df is None or df.empty else f"{df['date'].iloc[0]:%Y-%m-%d}",
                           "last": "" if df is None or df.empty else f"{df['date'].iloc[-1]:%Y-%m-%d}",
                           "fetched_at": dt.datetime.now(JST).isoformat(timespec="seconds")})
            if i % 100 == 0 or st != "ok":
                print(f"{i}/{len(todo)} {c} {st}", flush=True)
    except Blocked as ex:
        print(f"拒否されたため停止: {ex}", flush=True)
        return 2
    print("完了", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
