"""J-Quants API (V2) の取得。

認証はこの環境のプロキシが付ける。このコードは鍵を読まない・送らない(ヘッダーも付けない)。

保存先(data/jquants/):
  calendar.json                      /markets/calendar(営業日。HolDiv 0=休日)
  fins_summary/YYYYMMDD.json.gz      /fins/summary?date=   その日に開示された決算短信・業績予想修正のサマリー(全銘柄)
  bars_daily/YYYYMMDD.json.gz        /equities/bars/daily?date=  全銘柄の日足
  master/YYYYMMDD.json.gz            /equities/master?date=  その時点の銘柄一覧(各月の最初の営業日と期間の両端)
  topix.json                         /indices/bars/daily/topix(TOPIX 四本値、全期間。Light 以上)
  status.csv                         取得ログ(時刻, 種類, 日付, HTTP, 件数, ページ数, 秒)

再開: 保存済みの日付は飛ばす。同じコマンドをもう一度流せば続きから。
流量: 既定で 1 リクエストごとに INTERVAL 秒あける。429 は WAIT_429 秒待って1回だけ再試行、続けば停止。
403 など想定外は再試行せず停止。

使い方:
  python3 -m src.collect.jquants --what fins            # 決算サマリーだけ(優先)
  python3 -m src.collect.jquants --what fins,master,bars
  python3 -m src.collect.jquants --build                 # parquet にまとめる(fins_summary.parquet, bars_daily_YYYY.parquet, master.parquet, topix.parquet)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://api.jquants.com/v2"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "jquants"
INTERVAL = 1.6   # 実測: Standard でも1分間に約70回を超えたところで 429 が出た。全プロセス合計で毎分60回未満に抑える
REVERSE = False
PART = (0, 1)
WAIT_429 = 70
_last = [0.0]


class Stop(Exception):
    pass


def _log(kind, date, code, n, pages, sec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "status.csv", "a", newline="") as f:
        csv.writer(f).writerow([dt.datetime.now().isoformat(timespec="seconds"), kind, date, code, n, pages, f"{sec:.2f}"])


def _get_once(url):
    wait = INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    try:
        with urllib.request.urlopen(url, timeout=180) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def get(path, params=None):
    """ページングをたどって data を連結して返す。(http, rows, pages, message)"""
    rows, pages, key = [], 0, None
    while True:
        q = dict(params or {})
        if key:
            q["pagination_key"] = key
        url = BASE + path + ("?" + urllib.parse.urlencode(q) if q else "")
        code, body = _get_once(url)
        if code == 429:
            print(f"429 {url} -> {WAIT_429}秒待って1回だけ再試行", flush=True)
            time.sleep(WAIT_429)
            code, body = _get_once(url)
            if code == 429:
                raise Stop(f"429 が続くので停止: {url} {body[:200]!r}")
        if code != 200:
            return code, [], pages, body.decode("utf-8", "replace")[:300]
        j = json.loads(body)
        rows.extend(j.get("data", []))
        pages += 1
        key = j.get("pagination_key")
        if not key:
            return 200, rows, pages, ""


def covered_range():
    """期間外を要求したときのエラー文から契約の取得可能期間を読む。"""
    code, _, _, msg = get("/fins/summary", {"date": "20100104"})
    m = re.search(r"(\d{4}-\d{2}-\d{2}) ~ ?(\d{4}-\d{2}-\d{2})?", msg)
    if not m:
        raise Stop(f"取得可能期間が読めない: {code} {msg}")
    print("期間外のエラー文:", code, msg, flush=True)
    end = m.group(2) or dt.date.today().isoformat()      # 終わりが書かれていないプラン(Standard)は今日まで
    (OUT / "covered_range.txt").write_text(f"{m.group(1)} {end}\n{code} {msg}\n")
    return dt.date.fromisoformat(m.group(1)), dt.date.fromisoformat(end)


def calendar():
    p = OUT / "calendar.json"
    code, rows, pages, msg = get("/markets/calendar")
    if code != 200:
        raise Stop(f"calendar {code} {msg}")
    p.write_text(json.dumps(rows))
    return rows


def fetch_dates(kind, path, dates):
    d = OUT / kind
    d.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    todo = [x for x in dates if x < today and not (d / f"{x:%Y%m%d}.json.gz").exists()]   # 当日分は未確定なので取らない
    if REVERSE:
        todo = todo[::-1]
    todo = todo[PART[0]::PART[1]]
    print(f"{kind}: 対象 {len(dates)}日、未取得 {len(todo)}日", flush=True)
    for i, x in enumerate(todo):
        t = time.time()
        if (d / f"{x:%Y%m%d}.json.gz").exists():      # 並行している別プロセスが取った
            continue
        code, rows, pages, msg = get(path, {"date": f"{x:%Y%m%d}"})
        _log(kind, x.isoformat(), code, len(rows), pages, time.time() - t)
        if code != 200:
            raise Stop(f"{kind} {x} HTTP {code} {msg}")
        tmp = d / f"{x:%Y%m%d}.json.gz.tmp"
        with gzip.open(tmp, "wt") as f:
            json.dump(rows, f, ensure_ascii=False)
        tmp.rename(d / f"{x:%Y%m%d}.json.gz")
        if i % 20 == 0 or i == len(todo) - 1:
            print(f"{dt.datetime.now():%H:%M:%S} {kind} {i+1}/{len(todo)} {x} n={len(rows)} pages={pages}", flush=True)


def collect(what):
    OUT.mkdir(parents=True, exist_ok=True)
    start, end = covered_range()
    cal = calendar()
    biz = [dt.date.fromisoformat(r["Date"]) for r in cal if str(r["HolDiv"]) != "0"]
    biz = [x for x in biz if start <= x <= end]
    allw = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
    weekdays = [x for x in allw if x.weekday() < 5]
    print(f"取得可能期間 {start}〜{end}、営業日 {len(biz)}、平日 {len(weekdays)}", flush=True)
    for w in what:
        if w == "fins":
            fetch_dates("fins_summary", "/fins/summary", weekdays)  # 祝日の開示も拾うため平日すべて
        elif w == "bars":
            fetch_dates("bars_daily", "/equities/bars/daily", biz)
        elif w == "topix":
            code, rows, pages, msg = get("/indices/bars/daily/topix")
            _log("topix", "", code, len(rows), pages, 0)
            if code != 200:
                raise Stop(f"topix {code} {msg}")
            (OUT / "topix.json").write_text(json.dumps(rows))
            print("topix", len(rows), flush=True)
        elif w == "master":
            firsts = {}
            for x in biz:
                firsts.setdefault((x.year, x.month), x)
            ds = sorted(set(firsts.values()) | {biz[0], biz[-1]})
            fetch_dates("master", "/equities/master", ds)


def build():
    import pandas as pd

    def load(kind):
        out = []
        for p in sorted((OUT / kind).glob("*.json.gz")):
            with gzip.open(p, "rt") as f:
                out.extend(json.load(f))
        return pd.DataFrame(out)

    if (OUT / "fins_summary").exists():
        df = load("fins_summary")
        num = [c for c in df.columns if c not in (
            "DiscDate", "DiscTime", "Code", "DiscNo", "DocType", "CurPerType", "CurPerSt", "CurPerEn", "CurFYSt",
            "CurFYEn", "NxtFYSt", "NxtFYEn", "MatChgSub", "SigChgInC", "ChgByASRev", "ChgNoASRev", "ChgAcEst", "RetroRst")]
        for c in num:
            df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce")
        df.to_parquet(OUT / "fins_summary.parquet", index=False)
        print("fins_summary.parquet", len(df), df.DiscDate.min(), df.DiscDate.max())
    if (OUT / "bars_daily").exists():
        # 行数が多い(約1,000万行)ので年ごとの parquet に分ける: bars_daily_YYYY.parquet
        years = sorted({p.name[:4] for p in (OUT / "bars_daily").glob("*.json.gz")})
        for y in years:
            parts = []
            for p in sorted((OUT / "bars_daily").glob(f"{y}*.json.gz")):
                with gzip.open(p, "rt") as f:
                    rows = json.load(f)
                if rows:
                    parts.append(pd.DataFrame(rows))
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            for c in df.columns:
                if c not in ("Date", "Code", "UL", "LL"):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            df.to_parquet(OUT / f"bars_daily_{y}.parquet", index=False)
            print(f"bars_daily_{y}.parquet", len(df), df.Date.min(), df.Date.max(), df.Code.nunique(), flush=True)
    if (OUT / "topix.json").exists():
        df = pd.DataFrame(json.loads((OUT / "topix.json").read_text()))
        df.to_parquet(OUT / "topix.parquet", index=False)
        print("topix.parquet", len(df), df.Date.min(), df.Date.max())
    if (OUT / "master").exists():
        df = load("master")
        df.to_parquet(OUT / "master.parquet", index=False)
        print("master.parquet", len(df), df.Date.nunique())


def main():
    global INTERVAL, REVERSE, PART
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="fins,master,bars")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--interval", type=float, default=INTERVAL, help="リクエスト間隔(秒)。並行する全プロセスの合計で毎分60回未満にする")
    ap.add_argument("--reverse", action="store_true", help="新しい日付から取る(2本目を並行させるとき用)")
    ap.add_argument("--part", default="0/1", help="k/n: 未取得の日付を n 個おきに分けた k 番目だけ取る(並行用)")
    a = ap.parse_args()
    INTERVAL, REVERSE = a.interval, a.reverse
    PART = tuple(int(x) for x in a.part.split("/"))
    if a.build:
        build()
        return
    try:
        collect(a.what.split(","))
        print("完了", flush=True)
    except Stop as e:
        print("停止:", e, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
