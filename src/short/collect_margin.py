"""J-Quants の週次信用残(/markets/margin-interest?date=)を取得する。

保存先: data/short/margin/YYYYMMDD.json.gz(各週の最終営業日=申込日ベースの残高)→ data/short/margin.parquet
認証はプロキシが付ける(ヘッダーなし)。流量は src/collect/jquants.py の get() の間隔(1.6秒=毎分40回弱)に従う。
取得済みの日は飛ばす。0件の日(週の最終営業日が申込日でない等)は空ファイルを置き、その週の前の営業日を1回だけ試す。

  python3 -m src.short.collect_margin            # 取得
  python3 -m src.short.collect_margin --build    # parquet だけ作り直す
"""
from __future__ import annotations
import argparse, gzip, json, datetime as dt
from pathlib import Path
import pandas as pd
from src.collect import jquants as jq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "short" / "margin"


def week_last_days():
    cal = json.loads((ROOT / "data" / "jquants" / "calendar.json").read_text())
    days = sorted(dt.date.fromisoformat(r["Date"]) for r in cal if str(r["HolDiv"]) in ("1", "2"))
    days = [d for d in days if dt.date(2016, 12, 5) <= d < dt.date.today()]
    wk = {}
    for d in days:
        wk.setdefault(d.isocalendar()[:2], []).append(d)
    return [v for _, v in sorted(wk.items())]


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    for days in week_last_days():
        for k, d in enumerate(reversed(days[-2:])):          # 最終営業日 → だめなら1日前
            p = OUT / f"{d:%Y%m%d}.json.gz"
            if p.exists():
                rows = json.loads(gzip.open(p, "rt").read())
            else:
                code, rows, pages, msg = jq.get("/markets/margin-interest", {"date": f"{d:%Y%m%d}"})
                if code != 200:
                    raise SystemExit(f"停止: {d} {code} {msg}")
                with gzip.open(p, "wt") as f:
                    f.write(json.dumps(rows))
                print(d, len(rows), flush=True)
            if rows:
                break


def build():
    fr = []
    for p in sorted(OUT.glob("*.json.gz")):
        rows = json.loads(gzip.open(p, "rt").read())
        if rows:
            fr.append(pd.DataFrame(rows)[["Date", "Code", "IssType", "ShrtVol", "LongVol", "ShrtNegVol", "LongNegVol", "ShrtStdVol", "LongStdVol"]])
    df = pd.concat(fr, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df.to_parquet(ROOT / "data" / "short" / "margin.parquet")
    print("margin.parquet", len(df), df["Date"].min().date(), df["Date"].max().date(), df["Date"].nunique(), "週")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    if not a.build:
        fetch()
    build()
