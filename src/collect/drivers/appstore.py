"""App Store(日本)のランキングを日次スナップショットで保存する。履歴は取れないので毎日動かすこと。

  python -m src.collect.drivers.appstore          # 前回から6時間未満なら何もしない
  python -m src.collect.drivers.appstore --force

出力:
  data/drivers/appstore/rank_snapshots.csv   追記式 (snapshot_jst, feed, rank, app_id, bundle_id, name, artist, genre, release_date)
  snapshots/appstore/rank_<YYYYMMDD_HHMM>.csv.gz  同じ行の圧縮コピー(git に入れる。data/ が消えても残る)
  data/drivers/appstore/raw/<YYYYMMDD>/<feed>_<HHMM>.json.gz
注意: limit=200 を指定しても返るのは上位100件(2026-12-04 確認)。売上金額は分からず順位のみ。
      上位200位は1フィードでは取れない。旧 charts エンドポイント(MZStoreServices.woa/ws/charts)は 404。
      代わりにゲーム下位ジャンル別(各100件)を取り、和集合で100位より下を補う。
      Google Play 側は鍵なしの公式フィードがなく未取得。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json

from .common import DATA, ROOT, Blocked, atomic_write_bytes, fetch, log

SRC = "appstore"
OUT = DATA / "appstore"
JST = dt.timezone(dt.timedelta(hours=9))
BASE = "https://itunes.apple.com/jp/rss"
FEEDS = {
    "grossing_all": f"{BASE}/topgrossingapplications/limit=200/json",
    "grossing_games": f"{BASE}/topgrossingapplications/limit=200/genre=6014/json",
    "grossing_ipad_all": f"{BASE}/topgrossingipadapplications/limit=200/json",
    "grossing_entertainment": f"{BASE}/topgrossingapplications/limit=200/genre=6016/json",
    "grossing_books": f"{BASE}/topgrossingapplications/limit=200/genre=6018/json",
    "grossing_sns": f"{BASE}/topgrossingapplications/limit=200/genre=6005/json",
    "grossing_music": f"{BASE}/topgrossingapplications/limit=200/genre=6011/json",
    "free_all": f"{BASE}/topfreeapplications/limit=200/json",
    "free_games": f"{BASE}/topfreeapplications/limit=200/genre=6014/json",
    "free_shopping": f"{BASE}/topfreeapplications/limit=200/genre=6024/json",
    "free_food": f"{BASE}/topfreeapplications/limit=200/genre=6023/json",
    "free_finance": f"{BASE}/topfreeapplications/limit=200/genre=6015/json",
}
# ゲームの下位ジャンル別セールスランキング。各100件なので、合わせるとゲーム総合100位より下のタイトルも拾える
# (ただし順位は下位ジャンル内の順位。総合順位ではない)。
GAME_SUBGENRES = {7001: "action", 7002: "adventure", 7003: "casual", 7004: "board", 7005: "card", 7006: "casino",
                  7009: "family", 7011: "music", 7012: "puzzle", 7013: "racing", 7014: "rpg", 7015: "simulation",
                  7016: "sports", 7017: "strategy", 7018: "trivia", 7019: "word"}
FEEDS["grossing_ipad_games"] = f"{BASE}/topgrossingipadapplications/limit=200/genre=6014/json"
for _g, _n in GAME_SUBGENRES.items():
    FEEDS[f"grossing_games_{_n}"] = f"{BASE}/topgrossingapplications/limit=200/genre={_g}/json"

COLS = ["snapshot_jst", "feed", "feed_updated", "rank", "app_id", "bundle_id", "name", "artist", "genre", "release_date"]


def last_snapshot() -> dt.datetime | None:
    p = OUT / "rank_snapshots.csv"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        f.seek(max(0, p.stat().st_size - 2000))
        tail = f.read().decode("utf-8", "replace").strip().split("\n")[-1]
    try:
        return dt.datetime.fromisoformat(tail.split(",")[0])
    except ValueError:
        return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    now = dt.datetime.now(JST)
    last = last_snapshot()
    if last and not a.force and (now - last) < dt.timedelta(hours=6):
        log(SRC, f"前回 {last.isoformat()} から6時間未満のため省略")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for feed, url in FEEDS.items():
            r = fetch(url, timeout=60)
            if r.status_code != 200:
                log(SRC, f"{feed}: HTTP {r.status_code}")
                continue
            try:
                j = r.json()["feed"]
            except (ValueError, KeyError):
                log(SRC, f"{feed}: JSON を解釈できない")
                continue
            ent = j.get("entry", [])
            if isinstance(ent, dict):
                ent = [ent]
            if not ent:
                log(SRC, f"{feed}: 0件")
                continue
            atomic_write_bytes(OUT / "raw" / f"{now:%Y%m%d}" / f"{feed}_{now:%H%M}.json.gz", gzip.compress(r.content))
            upd = j.get("updated", {}).get("label", "")
            for i, e in enumerate(ent, 1):
                rows.append([now.isoformat(timespec="seconds"), feed, upd, i, e["id"]["attributes"].get("im:id", ""),
                             e["id"]["attributes"].get("im:bundleId", ""), e["im:name"]["label"], e["im:artist"]["label"],
                             e["category"]["attributes"].get("label", ""), e.get("im:releaseDate", {}).get("label", "")[:10]])
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    if rows:
        p = OUT / "rank_snapshots.csv"
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLS)
            w.writerows(rows)
        # 取り直せないデータなので、git に入れる小さな圧縮コピーも置く(CLAUDE.md の snapshots/ 規則)
        import io
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(COLS)
        w.writerows(rows)
        atomic_write_bytes(ROOT / "snapshots" / "appstore" / f"rank_{now:%Y%m%d_%H%M}.csv.gz",
                           gzip.compress(buf.getvalue().encode("utf-8"), 9))
    log(SRC, f"{len(rows)} 行を追記 ({len(set(r[1] for r in rows))} フィード)")


if __name__ == "__main__":
    main()
