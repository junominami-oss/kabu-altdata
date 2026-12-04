"""App Store(日本)のセールスランキングを上位200位まで保存する(RSS は100位まで)。

  python -m src.games.appstore200 [--force]

取得方法(2026-12-04 確認):
  GET https://itunes.apple.com/WebObjects/MZStore.woa/wa/viewTop?cc=jp&genreId=<区分>&popId=38&l=ja
      ヘッダ X-Apple-Store-Front: 143462-9,29 (日本・日本語)、User-Agent は iTunes 風
  応答 JSON の pageData.segmentedControl.segments[0].pageData.selectedChart.adamIds に順位順のアプリID 200件。
  popId=38 がトップセールス(iPhone)。上位100件は RSS(topgrossingapplications)と完全一致することを確認した。
  アプリ名・販売元は応答に一部(約80件)しか入らないので、不足分は lookup API(itunes.apple.com/lookup?id=..&country=jp、
  1回150件ずつ)で補い、snapshots/appstore200_meta/ にためて再取得を避ける。
  非公式の旧エンドポイントなので、突然止まり得る。

出力:
  snapshots/appstore200/rank_<YYYYMMDD_HHMM>.csv.gz       git に入れる。snapshot_jst, feed, rank, app_id
  snapshots/appstore200_meta/new_<YYYYMMDD_HHMM>.csv.gz   その回に初めて現れたアプリの名前・販売元・リリース日(store.py 参照)
  data/games/appstore200/rank_snapshots.csv               追記式、全列(git 管理外)
全列: snapshot_jst, feed, rank, app_id, bundle_id, name, artist, genre, release_date
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt

from src.collect.drivers.common import ROOT, Blocked, fetch, log

from . import store

SRC = "appstore200"
OUT = ROOT / "data" / "games" / "appstore200"
JST = dt.timezone(dt.timedelta(hours=9))
VIEWTOP = "https://itunes.apple.com/WebObjects/MZStore.woa/wa/viewTop?cc=jp&l=ja&genreId={g}&popId={p}"
HDR = {"X-Apple-Store-Front": "143462-9,29", "User-Agent": "iTunes/12.9 (Macintosh; OS X 10.14)"}
GAME_SUBGENRES = {7001: "action", 7002: "adventure", 7003: "casual", 7004: "board", 7005: "card", 7006: "casino",
                  7009: "family", 7011: "music", 7012: "puzzle", 7013: "racing", 7014: "rpg", 7015: "simulation",
                  7016: "sports", 7017: "strategy", 7018: "trivia", 7019: "word"}
FEEDS = {"grossing_games": (6014, 38), "grossing_all": (36, 38)}
for _g, _n in GAME_SUBGENRES.items():
    FEEDS[f"grossing_games_{_n}"] = (_g, 38)
COLS = ["snapshot_jst", "feed", "rank", "app_id", "bundle_id", "name", "artist", "genre", "release_date"]
MCOLS = ["app_id", "bundle_id", "name", "artist", "seller", "artist_id", "genre", "genre_ids", "release_date", "first_seen"]


def lookup(ids: list[str], meta: dict[str, dict], today: str) -> None:
    for i in range(0, len(ids), 150):
        chunk = ids[i:i + 150]
        r = fetch("https://itunes.apple.com/lookup?country=jp&lang=ja_jp&id=" + ",".join(chunk), timeout=60)
        if r.status_code != 200:
            log(SRC, f"lookup HTTP {r.status_code}")
            continue
        for x in r.json().get("results", []):
            meta[str(x.get("trackId"))] = {
                "app_id": str(x.get("trackId")), "bundle_id": x.get("bundleId", ""), "name": x.get("trackName", ""),
                "artist": x.get("artistName", ""), "seller": x.get("sellerName", ""), "artist_id": x.get("artistId", ""),
                "genre": x.get("primaryGenreName", ""), "genre_ids": "|".join(x.get("genreIds", [])),
                "release_date": (x.get("releaseDate") or "")[:10], "first_seen": today}
        for k in chunk:  # lookup に出ないID(配信停止等)も記録して再照会を避ける
            meta.setdefault(k, {"app_id": k, "first_seen": today})


def last_snapshot() -> dt.datetime | None:
    st = store.last_stamp(SRC)
    try:
        return dt.datetime.strptime(st, "%Y%m%d_%H%M").replace(tzinfo=JST) if st else None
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
    meta = store.load_meta(SRC)
    known = set(meta)
    charts: dict[str, list[str]] = {}
    try:
        for feed, (g, p) in FEEDS.items():
            r = fetch(VIEWTOP.format(g=g, p=p), timeout=60, headers=HDR)
            if r.status_code != 200:
                log(SRC, f"{feed}: HTTP {r.status_code}")
                continue
            try:
                j = r.json()
                pd_ = j["pageData"]["segmentedControl"]["segments"][0]["pageData"]
                sel = pd_["selectedChart"]
                if str(sel.get("id")) != str(p):
                    log(SRC, f"{feed}: 選択中のチャートが popId={sel.get('id')}(想定 {p})。飛ばす")
                    continue
                ids = [str(x) for x in sel["adamIds"]]
            except (ValueError, KeyError, IndexError):
                log(SRC, f"{feed}: 応答を解釈できない(仕様変更の可能性)")
                continue
            charts[feed] = ids
            for k, x in (j.get("storePlatformData", {}).get("lockup", {}).get("results", {}) or {}).items():
                if k not in meta or not meta[k].get("name"):
                    meta[k] = {"app_id": k, "bundle_id": x.get("bundleId", ""), "name": x.get("name", ""),
                               "artist": x.get("artistName", ""), "seller": "", "artist_id": x.get("artistId", ""),
                               "genre": (x.get("genreNames") or [""])[0], "genre_ids": "",
                               "release_date": (x.get("releaseDate") or "")[:10], "first_seen": f"{now:%Y-%m-%d}"}
        need = sorted({k for ids in charts.values() for k in ids if k not in meta})
        if need:
            lookup(need, meta, f"{now:%Y-%m-%d}")
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    rows = []
    for feed, ids in charts.items():
        for i, k in enumerate(ids, 1):
            m = meta.get(k, {})
            rows.append([now.isoformat(timespec="seconds"), feed, i, k, m.get("bundle_id", ""), m.get("name", ""),
                         m.get("artist", ""), m.get("genre", ""), m.get("release_date", "")])
    if rows:
        new = [meta[k] for k in sorted(set(meta) - known, key=int)]
        store.save_snapshot(SRC, f"{now:%Y%m%d_%H%M}", [r[:4] for r in rows], new, MCOLS)
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / "rank_snapshots.csv"
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLS)
            w.writerows(rows)
    noname = sum(1 for r in rows if not r[5])
    log(SRC, f"{len(rows)} 行を保存 ({len(charts)}/{len(FEEDS)} フィード、名前不明 {noname} 行、アプリ台帳 {len(meta)} 件)")


if __name__ == "__main__":
    main()
