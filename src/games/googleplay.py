"""Google Play(日本)のランキングを日次スナップショットで保存する。履歴は取れないので毎日動かすこと。

  python -m src.games.googleplay            # 前回から6時間未満なら何もしない
  python -m src.games.googleplay --force

取得方法(2026-12-04 確認):
  ストアのウェブ画面が内部で使う batchexecute 呼び出し(rpcids=vyAe2)に、ランキング種別と区分を渡す。
    POST https://play.google.com/_/PlayStoreUi/data/batchexecute?rpcids=vyAe2&hl=ja&gl=JP...
    f.req = [[["vyAe2", "<gp_vyae2_template.json の [0][1][0] に件数、[0][2] に [2, 種別, 区分] を入れたもの>", null, "generic"]]]
  ログイン不要・鍵不要。1回で最大200件(500 を頼んでも200件)。応答は1回約2MB。
  種別: topgrossing(売上トップ) / topselling_free / topselling_paid。区分: GAME, GAME_ROLE_PLAYING 等, APPLICATION, COMICS...
  ひな形は公開ライブラリ google-play-scraper(MIT)の lib/list.js にある要求本体から取った。
  非公式の内部呼び出しなので、仕様変更で突然止まり得る。止まったら理由を記録して終了する(再試行を重ねない)。

出力:
  snapshots/googleplay/rank_<YYYYMMDD_HHMM>.csv.gz       git に入れる(取り直せない)。snapshot_jst, feed, rank, app_id
  snapshots/googleplay_meta/new_<YYYYMMDD_HHMM>.csv.gz   その回に初めて現れたアプリの名前・販売元(store.py 参照)
  data/games/googleplay/rank_snapshots.csv               追記式、全列(git 管理外)
全列: snapshot_jst, feed, rank, app_id, name, developer, genre, installs, score, iap_range
注意: 売上金額は分からず順位のみ。順位は取得時点のもの(Google 側の更新時刻は応答に無い)。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

from src.collect.drivers.common import ROOT, Blocked, fetch, log

from . import store

SRC = "googleplay"
OUT = ROOT / "data" / "games" / "googleplay"
JST = dt.timezone(dt.timedelta(hours=9))
URL = "https://play.google.com/_/PlayStoreUi/data/batchexecute"
TEMPLATE = json.loads((Path(__file__).parent / "gp_vyae2_template.json").read_text())
GAME_SUB = ["ACTION", "ADVENTURE", "ARCADE", "BOARD", "CARD", "CASINO", "CASUAL", "EDUCATIONAL", "MUSIC", "PUZZLE",
            "RACING", "ROLE_PLAYING", "SIMULATION", "SPORTS", "STRATEGY", "TRIVIA", "WORD"]
# feed 名 -> (種別, 区分)
FEEDS = {"grossing_games": ("topgrossing", "GAME")}
for _g in GAME_SUB:
    FEEDS[f"grossing_games_{_g.lower()}"] = ("topgrossing", f"GAME_{_g}")
FEEDS.update({
    "grossing_all": ("topgrossing", "APPLICATION"),
    "grossing_comics": ("topgrossing", "COMICS"),
    "grossing_entertainment": ("topgrossing", "ENTERTAINMENT"),
    "free_games": ("topselling_free", "GAME"),
})
COLS = ["snapshot_jst", "feed", "rank", "app_id", "name", "developer", "genre", "installs", "score", "iap_range"]
MCOLS = ["app_id", "name", "developer", "genre", "installs", "first_seen"]


def _get(x, *path):
    for p in path:
        if not isinstance(x, list) or len(x) <= p or x[p] is None:
            return None
        x = x[p]
    return x


def fetch_chart(collection: str, category: str, num: int = 200) -> list[list]:
    """1つのランキングを取り、[rank, app_id, name, developer, genre, installs, score, iap_range] の一覧を返す。"""
    inner = json.loads(json.dumps(TEMPLATE))
    inner[0][1][0] = [8, [20, num]]
    inner[0][2] = [2, collection, category]
    freq = json.dumps([[["vyAe2", json.dumps(inner, separators=(",", ":")), None, "generic"]]], separators=(",", ":"))
    r = fetch(URL, method="POST", timeout=90,
              params={"rpcids": "vyAe2", "source-path": "/store/games", "hl": "ja", "gl": "JP", "authuser": "0",
                      "soc-app": "121", "soc-platform": "1", "soc-device": "1", "rt": "c"},
              data={"f.req": freq}, headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"})
    if r.status_code != 200 or "accounts.google.com" in r.url or "/sorry/" in r.url:
        raise Blocked(f"HTTP {r.status_code} {r.url[:80]}(ログイン/CAPTCHA 要求の可能性。停止)")
    line = next((ln for ln in r.text.split("\n") if ln.startswith('[["wrb.fr"')), None)
    if line is None:
        raise RuntimeError("応答に wrb.fr 行が無い(仕様変更の可能性)")
    w = json.loads(line)[0]
    if w[2] is None:
        raise RuntimeError(f"サーバがエラーを返した: {json.dumps(w[5])[:120]}")
    apps = _get(json.loads(w[2]), 0, 1, 0, 28, 0) or []
    rows = []
    for i, a in enumerate(apps, 1):
        rows.append([i, _get(a, 0, 0, 0) or "", _get(a, 0, 3) or "", _get(a, 0, 14) or "", _get(a, 0, 5) or "",
                     _get(a, 0, 15) or "", _get(a, 0, 4, 1) or "", _get(a, 0, 29, 0) or ""])
    return rows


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
    rows, errs = [], 0
    for feed, (coll, cat) in FEEDS.items():
        try:
            got = fetch_chart(coll, cat)
        except Blocked as e:
            log(SRC, f"拒否されたため停止: {e}")
            break
        except Exception as e:  # noqa: BLE001
            errs += 1
            log(SRC, f"{feed}: 失敗 {e}")
            if errs >= 3:
                log(SRC, "失敗が3件に達したので停止(仕様変更の可能性)")
                break
            continue
        if not got:
            log(SRC, f"{feed}: 0件")
        rows += [[now.isoformat(timespec="seconds"), feed] + g for g in got]
    if rows:
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / "rank_snapshots.csv"
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLS)
            w.writerows(rows)
        meta = store.load_meta(SRC)
        new, seen = [], set()
        for r in rows:
            if r[3] and r[3] not in meta and r[3] not in seen:
                seen.add(r[3])
                new.append(dict(zip(MCOLS, [r[3], r[4], r[5], r[6], r[7], f"{now:%Y-%m-%d}"])))
        store.save_snapshot(SRC, f"{now:%Y%m%d_%H%M}", [r[:4] for r in rows], new, MCOLS)
    log(SRC, f"{len(rows)} 行を保存 ({len(set(r[1] for r in rows))}/{len(FEEDS)} フィード)")


if __name__ == "__main__":
    main()
