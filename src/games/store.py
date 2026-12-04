"""スナップショットの保存と読み込み(git に入れるので小さく保つ)。

  snapshots/<store>/rank_<YYYYMMDD_HHMM>.csv.gz      snapshot_jst, feed, rank, app_id だけ
  snapshots/<store>_meta/new_<YYYYMMDD_HHMM>.csv.gz  その回に初めて現れたアプリの名前・販売元など(追記のみ。既存ファイルは書き換えない)
store は googleplay / appstore200。既存の snapshots/appstore/(RSS 上位100、別担当)は名前入りの旧形式で、load_ranks が両方読める。
"""
from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path

from src.collect.drivers.common import ROOT, atomic_write_bytes

SNAPROOT = ROOT / "snapshots"
RANK_COLS = ["snapshot_jst", "feed", "rank", "app_id"]


def _gz_csv(path: Path, cols: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    w.writerows(rows)
    atomic_write_bytes(path, gzip.compress(buf.getvalue().encode("utf-8"), 9))


def load_meta(store: str) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for f in sorted((SNAPROOT / f"{store}_meta").glob("new_*.csv.gz")):
        with gzip.open(f, "rt", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                meta[r["app_id"]] = r
    return meta


def save_snapshot(store: str, stamp: str, rank_rows: list[list], new_meta: list[dict], meta_cols: list[str]) -> None:
    """rank_rows: [snapshot_jst, feed, rank, app_id]。new_meta: 今回初めて現れたアプリだけ。"""
    _gz_csv(SNAPROOT / store / f"rank_{stamp}.csv.gz", RANK_COLS, rank_rows)
    if new_meta:
        _gz_csv(SNAPROOT / f"{store}_meta" / f"new_{stamp}.csv.gz", meta_cols,
                [[m.get(c, "") for c in meta_cols] for m in new_meta])


def last_stamp(store: str) -> str | None:
    fs = sorted((SNAPROOT / store).glob("rank_*.csv.gz"))
    return fs[-1].name[5:18] if fs else None


def load_ranks(store: str):
    """全スナップショットを1つの DataFrame にして返す(name, publisher を付ける)。pandas が要る。"""
    import pandas as pd
    fs = sorted((SNAPROOT / store).glob("rank_*.csv.gz"))
    if not fs:
        return pd.DataFrame(columns=RANK_COLS + ["name", "publisher"])
    d = pd.concat([pd.read_csv(f, dtype=str) for f in fs], ignore_index=True)
    d["rank"] = d["rank"].astype(int)
    if store == "appstore":  # 旧形式(名前入り)
        d = d.rename(columns={"artist": "publisher"})
        return d[RANK_COLS + ["name", "publisher"]]
    meta = load_meta(store)
    pub = "developer" if store == "googleplay" else "artist"
    d["name"] = d["app_id"].map(lambda k: meta.get(k, {}).get("name", ""))
    d["publisher"] = d["app_id"].map(lambda k: meta.get(k, {}).get(pub, ""))
    return d
