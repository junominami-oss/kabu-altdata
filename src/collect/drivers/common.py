"""ドライバー(実体経済データ)収集の共通部品。

- 取得は低頻度(ホストごとに最小間隔)、一般的な User-Agent、個人情報は送らない。
- 403/429 を受けたら Blocked を投げ、そのホストへの取得をその回は止める(再試行を重ねない)。
- データは data/drivers/ 以下(git 管理外)。
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "drivers"
UA = "Mozilla/5.0"  # 長い UA だと Yahoo が 429 を返すことを確認(2026-12-04)

MIN_INTERVAL = {  # 秒
    "query1.finance.yahoo.com": 1.0,
    "query2.finance.yahoo.com": 1.0,
    "www.e-stat.go.jp": 1.2,
    "www.customs.go.jp": 1.5,
    "www.jepx.jp": 2.0,
    "www.data.jma.go.jp": 1.2,
    "www.stat-search.boj.or.jp": 2.0,
    "www.meti.go.jp": 1.5,
    "itunes.apple.com": 1.5,
}
_last: dict[str, float] = {}
_blocked: set[str] = set()
_session = requests.Session()
_session.headers["User-Agent"] = UA


class Blocked(RuntimeError):
    """403/429 等で拒否された。再試行せず報告する。"""


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def log(source: str, msg: str) -> None:
    line = f"{now_iso()} [{source}] {msg}"
    print(line, flush=True)
    p = DATA / "_logs"
    p.mkdir(parents=True, exist_ok=True)
    with open(p / f"{source}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(url: str, *, method: str = "GET", timeout: int = 120, retries: int = 2, **kw) -> requests.Response:
    """行儀のよい取得。403/429 は即 Blocked。5xx/通信エラーは間隔を空けて少数回だけ再試行。"""
    host = urlparse(url).netloc
    if host in _blocked:
        raise Blocked(f"{host} は今回の実行で拒否済み")
    err: Exception | None = None
    for i in range(retries + 1):
        wait = MIN_INTERVAL.get(host, 1.5) - (time.time() - _last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        try:
            r = _session.request(method, url, timeout=timeout, **kw)
        except requests.RequestException as e:  # 通信エラー
            _last[host] = time.time()
            err = e
            time.sleep(5 * (i + 1))
            continue
        _last[host] = time.time()
        if r.status_code in (403, 429):
            _blocked.add(host)
            raise Blocked(f"{host} が {r.status_code} を返した: {url}")
        if r.status_code >= 500:
            err = RuntimeError(f"HTTP {r.status_code} {url}")
            time.sleep(5 * (i + 1))
            continue
        return r
    raise RuntimeError(f"取得失敗 {url}: {err}")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def atomic_write_bytes(path: Path, b: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b)
    tmp.replace(path)
