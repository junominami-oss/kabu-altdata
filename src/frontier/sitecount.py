"""自前測定 M4・M5 の共通部品: 公開ページに表示されている「件数」を1日1回読むだけの小さな取得器。

守ること(docs/frontier.md 1-4 に各サイトの robots.txt・規約の原文を記録):
  - 毎回最初に robots.txt を読み、`*` と ClaudeBot のどちらかで対象パスが禁止なら、そのサイトは測らない。
  - 1サイト1日数リクエスト、間隔は max(サイト指定, robots の Crawl-delay, 3秒)。
  - 403/429/202/405、CAPTCHA・人間確認ページ、200以外は、そのサイトを即停止(再試行しない)して記録。
  - ログイン不要の公開ページのみ。商品・出品者など個別データは保存しない(正規表現で拾った集計値だけ)。
出力: snapshots/frontier/<meter>/YYYYMMDD.csv.gz
  列 = ts, site, code, metric, value, url, status, rule_ver, note
  note: 失敗の理由(HTTP状態、本文の長さ、<title>、抽出規則の目印語の前後)。snapshots/frontier/<meter>/log.txt にも追記する。
  pages の3番目は正規表現(1番目の括弧が数値)か、本文を受け取って [(metric, value), ...] を返す関数。
  status: ok / robots_disallow / blocked_<HTTP> / http_<HTTP> / challenge / no_match / error / skipped_after_stop
"""
from __future__ import annotations

import datetime as dt
import re
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "Mozilla/5.0", "Accept-Language": "ja"}
ROBOT_AGENTS = ("ClaudeBot", "*")
MIN_INTERVAL = 3.0
STOP_CODES = (403, 429, 202, 405)
CHALLENGE = re.compile(r"captcha|Human Verification|Access Denied|awsWaf", re.I)
COLS = ["ts", "site", "code", "metric", "value", "url", "status", "rule_ver", "note"]


def _num(s: str) -> float:
    return float(s.replace(",", "").replace(",", ""))


def strip_tags(html: str) -> str:
    x = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", "", html, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x))


def diagnose(r, rx) -> str:
    """失敗の理由を1行で。HTTP状態、本文の長さ、<title>、抽出規則の目印語(規則中の日本語)の前後の文字列。"""
    txt = r.text or ""
    t = re.search(r"<title[^>]*>(.*?)</title>", txt, flags=re.S | re.I)
    out = [f"HTTP {r.status_code}", f"{len(txt)}字", "title=" + (re.sub(r"\s+", " ", t.group(1))[:60] if t else "なし")]
    loc = r.headers.get("Location")
    if loc:
        out.append("転送先=" + loc[:100])
    if rx:
        plain = strip_tags(txt)
        keys = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", rx)
        hit = False
        for k in keys:
            i = plain.find(k)
            if i >= 0:
                out.append(f"目印「{k}」の前後=『{plain[max(0, i - 40):i + 40]}』")
                hit = True
                break
        if keys and not hit:
            out.append(f"目印{keys}が本文に無い(表示が変わったか、中身がスクリプト読み込みになった)。本文冒頭=『{plain[:80]}』")
    return " / ".join(out).replace(",", "、").replace("\n", " ")


def run_site(site: dict, ts: str) -> list[dict]:
    """site = {name, code, base, interval, rule_ver, pages: [(metric, path, regex)]}。regex の1番目の括弧が数値。"""
    rows, last = [], 0.0

    def row(metric, url, value, status, note=""):
        return {"ts": ts, "site": site["name"], "code": site["code"], "metric": metric, "value": value,
                "url": url, "status": status, "rule_ver": site.get("rule_ver", 1), "note": note}

    def fetch(url):
        nonlocal last
        w = interval - (time.time() - last)
        if w > 0:
            time.sleep(w)
        try:
            r = requests.get(url, headers=UA, timeout=60, allow_redirects=False)
        finally:
            last = time.time()
        return r

    base, interval = site["base"], max(MIN_INTERVAL, site.get("interval", MIN_INTERVAL))
    stop, stop_note = None, ""
    rp = urllib.robotparser.RobotFileParser()
    try:
        r = fetch(base + "/robots.txt")
        if r.status_code != 200 or CHALLENGE.search(r.text[:3000]):
            stop = f"blocked_{r.status_code}" if r.status_code in STOP_CODES else f"http_{r.status_code}"
            stop_note = "robots.txt: " + diagnose(r, None)
        else:
            rp.parse(r.text.splitlines())
            for a in ROBOT_AGENTS:
                cd = rp.crawl_delay(a)
                if cd:
                    interval = max(interval, float(cd))
    except requests.RequestException as e:
        stop = "error"
        stop_note = f"robots.txt 取得失敗 {type(e).__name__}: {str(e)[:150]}"
    for metric, path, rx in site["pages"]:
        url = base + path
        if stop:
            rows.append(row(metric, url, None, stop if stop.startswith(("blocked", "http", "error")) and not rows
                            else "skipped_after_stop", stop_note))
            continue
        if not all(rp.can_fetch(a, url) for a in ROBOT_AGENTS):
            rows.append(row(metric, url, None, "robots_disallow", "robots.txt が * か ClaudeBot に禁止"))
            continue
        try:
            r = fetch(url)
        except requests.RequestException as e:
            stop, stop_note = "error", f"{type(e).__name__}: {str(e)[:150]}"
            rows.append(row(metric, url, None, "error", stop_note))
            continue
        if r.status_code in STOP_CODES:
            stop, stop_note = "blocked", diagnose(r, None)
            rows.append(row(metric, url, None, f"blocked_{r.status_code}", stop_note))
            continue
        if r.status_code != 200:
            stop, stop_note = "http", diagnose(r, None)
            rows.append(row(metric, url, None, f"http_{r.status_code}", stop_note))
            continue
        r.encoding = r.apparent_encoding if r.encoding in (None, "ISO-8859-1") else r.encoding
        txt = r.text
        if len(txt) < 5000 and CHALLENGE.search(txt):
            stop, stop_note = "challenge", diagnose(r, None)
            rows.append(row(metric, url, None, "challenge", stop_note))
            continue
        if callable(rx):
            got = rx(txt)
            rows += [row(k, url, float(v), "ok") for k, v in got] or [row(metric, url, None, "no_match", diagnose(r, None))]
            continue
        m = re.search(rx, txt) or re.search(rx, strip_tags(txt))
        rows.append(row(metric, url, _num(m.group(1)), "ok") if m else row(metric, url, None, "no_match", diagnose(r, rx)))
    return rows


def run(meter: str, sites: list[dict]) -> int:
    out = ROOT / "snapshots" / "frontier" / meter
    out.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    ts = now.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    rows = []
    for s in sites:
        try:
            rs = run_site(s, ts)
        except Exception as e:  # 1サイトの失敗で全体を止めない
            rs = [{"ts": ts, "site": s["name"], "code": s["code"], "metric": "", "value": None, "url": s["base"],
                   "status": f"error:{type(e).__name__}", "rule_ver": s.get("rule_ver", 1), "note": str(e)[:200]}]
        rows += rs
        ok = sum(r["status"] == "ok" for r in rs)
        print(f"{s['name']}({s['code']}): {ok}/{len(rs)} 取得  " +
              " ".join(f"{r['metric']}={r['value']:.0f}" if r["status"] == "ok" else f"{r['metric']}={r['status']}"
                       for r in rs), flush=True)
    df = pd.DataFrame(rows, columns=COLS)
    bad = df[df.status != "ok"]
    if len(bad):  # 失敗の理由を残す(翌日以降に規則を直すための手がかり)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            for _, b in bad.iterrows():
                line = f"{ts} {b.site} {b.metric} {b.status} {b.url} :: {b.note}"
                f.write(line + "\n")
                print("  失敗: " + line, flush=True)
    p = out / f"{now.strftime('%Y%m%d')}.csv.gz"
    if p.exists():  # 同じ日に2回走らせたら、成功した値を消さない
        old = pd.read_csv(p).reindex(columns=COLS)
        good_new = set(zip(df[df.status == "ok"].site, df[df.status == "ok"].metric))
        keep = old[(old.status == "ok") & ~pd.Series(list(zip(old.site, old.metric)), index=old.index).isin(good_new)]
        df = pd.concat([keep, df[~pd.Series(list(zip(df.site, df.metric)), index=df.index).isin(
            set(zip(keep.site, keep.metric)))]], ignore_index=True)
    df.to_csv(p, index=False)
    print(f"{ts} {meter}: {int((df.status == 'ok').sum())}/{len(df)} 項目を保存 → {p.relative_to(ROOT)}", flush=True)
    return 0 if (df.status == "ok").any() else 2
