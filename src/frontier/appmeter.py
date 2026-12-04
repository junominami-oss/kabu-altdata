"""自前測定 M1: アプリの「評価件数の日次増分」と順位を毎日記録する(ゲーム以外の消費者向けアプリ)。

何の業績を先読みする測定か:
  評価件数(userRatingCount)は累計値で、その日次増分は「その日に評価を付けた利用者数」=新規導入・利用の活発さの代理。
  小売・外食の公式アプリ(会員数、来店頻度)、フリマ・決済・証券・求人・予約アプリ(取扱高、口座数、稼働会員)の
  月次・四半期の利用者数/取扱高の変化を、決算や月次開示より前に測る。順位だけでは「100位圏外」を測れないが、
  評価件数は圏外でも毎日同じ条件で測れる。
どの会社に効くか: seller 名が上場会社と一致するアプリ(自動照合。listed_code 列)。照合できないものも全部記録しておく。
毎日同じ条件か: itunes.apple.com の lookup API(country=jp)。1日1回、同じアプリ集合(=過去に一度でも順位表に出たもの全部)。
  Apple が件数の集計方法を変えることがある(2017年に現バージョン→全バージョン等)。段差は増分の外れ値として検出する。
個人情報: レビュー本文・投稿者名は保存しない(日別×星別の件数だけ)。

出力(すべて小さな圧縮CSV。履歴は後から取れないので snapshots/ に置いて commit する):
  snapshots/frontier/appmeter/universe.csv            これまでに見たアプリ(app_id, name, seller, genre, first_seen, listed_code)
  snapshots/frontier/appmeter/rank_YYYYMMDD.csv.gz    ジャンル×(無料/セールス)の順位
  snapshots/frontier/appmeter/meta_YYYYMMDD.csv.gz    評価件数・平均評価・版・更新日・価格
  snapshots/frontier/appmeter/reviews_YYYYMMDD.csv.gz 上場会社と照合できたアプリの直近レビュー50件を 日×星 で集計

使い方: python -m src.frontier.appmeter        (1日1回。間隔 1.2 秒、403/429 で即停止)
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "snapshots" / "frontier" / "appmeter"
UNIVERSE = OUT / "universe.csv"
UA = {"User-Agent": "Mozilla/5.0"}
GENRES = {6024: "ショッピング", 6015: "ファイナンス", 6023: "フード/ドリンク", 6012: "ライフスタイル", 6003: "旅行",
          6013: "ヘルスケア/フィットネス", 6000: "ビジネス", 6016: "エンターテインメント", 6005: "SNS", 6007: "仕事効率化",
          6010: "ナビゲーション", 6017: "教育", 6020: "メディカル", 6009: "ニュース", 6018: "ブック", 6011: "ミュージック",
          6008: "写真/ビデオ", 6004: "スポーツ", 6002: "ユーティリティ"}
FEEDS = ["topfreeapplications", "topgrossingapplications"]
MAX_REVIEW_APPS = 150
_last = 0.0


class Blocked(Exception):
    pass


def get(url: str) -> requests.Response:
    global _last
    w = 1.2 - (time.time() - _last)
    if w > 0:
        time.sleep(w)
    r = requests.get(url, headers=UA, timeout=60)
    _last = time.time()
    if r.status_code in (403, 429):
        raise Blocked(f"{r.status_code} {url}")
    return r


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"株式会社|\(株\)|有限会社|合同会社|,?\s*(inc|co|ltd|corp|corporation|k\.k|kk|company|limited|holdings)\.?", "", s)
    s = s.replace("ホールディングス", "").replace("グループ", "").replace("hd", "")
    return re.sub(r"[\s\.,・\-&'’]", "", s)


def listed_map() -> dict[str, str]:
    u = pd.read_parquet(ROOT / "data" / "universe" / "listed.parquet")
    u = u[u["sector33"] != "-"]
    m = {}
    for c, n in zip(u["code"], u["name"]):
        k = norm(n)
        if len(k) >= 2:
            m[k] = c
    return m


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    tag = today.strftime("%Y%m%d")
    ts = today.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    uni = pd.read_csv(UNIVERSE, dtype=str) if UNIVERSE.exists() else pd.DataFrame(
        columns=["app_id", "name", "seller", "genre", "first_seen", "listed_code"])
    ranks = []
    try:
        for gid, gname in GENRES.items():
            for feed in FEEDS:
                r = get(f"https://itunes.apple.com/jp/rss/{feed}/limit=100/genre={gid}/json")
                if r.status_code != 200:
                    print(f"rank {gid} {feed}: HTTP {r.status_code}", flush=True)
                    continue
                ent = r.json().get("feed", {}).get("entry", [])
                if isinstance(ent, dict):
                    ent = [ent]
                for i, e in enumerate(ent, 1):
                    ranks.append({"ts": ts, "genre_id": gid, "genre": gname, "feed": feed, "rank": i,
                                  "app_id": e["id"]["attributes"]["im:id"], "name": e["im:name"]["label"],
                                  "artist": e["im:artist"]["label"]})
        rk = pd.DataFrame(ranks)
        rk.to_csv(OUT / f"rank_{tag}.csv.gz", index=False)
        ids = list(dict.fromkeys(list(uni["app_id"]) + list(rk["app_id"])))
        meta = []
        for i in range(0, len(ids), 150):
            r = get("https://itunes.apple.com/lookup?country=jp&id=" + ",".join(ids[i:i + 150]))
            if r.status_code != 200:
                print(f"lookup {i}: HTTP {r.status_code}", flush=True)
                continue
            for a in r.json().get("results", []):
                if a.get("wrapperType") != "software":
                    continue
                meta.append({"ts": ts, "app_id": str(a["trackId"]), "name": a.get("trackName"), "seller": a.get("sellerName"),
                             "artist": a.get("artistName"), "genre": a.get("primaryGenreName"),
                             "rating_count": a.get("userRatingCount"), "avg_rating": a.get("averageUserRating"),
                             "rating_count_curver": a.get("userRatingCountForCurrentVersion"),
                             "version": a.get("version"), "cur_ver_date": a.get("currentVersionReleaseDate"),
                             "release_date": a.get("releaseDate"), "price": a.get("price"), "bytes": a.get("fileSizeBytes")})
        mt = pd.DataFrame(meta)
        mt.to_csv(OUT / f"meta_{tag}.csv.gz", index=False)
        lm = listed_map()
        known = set(uni["app_id"])
        new = mt[~mt["app_id"].isin(known)]
        add = pd.DataFrame({"app_id": new["app_id"], "name": new["name"], "seller": new["seller"], "genre": new["genre"],
                            "first_seen": tag, "listed_code": [lm.get(norm(s), "") for s in new["seller"]]})
        uni = pd.concat([uni, add], ignore_index=True)
        uni.to_csv(UNIVERSE, index=False)
        # 上場会社と照合できたアプリのレビュー(日×星の件数だけ)
        tgt = uni[uni["listed_code"].fillna("") != ""].merge(mt[["app_id", "rating_count"]], on="app_id", how="left")
        tgt = tgt.sort_values("rating_count", ascending=False).head(MAX_REVIEW_APPS)
        rows = []
        for aid in tgt["app_id"]:
            r = get(f"https://itunes.apple.com/jp/rss/customerreviews/page=1/id={aid}/sortby=mostrecent/json")
            if r.status_code != 200:
                continue
            try:
                ent = r.json().get("feed", {}).get("entry", [])
            except ValueError:
                continue
            if isinstance(ent, dict):
                ent = [ent]
            c = Counter()
            for e in ent:
                if "im:rating" not in e:
                    continue
                c[(e["updated"]["label"][:10], e["im:rating"]["label"], e.get("im:version", {}).get("label", ""))] += 1
            for (d, star, ver), n in c.items():
                rows.append({"ts": ts, "app_id": aid, "review_date": d, "star": star, "version": ver, "n": n})
        pd.DataFrame(rows, columns=["ts", "app_id", "review_date", "star", "version", "n"]).to_csv(
            OUT / f"reviews_{tag}.csv.gz", index=False)
        print(f"{ts} rank {len(rk)} 行 / meta {len(mt)} アプリ / 上場照合 {int((uni.listed_code.fillna('') != '').sum())} / "
              f"review 集計 {len(rows)} 行", flush=True)
    except Blocked as e:
        print(f"停止(拒否された): {e}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
