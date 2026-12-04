"""e-Stat の「ファイルから探す」に載っている統計表ファイル(Excel/CSV)を、鍵なしで定期取得する汎用収集。

www.meti.go.jp は 2026-12-04 時点でこのセッションから 403(全ページ)で使えないため、
経産省の鉱工業指数・商業動態統計・第3次産業活動指数は e-Stat 掲載分を取る。

  python -m src.collect.drivers.estat_files            # 全セットの差分(更新日が変わったファイルだけ)
  python -m src.collect.drivers.estat_files --only iip_2020

出力:
  data/drivers/estat_files/<set>/<statInfId>_<更新日>.<ext>   取得したまま(版ごとに残る)
  data/drivers/estat_files/manifest.csv                        追記式
  data/drivers/estat_files/tidy/<set>.parquet                  解釈できたものだけ縦持ち(parse_* 参照)
セットを足すときは SETS に e-Stat の一覧ページのクエリ(ファイルが直接並ぶ階層)を書くだけでよい。
"""
from __future__ import annotations

import argparse
import csv
import html
import re

import pandas as pd

from .common import DATA, Blocked, atomic_write_bytes, fetch, log, now_iso

SRC = "estat_files"
OUT = DATA / "estat_files"
BASE = "https://www.e-stat.go.jp"
SETS = {
    # 鉱工業指数 2020年基準 時系列(2018年1月〜): 業種別/財別/品目別 × 月次/四半期 × 季調/原
    "iip_2020": "layout=datalist&toukei=00550300&tstat=000001022877&cycle=0&tclass1=000001205860&tclass2val=0",
    # 鉱工業指数 2015年基準 時系列(2013年1月〜), 2010年基準(2008年1月〜)  ※旧基準。更新されない
    "iip_2015": "layout=datalist&toukei=00550300&tstat=000001022877&cycle=0&tclass1=000001121075&tclass2val=0",
    "iip_2010": "layout=datalist&toukei=00550300&tstat=000001022877&cycle=0&tclass1=000001068084&tclass2val=0",
    # 商業動態統計 時系列データ(業種別販売額、百貨店・スーパー、コンビニ、家電量販、ドラッグストア、ホームセンター)
    "shogyo_ts": "layout=datalist&toukei=00550030&tstat=000001081875&cycle=0&tclass1=000001081879&tclass2val=0",
    # 第3次産業活動指数 2020年基準(月次・四半期)
    "ita_2020": ("layout=datalist&toukei=00550360&tstat=000001041132&cycle=1&tclass1=000001041136"
                 "&tclass2=000001228405&tclass3=000001228406&tclass4val=0"),
}
MANIFEST = OUT / "manifest.csv"
MAN_COLS = ["set", "stat_inf_id", "title", "file_type", "estat_updated", "path", "bytes", "fetched_at"]
EXT = {"EXCEL": "xlsx", "CSV": "csv", "PDF": "pdf"}


def list_files(query: str) -> list[dict]:
    out, page, seen = [], 1, set()
    while True:
        t = fetch(f"{BASE}/stat-search/files?page={page}&{query}").text
        n0 = len(out)
        for a in t.split('<article class="stat-dataset_list-item">')[1:]:
            m = re.search(r'file-download\?statInfId=(\d+)&(?:amp;)?fileKind=(\d)"[^>]*?data-file_type="(EXCEL|CSV)"', a, re.S)
            if not m or m.group(1) in seen:
                continue
            seen.add(m.group(1))
            title = re.search(r'js-data"[^>]*>\s*(.*?)\s*</a>', a, re.S)
            upd = re.search(r"公開（更新）日(?:&nbsp;)*</span>\s*([\d-]+)", a)
            out.append({"stat_inf_id": m.group(1), "file_kind": m.group(2), "file_type": m.group(3),
                        "title": re.sub(r"\s+", " ", html.unescape(title.group(1))) if title else "",
                        "estat_updated": upd.group(1) if upd else ""})
        if len(out) == n0 or f"page={page + 1}&" not in html.unescape(t):
            break
        page += 1
    return out


def collect(name: str, query: str) -> int:
    man = pd.read_csv(MANIFEST, dtype=str) if MANIFEST.exists() else pd.DataFrame(columns=MAN_COLS)
    have = set(zip(man["stat_inf_id"], man["estat_updated"]))
    n = 0
    for f in list_files(query):
        if (f["stat_inf_id"], f["estat_updated"]) in have:
            continue
        r = fetch(f"{BASE}/stat-search/file-download?statInfId={f['stat_inf_id']}&fileKind={f['file_kind']}")
        if r.status_code != 200 or len(r.content) < 200:
            log(SRC, f"{name} {f['stat_inf_id']}: 取得できず status={r.status_code}")
            continue
        cd = r.headers.get("content-disposition", "")
        ext = (re.search(r"\.(\w+)\"?$", cd.strip()) or [None, EXT[f["file_type"]]])[1].lower()
        rel = f"{name}/{f['stat_inf_id']}_{f['estat_updated']}.{ext}"
        atomic_write_bytes(OUT / rel, r.content)
        new = not MANIFEST.exists()
        with open(MANIFEST, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=MAN_COLS)
            if new:
                w.writeheader()
            w.writerow({"set": name, "stat_inf_id": f["stat_inf_id"], "title": f["title"], "file_type": f["file_type"],
                        "estat_updated": f["estat_updated"], "path": rel, "bytes": len(r.content), "fetched_at": now_iso()})
        n += 1
    log(SRC, f"{name}: 新規/更新 {n} ファイル")
    return n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for name, q in SETS.items():
            if a.only and name not in a.only.split(","):
                continue
            collect(name, q)
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    try:
        from .estat_tidy import build_all
        build_all()
    except Exception as e:  # noqa: BLE001
        log(SRC, f"tidy 変換失敗: {e}")


if __name__ == "__main__":
    main()
