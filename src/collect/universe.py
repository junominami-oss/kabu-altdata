"""東証上場銘柄一覧 (JPX data_j.xlsx) を取得して data/universe/listed.parquet に保存する。

注意: これは「取得時点の上場銘柄」であり、市場区分・規模区分も現時点のもの。
過去時点の区分ではないので、検証で使うときは先読み(生存バイアス)になることを明記すること。
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "universe"
PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
UA = "Mozilla/5.0"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    r = requests.get(PAGE, headers={"User-Agent": UA}, timeout=60)
    if r.status_code in (403, 429):
        print(f"拒否されたため停止: HTTP {r.status_code}")
        return 2
    r.raise_for_status()
    m = re.search(r'href="([^"]*data_j\.xlsx?)"', r.text)
    if not m:
        print("data_j のリンクが見つからない")
        return 1
    url = "https://www.jpx.co.jp" + m.group(1)
    x = requests.get(url, headers={"User-Agent": UA}, timeout=120)
    x.raise_for_status()
    (OUT / Path(url).name).write_bytes(x.content)
    df = pd.read_excel(io.BytesIO(x.content), dtype=str)
    df = df.rename(columns={
        "日付": "asof", "コード": "code", "銘柄名": "name", "市場・商品区分": "market",
        "33業種コード": "sector33_code", "33業種区分": "sector33", "17業種コード": "sector17_code",
        "17業種区分": "sector17", "規模コード": "size_code", "規模区分": "size_class"})
    df.to_parquet(OUT / "listed.parquet", index=False)
    print(f"{len(df)} 銘柄 (asof {df['asof'].iloc[0]})")
    print(df["market"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
