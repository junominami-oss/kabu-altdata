"""日銀 時系列統計データ検索サイトの API(鍵不要)から物価指数を取得する。

  python -m src.collect.drivers.boj

対象(2020年基準のみ。過去基準は接続系列が 2020 年基準側に含まれる):
  PR01 企業物価指数(国内・輸出・輸入[円/契約通貨]、品目別)  接頭辞 PRCG20_
  PR02 企業向けサービス価格指数                             接頭辞 PRCS20_
出力:
  data/drivers/boj/<DB>_meta.csv             系列コード・名称・分類・期間・最終更新日
  data/drivers/boj/<DB>_values.parquet       (series_code, ym, value) 最新版
  data/drivers/boj/vintages/<DB>_<最終更新日>.parquet  公表のたびに1つ残す(今後の版管理用)
API: /api/v1/getMetadata?db=..  /api/v1/getDataCode?db=..&code=a,b,..(最大250)&startPosition=..
注意: 企業物価指数は翌月第8営業日ごろ 8:50 公表(速報)。過去値は遡及訂正される(現時点版)。
"""
from __future__ import annotations

import pandas as pd

from .common import DATA, Blocked, fetch, log

SRC = "boj"
OUT = DATA / "boj"
API = "https://www.stat-search.boj.or.jp/api/v1"
TARGETS = {"PR01": "PRCG20_", "PR02": "PRCS20_"}


def get_meta(db: str) -> pd.DataFrame:
    j = fetch(f"{API}/getMetadata?format=json&lang=jp&db={db}", timeout=300).json()
    if j.get("STATUS") != 200:
        raise RuntimeError(f"{db} metadata: {j.get('MESSAGE')}")
    rs = [x for x in j["RESULTSET"] if x.get("SERIES_CODE")]
    return pd.DataFrame(rs)[["SERIES_CODE", "NAME_OF_TIME_SERIES_J", "UNIT_J", "FREQUENCY", "CATEGORY_J",
                             "START_OF_THE_TIME_SERIES", "END_OF_THE_TIME_SERIES", "LAST_UPDATE"]]


def get_values(db: str, codes: list[str]) -> pd.DataFrame:
    parts = []
    for i in range(0, len(codes), 250):
        chunk, pos = codes[i:i + 250], None
        while True:
            params = {"format": "json", "lang": "jp", "db": db, "code": ",".join(chunk)}
            if pos:
                params["startPosition"] = pos
            j = fetch(f"{API}/getDataCode", params=params, timeout=300).json()
            if j.get("STATUS") != 200:
                raise RuntimeError(f"{db} data: {j.get('MESSAGE')}")
            for s in j["RESULTSET"]:
                v = s["VALUES"]
                parts.append(pd.DataFrame({"series_code": s["SERIES_CODE"], "ym": v["SURVEY_DATES"], "value": v["VALUES"]}))
            pos = j.get("NEXTPOSITION")
            if not pos:
                break
    df = pd.concat(parts, ignore_index=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"])


def main(argv=None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for db, prefix in TARGETS.items():
            meta = get_meta(db)
            # 1回の要求に期種(月次/四半期/年)を混ぜられないので月次だけ
            meta = meta[meta.SERIES_CODE.str.startswith(prefix) & (meta.FREQUENCY == "MONTHLY")].reset_index(drop=True)
            last = str(meta.LAST_UPDATE.astype(str).max())
            vp = OUT / "vintages" / f"{db}_{last}.parquet"
            if vp.exists() and (OUT / f"{db}_values.parquet").exists():
                log(SRC, f"{db}: 最終更新日 {last} は取得済み")
                continue
            df = get_values(db, meta.SERIES_CODE.tolist())
            meta.to_csv(OUT / f"{db}_meta.csv", index=False)
            df.to_parquet(OUT / f"{db}_values.parquet", index=False)
            vp.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(vp, index=False)
            log(SRC, f"{db}: {df.series_code.nunique()}/{len(meta)} 系列, {len(df)} 点, {df.ym.min()}〜{df.ym.max()}, 最終更新 {last}")
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    except Exception as e:  # noqa: BLE001
        log(SRC, f"失敗: {e}")


if __name__ == "__main__":
    main()
