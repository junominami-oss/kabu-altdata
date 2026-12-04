"""気象庁「過去の気象データ検索」から主要都市の月別値を取得する(鍵不要、HTML の表)。

  python -m src.collect.drivers.jma            # 前回取得から20日未満の系列は飛ばす
  python -m src.collect.drivers.jma --force

出力: data/drivers/jma/monthly.csv (station, element, ym, value, flag)
  element: tavg(日平均気温の月平均℃) tmax(日最高気温の月平均℃) tmin(日最低気温の月平均℃)
           sun(日照時間h) precip(降水量mm) snow(降雪の深さ合計cm)
  flag: ")" 準正常値, "]" 資料不足値(当月の途中集計など。value は入れるが検証では除外すること), "" 正常
注意: 月の値は翌月初に確定。観測所の移転で系列に段差がある場合がある(東京は2014年12月に移転)。
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time

import pandas as pd

from .common import DATA, Blocked, fetch, log

SRC = "jma"
OUT = DATA / "jma"
STATIONS = {  # name: (prec_no, block_no)
    "sapporo": (14, 47412), "sendai": (34, 47590), "niigata": (54, 47604), "kanazawa": (56, 47605),
    "tokyo": (44, 47662), "nagoya": (51, 47636), "osaka": (62, 47772), "hiroshima": (67, 47765),
    "takamatsu": (72, 47891), "fukuoka": (82, 47807), "kagoshima": (88, 47827), "naha": (91, 47936),
}
ELEMENTS = {"tavg": "a1", "tmax": "a2", "tmin": "a3", "sun": "p4", "precip": "p5", "snow": "p6"}


def fetch_series(st: str, el: str) -> pd.DataFrame:
    prec, block = STATIONS[st]
    url = (f"https://www.data.jma.go.jp/stats/etrn/view/monthly_s3.php?prec_no={prec}&block_no={block}"
           f"&year=&month=&day=&view={ELEMENTS[el]}")
    t = fetch(url, timeout=60).content.decode("utf-8", "replace")
    tab = pd.read_html(io.StringIO(t))[0].astype(str)
    rows = []
    for _, r in tab.iterrows():
        if not re.fullmatch(r"\d{4}", str(r.iloc[0])):
            continue
        for m in range(1, 13):
            s = str(r.iloc[m]).strip()
            mm = re.match(r"^(-?\d+(?:\.\d+)?)\s*([\)\]])?$", s)
            if not mm:
                continue  # 欠測("×", "///", "--" 等)
            rows.append((st, el, int(str(r.iloc[0])) * 100 + m, float(mm.group(1)), mm.group(2) or ""))
    return pd.DataFrame(rows, columns=["station", "element", "ym", "value", "flag"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    sp, dp = OUT / "state.json", OUT / "monthly.csv"
    state = json.loads(sp.read_text()) if sp.exists() else {}
    df = pd.read_csv(dp, keep_default_na=False) if dp.exists() else pd.DataFrame(columns=["station", "element", "ym", "value", "flag"])
    n = 0
    try:
        for st in STATIONS:
            for el in ELEMENTS:
                k = f"{st}:{el}"
                if not a.force and time.time() - state.get(k, 0) < 20 * 86400:
                    continue
                try:
                    new = fetch_series(st, el)
                except Blocked:
                    raise
                except Exception as e:  # noqa: BLE001
                    log(SRC, f"{k}: 失敗 {e}")
                    continue
                if new.empty:
                    log(SRC, f"{k}: 0件")
                    continue
                df = pd.concat([df[~((df.station == st) & (df.element == el))], new], ignore_index=True)
                state[k] = time.time()
                n += 1
                if n % 12 == 0:
                    df.to_csv(dp, index=False)
                    sp.write_text(json.dumps(state))
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    df.sort_values(["station", "element", "ym"]).to_csv(dp, index=False)
    sp.write_text(json.dumps(state))
    log(SRC, f"{n} 系列を更新, 計 {len(df)} 行")


if __name__ == "__main__":
    main()
