"""JEPX スポット市場(一日前市場)の30分コマ価格を年度別に取得し、日次に集計する。

  python -m src.collect.drivers.jepx           # 当年度(と未取得の過年度)を更新
  python -m src.collect.drivers.jepx --all     # 2005年度から全部取り直す

出力:
  data/drivers/jepx/raw/spot_summary_<年度>.csv   (取得したまま, Shift_JIS)
  data/drivers/jepx/spot_daily.csv                 (受渡日 × {system,各エリア} × {all,day,night,peak} の平均, 約定量)
定義: day = コマ17〜44(8:00〜22:00), night = それ以外, peak = コマ27〜36(13:00〜18:00)。
注意: スポットは受渡日の前日10時ごろに約定・公表される。受渡日 D の値は D-1 の昼には既知。
      ファイルには翌日受渡分まで入る。
"""
from __future__ import annotations

import argparse
import datetime as dt
import io

import pandas as pd

from .common import DATA, Blocked, atomic_write_bytes, fetch, log

SRC = "jepx"
OUT = DATA / "jepx"
FIRST_FY = 2005
AREAS = {"システムプライス": "system", "北海道": "hokkaido", "東北": "tohoku", "東京": "tokyo", "中部": "chubu", "北陸": "hokuriku",
         "関西": "kansai", "中国": "chugoku", "四国": "shikoku", "九州": "kyushu"}


def fiscal_year(d: dt.date) -> int:
    return d.year if d.month >= 4 else d.year - 1


def download(fy: int) -> bool:
    r = fetch("https://www.jepx.jp/_download.php", method="POST",
              data={"dir": "spot_summary", "file": f"spot_summary_{fy}.csv"},
              headers={"Referer": "https://www.jepx.jp/electricpower/market-data/spot/"})
    if r.status_code != 200 or len(r.content) < 1000:
        log(SRC, f"{fy}年度: 取得できず status={r.status_code} bytes={len(r.content)}")
        return False
    atomic_write_bytes(OUT / "raw" / f"spot_summary_{fy}.csv", r.content)
    return True


def build() -> None:
    parts = []
    for p in sorted((OUT / "raw").glob("spot_summary_*.csv")):
        d = pd.read_csv(io.BytesIO(p.read_bytes()), encoding="cp932")
        parts.append(d)
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    ren = {"受渡日": "date", "時刻コード": "slot", "約定総量(kWh)": "volume_kwh"}
    for c in d.columns:
        for k, v in AREAS.items():
            if k in c and "プライス" in c:
                ren[c] = v
    d = d.rename(columns=ren)
    cols = [v for v in AREAS.values() if v in d.columns]
    d["date"] = pd.to_datetime(d["date"]).dt.date.astype(str)
    d = d.drop_duplicates(["date", "slot"], keep="last")
    for c in cols + ["volume_kwh"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    day = d["slot"].between(17, 44)
    peak = d["slot"].between(27, 36)
    out = d.groupby("date").agg(n_slots=("slot", "count"), volume_kwh=("volume_kwh", "sum"))
    for c in cols:
        out[f"{c}_all"] = d.groupby("date")[c].mean()
        out[f"{c}_day"] = d[day].groupby("date")[c].mean()
        out[f"{c}_night"] = d[~day].groupby("date")[c].mean()
        out[f"{c}_peak"] = d[peak].groupby("date")[c].mean()
        out[f"{c}_max"] = d.groupby("date")[c].max()
    out.round(4).reset_index().to_csv(OUT / "spot_daily.csv", index=False)
    log(SRC, f"日次集計 {len(out)} 日 ({out.index.min()}〜{out.index.max()})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    cur = fiscal_year(dt.date.today())
    try:
        for fy in range(FIRST_FY, cur + 1):
            have = (OUT / "raw" / f"spot_summary_{fy}.csv").exists()
            # 過年度は一度取れば不変。当年度と、年度替わり直後の前年度だけ取り直す。
            if have and not a.all and fy < cur and not (fy == cur - 1 and dt.date.today().month == 4):
                continue
            download(fy)
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    build()


if __name__ == "__main__":
    main()
