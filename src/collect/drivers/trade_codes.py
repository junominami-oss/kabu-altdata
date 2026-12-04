"""貿易統計のコード表(国名符号、概況品コードと対応HS)を税関サイトから取得する。

  python -m src.collect.drivers.trade_codes

出力: data/drivers/trade/codes/country.csv            (country, name, area, note)
      data/drivers/trade/codes/gaikyo_<exp|imp>_<年>.csv (code, unit, name, hs_codes)
      data/drivers/trade/codes/hs9_<exp|imp>_<版>.csv   (hs9, hs6, name, name_full, unit1, unit2)
HS9桁の品名は 輸出統計品目表(/yusyutu/<版>/data/j_NN.htm) と 実行関税率表(/tariff/<版>/data/j_NN.htm) を類ごとに読む。
品名は現行版のみ。HS は 2007/2012/2017/2022 年に改正があり、過去年のコードは現行表に無いものがある。
"""
from __future__ import annotations

import datetime as dt
import re
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from .common import DATA, Blocked, fetch, log

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
OUT = DATA / "trade" / "codes"
BASE = "https://www.customs.go.jp/toukei/sankou"


def rows_of(url: str) -> list[list[str]]:
    r = fetch(url, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} {url}")
    s = BeautifulSoup(r.content.decode("cp932", "replace"), "lxml")
    return [[c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])] for tr in s.find_all("tr")]


def country() -> None:
    out, area = [], ""
    for r in rows_of(f"{BASE}/dgorder/a1.htm"):
        if len(r) == 4 and re.fullmatch(r"\d{3}", r[1]):
            area = r[0]
            r = r[1:]
        if len(r) == 3 and re.fullmatch(r"\d{3}", r[0]):
            out.append({"country": r[0], "name": r[1], "area": area, "note": r[2]})
    pd.DataFrame(out).to_csv(OUT / "country.csv", index=False)
    log("trade", f"国名符号 {len(out)} 件")


def gaikyo(year: int) -> None:
    for flow, s in (("exp", "e"), ("imp", "i")):
        out = []
        for r in rows_of(f"{BASE}/code/GH{year}01{s}.html"):
            if len(r) == 4 and re.fullmatch(r"\d{1,8}", r[0]):
                out.append({"code": r[0], "unit": r[1], "name": r[2], "hs_codes": r[3]})
        if out:
            pd.DataFrame(out).to_csv(OUT / f"gaikyo_{flow}_{year}.csv", index=False)
        log("trade", f"概況品コード {flow} {year}: {len(out)} 件")


def hs9(flow: str, edition: str) -> None:
    """類ごとのページから HS9 と品名を作る。name_full は上位の見出しを " > " でつないだもの。"""
    root = "yusyutu" if flow == "exp" else "tariff"
    out = []
    for ch in range(1, 98):
        if ch == 77:
            continue
        try:
            rows = rows_of(f"https://www.customs.go.jp/{root}/{edition}/data/j_{ch:02d}.htm")
        except Blocked:
            raise
        except Exception as e:  # noqa: BLE001
            log("trade", f"HS品名 {flow} 第{ch}類: {e}")
            continue
        hs6, stack = "", []  # stack: (dash数, 名称)
        for r in rows:
            if len(r) < 4:
                continue
            c0, c1, name = r[0].strip(), r[1].strip(), r[2].strip()
            m4 = re.fullmatch(r"(\d{2})\.(\d{2})", c0)
            m6 = re.fullmatch(r"(\d{4})\.(\d{2})", c0)
            if not (m4 or m6 or c0 == ""):
                continue
            depth = len(re.match(r"^[－\-\s]*", name).group(0).replace(" ", "").replace("\u3000", ""))
            clean = re.sub(r"^[－\-\s]+", "", name)
            if m4:
                stack, hs6 = [(-1, clean)], ""
                continue
            if m6:
                hs6 = m6.group(1) + m6.group(2)
            stack = [x for x in stack if x[0] < depth] + [(depth, clean)]
            if re.fullmatch(r"\d{3}", c1) and hs6:
                out.append({"hs9": hs6 + c1, "hs6": hs6, "name": clean, "name_full": " > ".join(x[1] for x in stack),
                            "unit1": r[3].strip() if len(r) > 3 else "", "unit2": r[4].strip() if len(r) > 4 else ""})
    if out:
        if flow == "imp":  # 実行関税率表は品名の右が税率の列なので、単位は入れない(単位は統計データ側にある)
            for o in out:
                o["unit1"] = o["unit2"] = ""
        pd.DataFrame(out).drop_duplicates("hs9").to_csv(OUT / f"hs9_{flow}_{edition}.csv", index=False)
    log("trade", f"HS9品名 {flow} {edition}: {len(out)} 件")


def main(argv=None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        country()
        y = dt.date.today().year
        if not (OUT / f"gaikyo_exp_{y}.csv").exists():
            gaikyo(y)
        ed = f"{y}_01_01"
        for flow in ("exp", "imp"):
            if not (OUT / f"hs9_{flow}_{ed}.csv").exists():
                hs9(flow, ed)
    except Blocked as e:
        log("trade", f"拒否されたため停止: {e}")
    except Exception as e:  # noqa: BLE001
        log("trade", f"コード表の取得失敗: {e}")


if __name__ == "__main__":
    main()
