"""estat_files で取った Excel を縦持ちにする(解釈できる様式だけ)。

対象: 鉱工業指数(iip_*)と第3次産業活動指数(ita_*)の「月次」ファイル。様式は
  行: 「品目番号 | 品目名称 | ウエイト | 201801 | 201802 | ... | p 202610」 (p は速報)
出力: data/drivers/estat_files/tidy/<set>.parquet
  (set, table, measure, code, name, weight, ym, value, prelim, estat_updated)
商業動態統計(shogyo_ts)は様式が表ごとに違うため未変換(raw のみ)。
"""
from __future__ import annotations

import re

import pandas as pd

from .common import DATA, log

OUT = DATA / "estat_files"


def parse_sheet(d: pd.DataFrame) -> pd.DataFrame | None:
    hdr = None
    for i in range(min(8, len(d))):
        if str(d.iloc[i, 0]).strip() == "品目番号":
            hdr = i
            break
    if hdr is None:
        return None
    cols = {}
    for j in range(3, d.shape[1]):
        s = str(d.iloc[hdr, j]).strip()
        m = re.fullmatch(r"(p|r)?\s*(\d{6})(?:\.0)?", s)
        if m:
            cols[j] = (int(m.group(2)), m.group(1) or "")
    if not cols:
        return None
    body = d.iloc[hdr + 1:]
    body = body[body.iloc[:, 0].notna()]
    parts = []
    for j, (ym, flag) in cols.items():
        v = pd.to_numeric(body.iloc[:, j], errors="coerce")
        p = pd.DataFrame({"code": body.iloc[:, 0].astype(str).str.replace(r"\.0$", "", regex=True).str.strip(),
                          "name": body.iloc[:, 1].astype(str).str.strip(),
                          "weight": pd.to_numeric(body.iloc[:, 2], errors="coerce"), "ym": ym, "value": v, "prelim": flag})
        parts.append(p[v.notna()])
    return pd.concat(parts, ignore_index=True)


def build_all() -> None:
    mp = OUT / "manifest.csv"
    if not mp.exists():
        return
    man = pd.read_csv(mp, dtype=str)
    man = man[man.title.str.contains("月次") & (man.set.str.startswith("iip_") | man.set.str.startswith("ita_"))]
    # 各ファイルの最新版だけ
    man = man.sort_values("estat_updated").groupby("stat_inf_id", as_index=False).tail(1)
    for name, g in man.groupby("set"):
        parts = []
        for _, r in g.iterrows():
            try:
                x = pd.ExcelFile(OUT / r.path)
            except Exception as e:  # noqa: BLE001
                log("estat_files", f"{r.path}: 開けない {e}")
                continue
            for sh in x.sheet_names:
                if "注意" in sh:
                    continue
                d = x.parse(sh, header=None)
                t = parse_sheet(d)
                if t is None or t.empty:
                    continue
                head = str(d.iloc[0, 0])
                t.insert(0, "measure", sh)
                t.insert(0, "table", ("季調済" if "季" in head else "原指数") + ":" + r.title)
                t["estat_updated"] = r.estat_updated
                parts.append(t)
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df.insert(0, "set", name)
            (OUT / "tidy").mkdir(exist_ok=True)
            df.to_parquet(OUT / "tidy" / f"{name}.parquet", index=False)
            log("estat_files", f"tidy {name}: {len(df)} 行, {df.code.nunique()} 品目/業種, {df.ym.min()}〜{df.ym.max()}")


if __name__ == "__main__":
    build_all()
