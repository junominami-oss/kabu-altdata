"""customs-scan v2: 探索結果から対応表を作る(θ は discover_summary の規則どおり)。目視点検用に名前を付ける。

出力: data/frontier/customs_map_v2.csv(全項目)。使い方: python -m src.frontier.customs_scan_map
"""
from __future__ import annotations

import json

import pandas as pd

from .common import FD, ROOT
from .customs_scan_lib import OUT, universe


def names():
    cc = pd.read_csv(ROOT / "src" / "frontier" / "customs_codes.csv", dtype=str)
    cn = dict(zip(cc.custom3, cc.offices.str.split(" / ").str[0]))
    h = pd.read_csv(ROOT / "data" / "drivers" / "trade" / "codes" / "hs9_exp_2026_01_01.csv", dtype=str)
    h["hs4"] = h.hs6.str[:4]
    h4 = h.groupby("hs4").name_full.first().str.split(" > ").str[0].str[:40]
    h6 = h.groupby("hs6").name_full.first().str.split(" > ").str[:2].str.join(">").str[:60]
    return cn, {**h4.to_dict(), **h6.to_dict()}


def main() -> pd.DataFrame:
    uni = universe().set_index("Code")
    cn, hn = names()
    out = []
    for st, sfx in (("A", ""), ("B", "_B")):
        th = json.load(open(OUT / f"discover_summary{sfx}.json"))["theta"]
        r = pd.read_parquet(OUT / f"pairs_real{sfx}.parquet")
        r = r[r.r_star >= th].copy()
        r.insert(0, "set", st)
        r["theta"] = th
        out.append(r)
    m = pd.concat(out, ignore_index=True)
    m["company"] = m.Code.map(uni.CoName)
    m["s33"] = m.Code.map(uni.S33Nm)
    m["custom"] = m.key.str[:3]
    m["hs"] = m.key.str[4:]
    m["custom_name"] = m.custom.map(cn)
    m["hs_name"] = m.hs.map(hn)
    m = m[["set", "Code", "company", "s33", "custom", "custom_name", "hs", "hs_name", "lag", "r_star", "r_h1", "r_h2", "r_raw", "ratio", "share", "n", "n_pass", "n_cand", "theta"]]
    m = m.sort_values(["set", "r_star"], ascending=[True, False])
    m.to_csv(FD / "customs_map_v2.csv", index=False)
    print(m.groupby("set").agg(series=("Code", "size"), companies=("Code", "nunique")))
    return m


if __name__ == "__main__":
    main()
