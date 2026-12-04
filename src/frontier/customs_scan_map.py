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


# 目視点検(確認期間の結果を見る前に付けた。会社コード4桁, 官署名の一部, HS4桁, 確度, 根拠)
KNOW = [
    ("6222", "和歌山", "8447", "高", "和歌山本社工場の横編機。第1弾の既知の対応と同じ"),
    ("6305", "日立", "8704", "高", "常陸那珂臨港工場の鉱山用ダンプ。第1弾の既知の対応と同じ"),
    ("6301", "日立", "8704", "高", "コマツ茨城工場(常陸那珂港)は大型ダンプ・ホイールローダーの輸出拠点"),
    ("7261", "広島", "8703", "高", "本社工場(広島)の完成車。会社が月次の生産・輸出を公表しており混雑"),
    ("5726", "神戸", "8108", "高", "尼崎のスポンジチタン・チタンインゴット。神戸税関の管内"),
    ("5757", "伏木", "7403", "高", "高岡・砺波の黄銅棒メーカー。伏木は高岡の港"),
    ("7702", "広島", "9018", "高", "広島本社の医療機器(輸液・透析)メーカー"),
    ("7259", "名古屋", "8708", "高", "愛知(安城ほか)の変速機。名古屋港からの輸出"),
    ("5304", "神戸", "8545", "中", "尼崎本社の黒鉛電極メーカー(工場は京都・岡山)。神戸港の炭素電極に占める割合は未確認"),
    ("6262", "神戸", "8452", "中", "大阪本社の工業用ミシン。生産は中国が主で国内出荷分のみ"),
    ("4042", "徳山", "2921", "中", "南陽事業所のエチレンアミン。売上に対しては小さい"),
    ("6902", "豊橋", "8703", "中", "田原工場の完成車(トヨタ)の輸出。自社の出荷ではなく主要顧客の生産量"),
    ("7259", "豊橋", "8703", "中", "同上(トヨタの完成車輸出)"),
    ("3116", "豊橋", "8703", "中", "同上(トヨタの完成車輸出)"),
    ("7261", "防府", "8703", "高", "防府工場の完成車。混雑"),
]
VIEWED = {"A": 50, "B": 50, "C": 70, "D": 110}   # 各集合で r* の上位から目で見た本数


def add_confidence(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["confidence"], m["note"] = "未点検", ""
    for st, n in VIEWED.items():
        ix = m.index[m.set == st][:n]
        m.loc[ix, "confidence"] = "低"
        m.loc[ix, "note"] = "目視: その官署・品目とこの会社の工場・製品の結びつきを知らない(同じ景気循環の別会社の出荷とみられるものを含む)"
    km = pd.read_csv(ROOT / "src" / "frontier" / "customs_company_map.csv", dtype=str)
    for r in km.itertuples():
        k = (m.Code.str[:4] == r.code) & (m.custom == r.custom3) & (m.hs.str[:4] == r.hs_prefix[:4])
        m.loc[k, "confidence"] = r.confidence
        m.loc[k, "note"] = "第1弾の対応表と一致: " + r.rationale[:60]
    for code, cn, hs4, cf, why in KNOW:
        k = (m.Code.str[:4] == code) & m.custom_name.fillna("").str.contains(cn) & (m.hs.str[:4] == hs4)
        m.loc[k, "confidence"] = cf
        m.loc[k, "note"] = why
    return m


def main() -> pd.DataFrame:
    uni = universe().set_index("Code")
    cn, hn = names()
    out = []
    for st, sfx in (("A", ""), ("B", "_B"), ("C", "_C"), ("D", "_D")):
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
    m = add_confidence(m)
    m.to_csv(FD / "customs_map_v2.csv", index=False)
    g = m[["set", "Code", "company", "s33", "custom", "custom_name", "hs", "hs_name", "lag", "r_star", "r_raw", "ratio", "share", "confidence", "note"]].copy()
    g["hs_name"] = g.hs_name.fillna("").str.split(">").str[-1].str[:24]
    for c in ("r_star", "r_raw", "ratio", "share"):
        g[c] = g[c].round(3)
    g.to_csv(ROOT / "src" / "frontier" / "customs_map_v2.csv", index=False)
    print(m.groupby(["set", "confidence"]).size().unstack(fill_value=0))
    print(m.groupby("set").agg(series=("Code", "size"), companies=("Code", "nunique")))
    return m


if __name__ == "__main__":
    main()
