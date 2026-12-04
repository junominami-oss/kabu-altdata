"""自前測定 M2: 決算短信の定性情報(XBRL zip の Attachment/qualitative.htm)を読んで独自の数値を作る。

何の業績を先読みする測定か:
  決算短信の本文(経営成績の概況・今後の見通し)から、数表に出ない先行情報を数値化する。
  (1) 語調(前向き語−後ろ向き語)とその前四半期からの変化 → 次の四半期の業績修正の向き
  (2) 値上げ・価格転嫁の記載の出現/消滅 → 粗利率の変化
  (3) 受注残高・受注高の金額(本文にしか書かない会社が多い) → 翌期以降の売上
  (4) 原材料高・人件費・人手不足・為替前提の記載 → コスト要因と会社予想の前提の変化
  (5) 「業績予想に変更はありません」の有無、見通しの文の長さの変化 → 修正の前触れ
どの会社に効くか: 決算短信を出す全社。特にアナリストがいない小型株(本文を読む人が少ない)。
毎日同じ条件か: TDnet の XBRL zip(約40日で消える)を別担当の src/collect/tdnet_docs.py が毎日保存している。
  それを同じ辞書・同じ抽出規則で測る。辞書の版を features に `dict_ver` として残し、変えたら全文から再計算する
  (本文テキストも一緒に保存するので、後から言語モデルで読み直して別の数値を作れる)。
出力(取り直せないので snapshots/ に置いて commit):
  snapshots/frontier/textmeter/text/<開示日>.jsonl.gz   {doc, code, text}(タグ除去後の本文)
  snapshots/frontier/textmeter/features.csv.gz          1文書1行の測定値
使い方: python -m src.frontier.textmeter      (済みの文書は飛ばす)
"""
from __future__ import annotations

import gzip
import html
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "tdnet" / "docs"
OUT = ROOT / "snapshots" / "frontier" / "textmeter"
DICT_VER = "v0-20261204"
POS = ["増加", "増収", "増益", "好調", "堅調", "順調", "伸長", "拡大", "回復", "改善", "過去最高", "上回", "寄与", "底堅"]
NEG = ["減少", "減収", "減益", "低迷", "低調", "悪化", "厳しい", "下回", "損失", "遅延", "遅れ", "不振", "苦戦", "落ち込", "鈍化", "弱含"]
PATS = {
    "price_up": r"値上げ|価格改定|価格転嫁|販売価格の(?:上昇|引き上げ|引上げ|見直し|是正|適正化)|単価の?上昇|料金改定",
    "price_down": r"値下げ|販売価格の(?:下落|低下)|単価の?(?:下落|低下)|価格競争",
    "cost_up": r"(?:原材料|資材|原燃料|エネルギー|仕入|物流|輸送|人件|労務|電力)[^。]{0,12}(?:高騰|上昇|高止まり|増加)",
    "labor_short": r"人手不足|人材不足|人員不足|採用難|採用環境",
    "uncertain": r"不透明|不確実|懸念|先行き",
    "backlog": r"受注残",
    "orders": r"受注高|受注額|受注は|受注が",
    "inventory": r"在庫調整|在庫の(?:増加|積み上がり|適正化)|流通在庫",
    "fx_assump": r"想定(?:為替)?レート|為替(?:前提|レートの前提)|1\s*(?:米)?ドル\s*[=＝]?\s*\d{2,3}\s*円",
    "no_change": r"(?:業績予想|通期の?連結業績予想|通期業績予想)[^。]{0,60}(?:変更(?:は|して)?(?:ありません|おりません|いません|ございません)|据え置)",
    "revised": r"(?:業績予想|通期の?連結業績予想|通期業績予想)[^。]{0,40}修正(?:して|いたし|しました|を行)",
    "record": r"過去最高",
    "impair": r"減損|特別損失|事業撤退|構造改革",
    "tariff": r"関税",
    "ai_dc": r"生成AI|データセンター",
}
BACKLOG_NUM = re.compile(r"受注残高?[^。]{0,25}?([0-9,]+(?:\.[0-9]+)?)\s*(百万円|億円|千円)")


def clean(b: bytes) -> str:
    t = b.decode("utf-8", "replace")
    t = re.sub(r"(?is)<(style|script|head)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = html.unescape(t).replace("﻿", "")
    t = re.sub(r"[ \t　\xa0]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def measure(text: str) -> dict:
    f = {"n_chars": len(text)}
    f["pos"] = sum(text.count(w) for w in POS)
    f["neg"] = sum(text.count(w) for w in NEG)
    f["tone"] = round((f["pos"] - f["neg"]) / (f["pos"] + f["neg"]), 4) if f["pos"] + f["neg"] else None
    for k, p in PATS.items():
        f[k] = len(re.findall(p, text))
    m = BACKLOG_NUM.search(text.replace("\n", ""))
    f["backlog_value"], f["backlog_unit"] = (m.group(1).replace(",", ""), m.group(2)) if m else (None, None)
    i = text.find("見通し")
    j = max(text.find("業績予想などの将来予測情報"), text.find("今後の見通し"))
    f["outlook_chars"] = len(text[j:].split("\n(")[0]) if j >= 0 else None
    return f


def main() -> int:
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    fp = OUT / "features.csv.gz"
    old = pd.read_csv(fp, dtype={"doc": str, "code": str}) if fp.exists() else pd.DataFrame()
    if len(old) and (old["dict_ver"] != DICT_VER).any():
        old = old.iloc[0:0]  # 辞書が変わったら全件測り直す(下で text から)
    done = set(old["doc"]) if len(old) else set()
    rows = []
    for day in sorted(p for p in SRC.iterdir() if p.is_dir()):
        tp = OUT / "text" / f"{day.name}.jsonl.gz"
        texts = {}
        if tp.exists():
            with gzip.open(tp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    o = json.loads(line)
                    texts[o["doc"]] = o
        n0 = len(texts)
        for z in sorted(day.glob("0812*.zip")):
            doc = z.stem
            if doc in texts:
                continue
            try:
                zf = zipfile.ZipFile(z)
                names = zf.namelist()
                q = [n for n in names if n.endswith("qualitative.htm")]
                s = [n for n in names if "/Summary/" in n and n.endswith("ixbrl.htm")]
                m = re.search(r"tse-[a-z0-9]+-(\w{4})0-", s[0] if s else (names[0] if names else ""))
                if not q:
                    continue
                texts[doc] = {"doc": doc, "code": m.group(1) if m else "", "fetched_dir": day.name, "text": clean(zf.read(q[0]))}
            except (zipfile.BadZipFile, OSError) as e:
                print(f"{z.name}: {e}", flush=True)
        if len(texts) != n0:
            with gzip.open(tp, "wt", encoding="utf-8") as fh:
                for o in texts.values():
                    fh.write(json.dumps(o, ensure_ascii=False) + "\n")
        for doc, o in texts.items():
            if doc not in done:
                rows.append({"doc": doc, "code": o["code"], "fetched_dir": o["fetched_dir"], "dict_ver": DICT_VER, **measure(o["text"])})
    if rows:
        out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        out.to_csv(fp, index=False)
        print(f"textmeter: 新規 {len(rows)} 文書、累計 {len(out)}", flush=True)
    else:
        print("textmeter: 新規なし", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
