"""TDnet開示一覧 (data/tdnet/daily) をタイトルから分類して data/events.parquet を作る。

分類はタイトルの文字列だけで行う(本文は見ない)。1つの開示が複数に該当し得るのでフラグ列を持ち、
event_type は優先順位で1つ決める。

列:
  id, pubdate(JST), date, time_hm, code(証券コード4桁), company_code(5桁), name, title, markets,
  session: 'pre'(9:00前) / 'intraday'(9:00〜大引け) / 'after'(大引け以降)
           大引けは 2024-11-05 以降 15:30、それ以前は 15:00。
  is_tanshin, tanshin_kind('fy'/'q1'/'q2'/'q3'/'q?'), is_revision(業績予想の修正), is_actual_diff(予想と実績の差異),
  is_div_revision, is_monthly, is_buyback_decision, is_buyback_status, is_correction(訂正), is_fund(ETF/REIT等)
  title_dir: 'up'/'down'/'mixed'/None (タイトルに「上方修正」「下方修正」等がある場合のみ)
  div_dir:   'up'/'down'/None (増配・復配 / 減配・無配)
  event_type, has_xbrl, pdf_url, xbrl_url
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "tdnet" / "daily"
OUT = ROOT / "data" / "events.parquet"

RE_Q = re.compile(r"第\s*([1-3１-３一二三])\s*四半期")
RE_REV_SUBJ = re.compile(r"業績予想|業績見通し|業績の予想|利益予想|損益予想|通期予想|連結予想|個別予想|業績予測|収益予想")
RE_REV_VERB = re.compile(r"修正|上方|下方|増額|減額|変更")
RE_UP = re.compile(r"上方修正|上方|増額修正|増額")
RE_DOWN = re.compile(r"下方修正|下方|減額修正|減額")
RE_FUND = re.compile(r"ETF|ETN|投資法人|インフラファンド|上場投信|REIT|リート")


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").replace("&amp;", "&").strip()


def strip_url(u):
    if not u:
        return None
    return u.split("rd.php?", 1)[1] if "rd.php?" in u else u


def classify(title: str, name: str) -> dict:
    t = norm(title)
    r = dict(is_tanshin=False, tanshin_kind=None, is_revision=False, is_actual_diff=False,
             is_div_revision=False, is_monthly=False, is_buyback_decision=False, is_buyback_status=False,
             is_correction=False, is_fund=False, title_dir=None, div_dir=None)
    r["is_correction"] = bool(re.search(r"訂正", t))
    r["is_fund"] = bool(RE_FUND.search(t) or RE_FUND.search(norm(name)))

    # 決算短信(説明資料・補足・訂正・英訳・要約は除く)
    if "決算短信" in t and not r["is_correction"] and not re.search(
            r"説明|補足|参考|英文|英訳|Summary|サマリー|要約|の公表|開示時期|延期|予定|遅延|一部(修正|変更)|追加|レビュー|監査", t):
        r["is_tanshin"] = True
        m = RE_Q.search(t)
        if m:
            q = m.group(1).translate(str.maketrans("一二三", "123"))
            r["tanshin_kind"] = f"q{q}"
        elif "中間" in t:
            r["tanshin_kind"] = "q2"
        elif "四半期" in t:
            r["tanshin_kind"] = "q?"
        else:
            r["tanshin_kind"] = "fy"

    # 配当予想の修正
    if re.search(r"配当予想|配当の予想|配当金予想", t) and re.search(r"修正|増配|減配|復配|無配|変更", t):
        r["is_div_revision"] = True
    if re.search(r"増配|復配", t):
        r["div_dir"] = "up"
    if re.search(r"減配|無配", t):
        r["div_dir"] = "down" if r["div_dir"] is None else "mixed"

    # 業績予想の修正: 「配当予想」部分を取り除いたうえで判定
    t2 = re.sub(r"(期末|中間|年間)?配当(金)?(の)?予想", "", t)
    if RE_REV_SUBJ.search(t2) and RE_REV_VERB.search(t2) and not r["is_correction"] and not r["is_tanshin"]:
        r["is_revision"] = True
    if re.search(r"差異", t) and re.search(r"予想|実績|決算値|前期", t) and not r["is_correction"]:
        r["is_actual_diff"] = True
    if r["is_revision"] or r["is_actual_diff"]:
        up, dn = bool(RE_UP.search(t)), bool(RE_DOWN.search(t))
        r["title_dir"] = "mixed" if (up and dn) else "up" if up else "down" if dn else None

    r["is_monthly"] = "月次" in t
    if "自己株式" in t or "自社株" in t:
        if "取得状況" in t or "取得結果" in t or "取得終了" in t or "買付結果" in t:
            r["is_buyback_status"] = True
        elif re.search(r"取得に係る事項|取得枠|取得(及び|および|並びに)|の取得(に関する|について)|買付け?(に関する|について)|取得の決定|取得決定", t) \
                and "処分" not in t:
            r["is_buyback_decision"] = True

    if r["is_fund"]:
        et = "fund"
    elif r["is_tanshin"]:
        et = "tanshin_fy" if r["tanshin_kind"] == "fy" else "tanshin_q"
    elif r["is_revision"]:
        et = "forecast_revision"
    elif r["is_actual_diff"]:
        et = "actual_diff"
    elif r["is_div_revision"]:
        et = "dividend_revision"
    elif r["is_monthly"]:
        et = "monthly"
    elif r["is_buyback_decision"]:
        et = "buyback_decision"
    elif r["is_buyback_status"]:
        et = "buyback_status"
    elif r["is_correction"]:
        et = "correction"
    else:
        et = "other"
    r["event_type"] = et
    return r


def session_of(ts: pd.Timestamp) -> str:
    hm = ts.hour * 60 + ts.minute
    close = 15 * 60 + 30 if ts >= pd.Timestamp("2024-11-05") else 15 * 60
    if hm < 9 * 60:
        return "pre"
    return "intraday" if hm < close else "after"


def main() -> int:
    rows = []
    files = sorted(SRC.glob("*/*.jsonl.gz"))
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                it = json.loads(line)
                ts = pd.Timestamp(it["pubdate"])
                row = dict(id=int(it["id"]), pubdate=ts, date=ts.normalize(), time_hm=f"{ts:%H:%M}",
                           code=it["company_code"][:4], company_code=it["company_code"],
                           name=norm(it["company_name"]), title=norm(it["title"]),
                           markets=it.get("markets_string"), session=session_of(ts),
                           has_xbrl=bool(it.get("url_xbrl")),
                           pdf_url=strip_url(it.get("document_url")), xbrl_url=strip_url(it.get("url_xbrl")))
                row.update(classify(it["title"], it["company_name"]))
                rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values(["pubdate", "id"]).reset_index(drop=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(files)}日分 / {len(df)}件 / {df['date'].min():%Y-%m-%d}〜{df['date'].max():%Y-%m-%d}")
    print(df["event_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
