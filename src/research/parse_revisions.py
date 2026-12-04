"""業績予想修正の「前回予想(A)→今回予想(B)」を抽出して data/revisions.parquet を作る。

情報源(優先順):
  1. 修正開示の XBRL (tse-rvfc-*-ixbrl.htm)。前回/今回の予想値がタグ付けされているので正確。
  2. 修正開示の PDF 本文(pdfplumber のテキスト)。「前回発表予想」「今回修正予想」行の数値を拾う簡易パーサ。
     表の列構成は会社ごとに違うので、列=売上高, 営業利益, 経常利益, 純利益, (EPS) の標準形だけを対象にする。
  3. タイトルの「上方修正」「下方修正」(events.parquet の title_dir)。大きさは分からない。

出力(1開示1行):
  id, source('xbrl'/'pdf'), period('FY'/'Q2'/...), consolidated(bool),
  sales_prev, sales_cur, op_prev, op_cur, ord_prev, ord_cur, ni_prev, ni_cur (百万円),
  key_item, key_prev, key_cur, rev_pct(=(B-A)/|A|), direction('up'/'down'/'flat'), dir_any
key_item は 営業利益→経常利益→純利益→売上高 の順で、前回・今回の両方がある最初の項目。
通期(FY)を優先し、無ければ他の期間。連結を優先。
"""
from __future__ import annotations

import io
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "tdnet" / "docs"
OUT = ROOT / "data" / "revisions.parquet"

ITEM_MAP = {
    "NetSales": "sales", "Revenue": "sales", "RevenueIFRS": "sales", "NetSalesIFRS": "sales",
    "OperatingRevenues": "sales", "OperatingRevenuesIFRS": "sales", "OrdinaryRevenuesBK": "sales",
    "OperatingRevenuesSE": "sales", "OrdinaryRevenuesIN": "sales", "NetSalesUS": "sales",
    "TotalRevenuesUS": "sales", "RevenuesUS": "sales",
    "OperatingIncome": "op", "OperatingIncomeIFRS": "op", "OperatingProfitIFRS": "op", "OperatingIncomeUS": "op",
    "BusinessProfitIFRS": "op",
    "OrdinaryIncome": "ord", "ProfitBeforeTaxIFRS": "ord", "ProfitBeforeIncomeTaxIFRS": "ord",
    "IncomeBeforeIncomeTaxesUS": "ord",
    "NetIncome": "ni", "ProfitAttributableToOwnersOfParent": "ni", "ProfitAttributableToOwnersOfParentIFRS": "ni",
    "NetIncomeAttributableToOwnersOfParentUS": "ni", "NetIncomeUS": "ni", "ProfitIFRS": "ni",
}
RE_FACT = re.compile(r"<ix:nonFraction\b([^>]*?)(/>|>(.*?)</ix:nonFraction>)", re.S)
RE_ATTR = re.compile(r'([\w:]+)="([^"]*)"')
KEY_ORDER = ["op", "ord", "ni", "sales"]


def parse_ixbrl(html: str) -> list[dict]:
    """ixbrl から (period, consolidated, version(prev/cur), kind(forecast/lower/upper), item, value百万円) を返す"""
    out = []
    for m in RE_FACT.finditer(html):
        at = dict(RE_ATTR.findall(m.group(1)))
        if at.get("xsi:nil") == "true" or m.group(3) is None:
            continue
        name = at.get("name", "").split(":")[-1]
        item = ITEM_MAP.get(name)
        if item is None:
            continue
        cx = at.get("contextRef", "").split("_")
        if len(cx) < 4 or not cx[0].startswith("Current"):
            continue
        ver = "prev" if "PreviousMember" in cx else "cur" if "CurrentMember" in cx else None
        kind = ("forecast" if "ForecastMember" in cx else "lower" if "LowerMember" in cx
                else "upper" if "UpperMember" in cx else None)
        if ver is None or kind is None:
            continue
        txt = re.sub(r"<[^>]+>", "", m.group(3)).replace(",", "").strip()
        try:
            v = float(txt)
        except ValueError:
            continue
        v *= 10 ** int(at.get("scale", "0") or 0)
        if at.get("sign") == "-":
            v = -v
        period = cx[0].replace("Current", "").replace("Duration", "")
        period = {"Year": "FY", "AccumulatedQ2": "Q2", "AccumulatedQ1": "Q1", "AccumulatedQ3": "Q3"}.get(period, period)
        out.append(dict(period=period, consolidated="ConsolidatedMember" in cx, ver=ver, kind=kind,
                        item=item, value=v / 1e6))
    return out


def summarize(facts: list[dict]) -> dict | None:
    if not facts:
        return None
    f = pd.DataFrame(facts)
    # レンジ予想は上限・下限の中点
    piv = f.pivot_table(index=["period", "consolidated", "item", "ver"], columns="kind", values="value", aggfunc="first")
    for c in ("forecast", "lower", "upper"):
        if c not in piv:
            piv[c] = float("nan")
    piv["v"] = piv["forecast"].fillna((piv["lower"] + piv["upper"]) / 2)
    v = piv["v"].dropna().unstack("ver")
    if v.empty or "prev" not in v or "cur" not in v:
        return None
    v = v.dropna(subset=["prev", "cur"]).reset_index()
    if v.empty:
        return None
    v["p_rank"] = v["period"].map(lambda p: 0 if p == "FY" else 1)
    v["c_rank"] = (~v["consolidated"]).astype(int)
    best = v.sort_values(["p_rank", "c_rank"]).iloc[0]
    g = v[(v["period"] == best["period"]) & (v["consolidated"] == best["consolidated"])].set_index("item")
    row = dict(period=best["period"], consolidated=bool(best["consolidated"]))
    for it in ("sales", "op", "ord", "ni"):
        row[f"{it}_prev"] = float(g.loc[it, "prev"]) if it in g.index else float("nan")
        row[f"{it}_cur"] = float(g.loc[it, "cur"]) if it in g.index else float("nan")
    return finish(row)


def finish(row: dict) -> dict | None:
    # dir_any: 営業利益→経常利益→純利益 の順で、最初に前回と今回が違う項目の向き(営業利益据え置きで純利益だけ変わる修正を拾う)
    row["dir_any"] = "flat"
    for it in ("op", "ord", "ni"):
        a, b = row.get(f"{it}_prev"), row.get(f"{it}_cur")
        if a is not None and b is not None and a == a and b == b and a != b:
            row["dir_any"] = "up" if b > a else "down"
            break
    for it in KEY_ORDER:
        a, b = row.get(f"{it}_prev"), row.get(f"{it}_cur")
        if a is not None and b is not None and a == a and b == b:
            row.update(key_item=it, key_prev=a, key_cur=b,
                       rev_pct=(b - a) / abs(a) if a != 0 else float("nan"),
                       direction="up" if b > a else "down" if b < a else "flat")
            return row
    return None


def parse_xbrl_zip(path: Path) -> dict | None:
    try:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("ixbrl.htm") and "rvfc" in n]
            if not names:
                return None
            return summarize(parse_ixbrl(z.read(names[0]).decode("utf-8", "replace")))
    except zipfile.BadZipFile:
        return None


# ---------- PDF ----------
RE_NUM = re.compile(r"[△▲\-−–]?\s?\d[\d,]*(?:\.\d+)?")
RE_RANGE = re.compile(r"(\d)\s*[~〜～]\s*([△▲\-−–]?\s?\d)")


def _nums(s: str) -> list[float]:
    s = re.sub(r"[(（][^)）]*(年|月|日|公表|発表)[^)）]*[)）]", " ", s)        # (2026年5月13日公表) 等
    s = re.sub(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日(公表|発表)?", " ", s)
    s = re.sub(r"\([A-ZＡ-Ｚa-z]\)|[(（][^)）]{0,6}[)）]", " ", s)              # (A) (B) や短い注記
    s = re.sub(r"(\d)\s*円\s*(\d{1,2})\s*銭", r"\1.\2", s)                  # 82円85銭 → 82.85
    vals = []
    for m in RE_NUM.finditer(s):
        t = m.group(0).replace(",", "").replace(" ", "")
        neg = t[0] in "△▲-−–"
        t = t.lstrip("△▲-−–")
        try:
            v = float(t)
        except ValueError:
            continue
        vals.append(-v if neg else v)
    return vals


RE_PREV = re.compile(r"^前回(発表|公表)?(の)?(業績)?予想")
RE_CUR = re.compile(r"^今回(修正|発表|公表)?(の)?(業績)?予想")
RE_DIFF = re.compile(r"^増減額")


def parse_pdf(path: Path) -> dict | None:
    """標準形(売上高, 営業利益, 経常利益, 純利益, EPS の5列、または営業利益なしの4列)だけを対象にした簡易抽出。
    「前回…予想」行〜「今回…予想」行の手前までを前回値、「今回…予想」行〜「増減額」行の手前までを今回値として
    数字を拾う(数値がラベルの次の行に来るレイアウトに対応)。通期ブロックを優先。単位は百万円/千円/億円を判定。
    レンジ予想・画像PDF・列構成が標準と違う表は対象外(None)。"""
    import pdfplumber
    try:
        with pdfplumber.open(path) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages[:3])
    except Exception:
        return None
    text = unicodedata.normalize("NFKC", text)
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    comp = [l.replace(" ", "") for l in lines]
    cand = []
    for i, l in enumerate(comp):
        if not RE_PREV.match(l):
            continue
        j = next((x for x in range(i + 1, min(i + 5, len(comp))) if RE_CUR.match(comp[x])), None)
        if j is None:
            continue
        k = next((x for x in range(j + 1, min(j + 5, len(comp))) if RE_DIFF.match(comp[x])), None)
        if k is None:
            continue
        pl, cl = " ".join(lines[i:j]), " ".join(lines[j:k])
        if "~" in pl or "~" in cl or "〜" in pl or "〜" in cl:
            continue  # レンジ予想は対象外
        c = "".join(comp[max(0, i - 10):i])
        pl = re.sub(r"百万円|千円|億円|円銭|円", " ", pl) if not re.search(r"\d\s*円\s*\d+\s*銭", pl) else re.sub(r"百万円|千円|億円", " ", pl)
        cl = re.sub(r"百万円|千円|億円|円銭|円", " ", cl) if not re.search(r"\d\s*円\s*\d+\s*銭", cl) else re.sub(r"百万円|千円|億円", " ", cl)
        a, b = _nums(pl), _nums(cl)
        if len(a) != len(b) or len(a) < 3:
            continue
        has_op = bool(re.search(r"営業(利益|損失|損益)|事業利益", c))
        cols = ["sales", "op", "ord", "ni"] if has_op else ["sales", "ord", "ni"]
        if len(a) not in (len(cols), len(cols) + 1):  # EPS列あり/なし
            continue
        unit = 1.0
        mu = re.findall(r"(百万円|千円|億円)", c + comp[i])
        if mu:
            unit = {"百万円": 1.0, "千円": 1e-3, "億円": 100.0}[mu[-1]]
        # 直近の見出しで判定: 「通期」と「第2四半期/中間」のうち後に出た方
        c2 = "".join(comp[max(0, i - 14):i])
        pos_fy = max(c2.rfind("通期"), c2.rfind("年間"))
        pos_h = max(c2.rfind("第2四半期"), c2.rfind("中間期"), c2.rfind("第3四半期"), c2.rfind("第1四半期"))
        is_fy = pos_fy >= pos_h
        cons = not (c2.rfind("個別") > c2.rfind("連結"))
        row = dict(period="FY" if is_fy else "Q2", consolidated=cons)
        for kk, col in enumerate(cols):
            row[f"{col}_prev"], row[f"{col}_cur"] = a[kk] * unit, b[kk] * unit
        for col in ("sales", "op", "ord", "ni"):
            row.setdefault(f"{col}_prev", float("nan"))
            row.setdefault(f"{col}_cur", float("nan"))
        cand.append((0 if is_fy else 1, 0 if cons else 1, i, row))
    if not cand:
        return None
    cand.sort(key=lambda x: x[:3])
    return finish(cand[0][3])


def _job(args):
    rid, kind, path = args
    try:
        r = parse_xbrl_zip(Path(path)) if kind == "xbrl" else parse_pdf(Path(path))
    except Exception:
        r = None
    return rid, kind, r


def main() -> int:
    import logging
    from concurrent.futures import ProcessPoolExecutor
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    ev = ev[ev["is_revision"] & ~ev["is_fund"]]
    jobs = []
    for r in ev.itertuples():
        d = DOCS / f"{r.date:%Y%m%d}"
        if not d.exists():
            continue
        if isinstance(r.xbrl_url, str):
            p = d / r.xbrl_url.rsplit("/", 1)[-1]
            if p.exists():
                jobs.append((r.id, "xbrl", str(p)))
        if isinstance(r.pdf_url, str):
            p = d / r.pdf_url.rsplit("/", 1)[-1]
            if p.exists():
                jobs.append((r.id, "pdf", str(p)))
    rows = []
    with ProcessPoolExecutor(3) as ex:
        for rid, kind, res in ex.map(_job, jobs, chunksize=8):
            if res:
                rows.append(dict(id=rid, source=kind, **res))
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "data" / "revisions_raw.parquet", index=False)
    # 1開示1行: XBRL優先
    df["rank"] = (df["source"] != "xbrl").astype(int)
    best = df.sort_values(["id", "rank"]).drop_duplicates("id").drop(columns="rank")
    best.to_parquet(OUT, index=False)
    nj = pd.Series([j[1] for j in jobs]).value_counts()
    nr = df["source"].value_counts()
    print(f"ファイル: XBRL {nj.get('xbrl', 0)} / PDF {nj.get('pdf', 0)} → 抽出成功: XBRL {nr.get('xbrl', 0)} / PDF {nr.get('pdf', 0)} → {len(best)} 開示")
    return 0


if __name__ == "__main__":
    sys.exit(main())
