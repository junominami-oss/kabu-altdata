"""業績予想修正の「前回予想(A)→今回予想(B)」を抽出して data/revisions.parquet を作る。

情報源(優先順):
  1. 修正開示の XBRL (tse-rvfc-*-ixbrl.htm)。前回/今回の予想値がタグ付けされているので正確。
  2. 修正開示の PDF 本文(pdfplumber のテキスト)。「前回発表予想」「今回修正予想」行の数値を拾う簡易パーサ。
     表の列構成は会社ごとに違うので、列=売上高, 営業利益, 経常利益, 純利益, (EPS) の標準形だけを対象にする。
  3. タイトルの「上方修正」「下方修正」(events.parquet の title_dir)。大きさは分からない。

出力(1開示1行):
  id, source('xbrl'/'pdf'), period('FY'/'Q2'/...), consolidated(bool),
  sales_prev, sales_cur, op_prev, op_cur, ord_prev, ord_cur, ni_prev, ni_cur (百万円),
  key_item, key_prev, key_cur, rev_pct(=(B-A)/|A|), direction('up'/'down'/'flat')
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
    s = re.sub(r"\([A-ZＡ-Ｚa-z]\)|[(（][^)）]{0,6}[)）]", " ", s)   # (A) (B) や注記を除去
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


def parse_pdf(path: Path) -> dict | None:
    """標準形(売上高, 営業利益, 経常利益, 純利益, EPS の5列、または営業利益なしの4列)だけを対象にした簡易抽出。
    最初に出てくる「通期」ブロックを優先し、無ければ最初の表。単位は百万円/千円/億円を判定。"""
    import pdfplumber
    try:
        with pdfplumber.open(path) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages[:3])
    except Exception:
        return None
    text = unicodedata.normalize("NFKC", text)
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    blocks = []  # (start_idx, prev_line, cur_line)
    for i, l in enumerate(lines):
        if re.match(r"^前回(発表)?(予想|公表)", l.replace(" ", "")):
            for j in range(i + 1, min(i + 6, len(lines))):
                if re.match(r"^今回(修正|発表)?(予想|実績)?", lines[j].replace(" ", "")):
                    blocks.append((i, l, lines[j]))
                    break
    if not blocks:
        return None

    def ctx(i):  # ブロック直前の見出し(通期か、連結か、単位、列)
        return " ".join(lines[max(0, i - 8):i]).replace(" ", "")

    cand = []
    for i, pl, cl in blocks:
        if "実績" in cl.replace(" ", "")[:8]:
            continue  # 予想と実績の差異の表
        c = ctx(i)
        if RE_RANGE.search(pl) or RE_RANGE.search(cl):
            continue  # レンジ予想は対象外
        a, b = _nums(pl), _nums(cl)
        if len(a) != len(b) or len(a) < 3:
            continue
        has_op = "営業利益" in c or "営業損失" in c or "事業利益" in c
        cols = ["sales", "op", "ord", "ni"] if has_op else ["sales", "ord", "ni"]
        if len(a) not in (len(cols), len(cols) + 1):  # EPS列あり/なし
            continue
        unit = 1.0
        mu = re.findall(r"(百万円|千円|億円)", c)
        if mu:
            unit = {"百万円": 1.0, "千円": 1e-3, "億円": 100.0}[mu[-1]]
        is_fy = bool(re.search(r"通期|年間", c)) and not re.search(r"(第2四半期|中間期?)(連結|個別)?(累計)?(期間)?(業績)?予想(数値)?の修正\(", c[-120:])
        # 直近の見出しで判定: 「通期」と「第2四半期/中間」のうち後に出た方
        pos_fy = max(c.rfind("通期"), c.rfind("年間"))
        pos_h = max(c.rfind("第2四半期"), c.rfind("中間"))
        is_fy = pos_fy > pos_h or (pos_fy == -1 and pos_h == -1)
        cons = not (c.rfind("個別") > c.rfind("連結"))
        row = dict(period="FY" if is_fy else "Q2", consolidated=cons)
        for k, col in enumerate(cols):
            row[f"{col}_prev"], row[f"{col}_cur"] = a[k] * unit, b[k] * unit
        for col in ("sales", "op", "ord", "ni"):
            row.setdefault(f"{col}_prev", float("nan"))
            row.setdefault(f"{col}_cur", float("nan"))
        cand.append((0 if is_fy else 1, 0 if cons else 1, i, row))
    if not cand:
        return None
    cand.sort(key=lambda x: x[:3])
    return finish(cand[0][3])


def main() -> int:
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    ev = ev[ev["is_revision"] & ~ev["is_fund"]]
    rows = []
    n_x = n_p = 0
    for r in ev.itertuples():
        d = DOCS / f"{r.date:%Y%m%d}"
        if not d.exists():
            continue
        xr = pr = None
        if isinstance(r.xbrl_url, str):
            p = d / r.xbrl_url.rsplit("/", 1)[-1]
            if p.exists():
                xr = parse_xbrl_zip(p)
        if isinstance(r.pdf_url, str):
            p = d / r.pdf_url.rsplit("/", 1)[-1]
            if p.exists():
                pr = parse_pdf(p)
        if xr:
            rows.append(dict(id=r.id, source="xbrl", **xr)); n_x += 1
        if pr:
            rows.append(dict(id=r.id, source="pdf", **pr)); n_p += 1
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "data" / "revisions_raw.parquet", index=False)
    # 1開示1行: XBRL優先
    df["rank"] = (df["source"] != "xbrl").astype(int)
    best = df.sort_values(["id", "rank"]).drop_duplicates("id").drop(columns="rank")
    best.to_parquet(OUT, index=False)
    print(f"XBRL {n_x} 件 / PDF {n_p} 件 → {len(best)} 開示")
    return 0


if __name__ == "__main__":
    sys.exit(main())
