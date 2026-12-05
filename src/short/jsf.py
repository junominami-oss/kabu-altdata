"""日本証券金融「貸借取引情報」(www.taisyaku.jp)の日次データを取得する。逆日歩(品貸料)・申込制限・貸借残高。

規約(docs/data-catalog.md に原文): 自動取得の禁止は無い(robots.txt は 404)。ただし「私的利用の範囲を超えて利用
できず、権利者の許可なく複製・送信等で第三者の利用に供することを禁じる」。このリポジトリは公開なので、
**取得した表そのものは git に入れない**(data/short/jsf/ は git 管理外)。集計結果だけを reports/ に書く。

取り方: 銘柄検索(/app/stock/search)に申込日(mkYmd)だけを指定して POST し、同じセッションで /app/stock/csv を
GET すると、その申込日の全銘柄(約4,700行)の CSV が返る。1営業日あたり 2〜3 リクエスト。
遡れるのは 2023-04-03 申込分から(それより前は 0件)。

  python3 -m src.short.jsf --backfill          # 2023-04-03〜前営業日の未取得日を全部(約900日・約1時間)
  python3 -m src.short.jsf                     # 毎日の実行: 直近5営業日を取り直し + 当日の一覧4本を保存
  python3 -m src.short.jsf --build             # data/short/jsf/jsf_daily.parquet を作り直すだけ

保存: data/short/jsf/daily/YYYYMMDD.csv.gz(UTF-8 に直した検索結果 CSV)、
      data/short/jsf/current/<取得日>_{meigara,zandaka,shina,seigenichiran}.csv.gz(当日の一覧。貸借値段・品貸日数・備考つき)、
      data/short/jsf/status.csv(取得ログ)、data/short/jsf/jsf_daily.parquet。
403 / 429 / CSV でない応答が出たらその場で止める(再試行しない)。Cookie はサイトが発行するセッションだけ。個人情報は送らない。
"""
from __future__ import annotations
import argparse, csv, gzip, io, json, re, sys, time, datetime as dt
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "short" / "jsf"
BASE = "https://www.taisyaku.jp"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
FIRST = dt.date(2023, 4, 3)
HEAD = "銘柄コード"


def trading_days():
    cal = json.loads((ROOT / "data" / "jquants" / "calendar.json").read_text())
    return sorted(dt.date.fromisoformat(r["Date"]) for r in cal if str(r["HolDiv"]) in ("1", "2"))


class Site:
    def __init__(self, interval=1.5):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.interval = interval
        self.last = 0.0
        self.tok = None
        OUT.mkdir(parents=True, exist_ok=True)

    def _req(self, method, url, what, **kw):
        w = self.interval - (time.time() - self.last)
        if w > 0:
            time.sleep(w)
        t0 = time.time()
        r = self.s.request(method, url, timeout=60, **kw)
        self.last = time.time()
        with open(OUT / "status.csv", "a") as f:
            f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S},{what},{r.status_code},{len(r.content)},{time.time()-t0:.1f}\n")
        if r.status_code in (403, 429) or r.status_code >= 500:
            raise SystemExit(f"停止: {what} HTTP {r.status_code}(再試行しない)")
        if b"captcha" in r.content[:20000].lower():
            raise SystemExit(f"停止: {what} CAPTCHA らしき応答")
        return r

    def token(self):
        r = self._req("GET", BASE + "/app/stock", "form")
        m = re.search(r'csrf_test_name" value="(\w+)', r.text)
        if not m:
            raise SystemExit("停止: 検索フォームの形が変わった")
        self.tok = m.group(1)

    def day(self, d: dt.date):
        """申込日 d の全銘柄 CSV(UTF-8 文字列)。0件なら ''。"""
        if self.tok is None:
            self.token()
        data = {"csrf_test_name": self.tok, "mgrCd[]": "", "mgrMei": "", "mkYmd": f"{d:%Y / %m / %d}",
                "submit": "検索する", "favorites": ""}
        r = self._req("POST", BASE + "/app/stock/search", f"search {d}", data=data, headers={"Referer": BASE + "/app/stock"})
        m = re.search(r"検索結果&nbsp;([\d,]+)件", r.text)
        if not m:
            raise SystemExit(f"停止: {d} 検索結果の形が違う(HTTP {r.status_code})")
        n = int(m.group(1).replace(",", ""))
        m2 = re.search(r'csrf_test_name" value="(\w+)', r.text)
        if m2:
            self.tok = m2.group(1)
        if n == 0:
            return ""
        c = self._req("GET", BASE + "/app/stock/csv", f"csv {d}", headers={"Referer": BASE + "/app/stock/search"})
        txt = c.content.decode("cp932", errors="replace")
        if not txt.lstrip('"').startswith(HEAD) or txt.count("\n") < n:
            raise SystemExit(f"停止: {d} CSV でない/行数不足(検索 {n}件、{txt.count(chr(10))}行)")
        return txt

    def current(self):
        today = dt.date.today()
        (OUT / "current").mkdir(exist_ok=True)
        for name in ("meigara", "zandaka", "shina", "seigenichiran"):
            p = OUT / "current" / f"{today:%Y%m%d}_{name}.csv.gz"
            if p.exists():
                continue
            r = self._req("GET", f"{BASE}/data/{name}.csv", f"data {name}")
            if r.status_code != 200:
                print(f"  {name}: HTTP {r.status_code}"); continue
            with gzip.open(p, "wt", encoding="utf-8") as f:
                f.write(r.content.decode("cp932", errors="replace"))


def fetch(days, refresh=False, interval=1.5):
    site = Site(interval)
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    n = 0
    for d in days:
        p = OUT / "daily" / f"{d:%Y%m%d}.csv.gz"
        if p.exists() and not refresh:
            continue
        txt = site.day(d)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(txt)
        n += 1
        if n % 50 == 0:
            print(f"  {d} まで {n}日", flush=True)
    return site, n


def _num(s):
    return pd.to_numeric(s.replace({"*****": None, "-": None, "": None}).str.replace(",", ""), errors="coerce")


def build():
    """jsf_daily.parquet: 1行 = 申込日×銘柄×市場。
    fee = 品貸料率(品貸日数分・1株あたり円。満額 '*****'・入札なし '-' は 0、未発表 '' は欠損)。
    stop_sell = 制限措置等に「申込停止」「申込制限」かつ「新規売り」を含む。caution = 注意喚起。"""
    fr = []
    for p in sorted((OUT / "daily").glob("*.csv.gz")):
        txt = gzip.open(p, "rt", encoding="utf-8").read()
        if not txt.strip():
            continue
        df = pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)
        df["date"] = pd.Timestamp(p.name[:8])
        fr.append(df)
    a = pd.concat(fr, ignore_index=True)
    o = pd.DataFrame({
        "date": a["date"], "code": a["銘柄コード"], "market": a["市場区分"], "kubun": a["貸借区分"],
        "record_date": a["基準日"], "restr": a["制限措置等"],
        "loan_bal": _num(a["融資残高（株）"]), "lend_bal": _num(a["貸株残高（株）"]), "net_bal": _num(a["差引残高（株）"]),
        "max_fee": _num(a["最高料率（円）"]), "min_fee": _num(a["最低料率（円）"]),
        "fee_raw": a["品貸料率（円）"], "fee_ann_pct": _num(a["品貸料率（年率換算/％）"]), "rank": a["応札ランク"],
    })
    fee = _num(a["品貸料率（円）"])
    o["fee"] = fee.where(a["品貸料率（円）"] != "", other=float("nan")).fillna(0.0).where(a["品貸料率（円）"] != "")
    o["stop_sell"] = a["制限措置等"].str.contains("申込停止|申込制限") & a["制限措置等"].str.contains("新規売り")
    o["caution"] = a["制限措置等"].str.contains("注意喚起")
    o.to_parquet(OUT / "jsf_daily.parquet", index=False)
    print(f"jsf_daily.parquet: {len(o):,}行、{o.date.min():%Y-%m-%d}〜{o.date.max():%Y-%m-%d}、{o.date.nunique()}日、"
          f"逆日歩>0 {int((o.fee > 0).sum()):,}行、新規売り停止 {int(o.stop_sell.sum()):,}行")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--interval", type=float, default=1.5)
    a = ap.parse_args()
    if a.build:
        build(); return
    today = dt.date.today()
    days = [d for d in trading_days() if FIRST <= d <= today]
    if a.backfill:
        _, n = fetch([d for d in days if d < today], interval=a.interval)
        print(f"backfill: {n}日取得")
    else:
        # 直近の申込日は品貸料率が翌営業日午前に決まり、残高も速報→確報に替わるので取り直す
        _, n0 = fetch(days[:-5], interval=a.interval)
        site, n = fetch(days[-5:], refresh=True, interval=a.interval)
        site.current()
        print(f"daily: 取り直し {n}日、未取得の穴埋め {n0}日、当日の一覧を保存")
    build()


if __name__ == "__main__":
    main()
