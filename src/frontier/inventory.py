"""自前測定 M5: 上場リユース・中古車の自社サイト在庫メーター(掲載台数・在庫点数の表示を毎日読む)。

何の業績を先読みする測定か:
  ネクステージ(3186)の中古車掲載台数(全体、輸入車、ボディタイプ別)。在庫台数は「仕入れ(買取・オークション)の勢い − 販売」。
  四半期末の棚卸資産(商品)の水準と、在庫の積み増し/圧縮の向き(=次の四半期の販売台数・値引き圧力)を、決算の前に測る。
  ボディタイプ構成(軽・SUV・ミニバン)は単価ミックス。
  トレジャー・ファクトリー(3093)の TREFAC FASHION(www.trefac.jp)が自分で公表している日次の「N点入荷しました」「N点値下げしました」。
  入荷点数=買取→出品の勢い(仕入れ)、値下げ点数=在庫の滞留(粗利率)。月次売上概況(単体、毎月10日前後)より先に月の勢いを測る。
  注意: これは衣料・服飾ECの出品点数で、会社全体(総合リユース店舗が主)の一部。
どの会社に効くか: ネクステージ(3186)、トレジャー・ファクトリー(3093)。較正先は四半期決算短信の棚卸資産と、決算説明資料の小売販売台数・在庫台数(月次開示は無い)。
毎日同じ条件か: 同じURL(/stockcar/ 系)の「中古車 掲載台数:N 台」を1日1回。サイト側は「(MM月DD日更新)」と日次更新を表示。
  表示が変わると no_match になる(値は欠測。規則を直したら rule_ver を上げる)。
  トレファクは /newarrival/ の1ページ目(直近5日分)を毎日読み、日別の履歴 trefac_daily.csv に追記する(過去分は ?key=N で遡れる)。
測らないと決めたサイト(mapcamera, komehyo, bookoff, 221616)と理由は docs/frontier.md 1-4。

使い方: python -m src.frontier.inventory   (1日1回。ネクステージ8+トレファク2リクエスト、間隔6秒)
        python -m src.frontier.inventory --backfill-trefac 2 18   (過去分。?key=2〜18 を1ページずつ。初回だけ)
"""
import re
import sys
import time

import pandas as pd
import requests

from .sitecount import ROOT, UA, run, run_site, strip_tags

TF_DAILY = ROOT / "snapshots" / "frontier" / "inventory" / "trefac_daily.csv"
TF_RX = re.compile(r"(20\d\d)\.(\d\d)\.(\d\d)\s*(NEW|SALE)\s*([\d,]+)\s*点(入荷|値下げ)しました")


def trefac_parse(html: str) -> list[tuple[str, float]]:
    """/newarrival/ の一覧から (arrive@YYYY-MM-DD, 点数), (markdown@YYYY-MM-DD, 点数) を返す。"""
    out = {}
    for y, m, d, _, n, kind in TF_RX.findall(strip_tags(html)):
        out[("arrive" if kind == "入荷" else "markdown") + f"@{y}-{m}-{d}"] = float(n.replace(",", ""))
    return list(out.items())


def trefac_merge(pairs, ts: str) -> int:
    """日別履歴 trefac_daily.csv に追記(既にある日の値は上書きしない。値が変わっていたら changed に残す)。"""
    old = pd.read_csv(TF_DAILY, dtype={"date": str}) if TF_DAILY.exists() else pd.DataFrame(
        columns=["date", "arrive", "markdown", "first_seen", "changed"])
    rec = {r["date"]: r for r in old.to_dict("records")}
    n = 0
    for k, v in pairs:
        kind, d = k.split("@")
        r = rec.setdefault(d, {"date": d, "arrive": None, "markdown": None, "first_seen": ts, "changed": ""})
        if pd.isna(r[kind]) or r[kind] is None:
            r[kind] = v
            n += 1
        elif float(r[kind]) != v:
            prev = "" if pd.isna(r.get("changed")) else str(r.get("changed") or "")
            r["changed"] = f"{prev}{kind}:{float(r[kind]):.0f}->{v:.0f}@{ts[:10]};"
    pd.DataFrame(sorted(rec.values(), key=lambda r: r["date"])).to_csv(TF_DAILY, index=False)
    return n


def backfill_trefac(k0: int, k1: int) -> int:
    """過去分の一覧ページ ?key=k0..k1 を1ページずつ(間隔6秒)。200以外・0件で即停止。"""
    ts = time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))
    for k in range(k0, k1 + 1):
        r = requests.get(f"https://www.trefac.jp/newarrival/?key={k}", headers=UA, timeout=60, allow_redirects=False)
        if r.status_code != 200:
            print(f"key={k}: HTTP {r.status_code} で停止", flush=True)
            return 2
        got = trefac_parse(r.text)
        if not got:
            print(f"key={k}: 0件(ここが遡れる限界)で停止", flush=True)
            return 0
        n = trefac_merge(got, ts)
        print(f"key={k}: {min(g[0][-10:] for g in got)}〜{max(g[0][-10:] for g in got)} 新規 {n} 値", flush=True)
        time.sleep(6)
    return 0

NX = r"掲載台数[::]\s*([\d,]+)\s*台"
SITES = [
    {"name": "nextage", "code": "3186", "base": "https://www.nextage.jp", "interval": 6, "rule_ver": 1, "pages": [
        ("stock_total", "/stockcar/", NX),
        ("stock_import", "/stockcar/?mode=2&genre=1", NX),
        ("stock_kei", "/stockcar/bodytype+kei/", NX),
        ("stock_compact", "/stockcar/bodytype+compactcar/", NX),
        ("stock_minivan", "/stockcar/bodytype+minivan/", NX),
        ("stock_suv", "/stockcar/bodytype+suv/", NX),
        ("stock_hybrid", "/stockcar/bodytype+hybrid/", NX),
    ]},
    {"name": "trefac", "code": "3093", "base": "https://www.trefac.jp", "interval": 6, "rule_ver": 1, "pages": [
        ("daily_counts", "/newarrival/", trefac_parse),
    ]},
]

if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--backfill-trefac":
        sys.exit(backfill_trefac(int(sys.argv[2]), int(sys.argv[3])))
    rc = run("inventory", SITES)
    import datetime as dt
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    p = ROOT / "snapshots" / "frontier" / "inventory" / f"{now.strftime('%Y%m%d')}.csv.gz"
    d = pd.read_csv(p)
    d = d[(d.site == "trefac") & (d.status == "ok")]
    if len(d):
        print(f"trefac_daily.csv: 新規 {trefac_merge(list(zip(d.metric, d.value)), d.ts.iloc[0])} 値", flush=True)
    sys.exit(rc)
