"""市況(為替・商品先物・海外の代理指標)の日足を Yahoo chart API(非公式)から取得。

  python -m src.collect.drivers.market_yahoo            # 全銘柄を更新(初回は全期間、以後は直近だけ取り直して追記)
  python -m src.collect.drivers.market_yahoo --only CL=F,JPY=X

出力: data/drivers/market/daily/<SYMBOL>.csv (date,open,high,low,close,adjclose,volume)
      data/drivers/market/symbols_status.csv (取得状況)
注意:
  - 非公式API。1秒1件以下、429/403 で即停止。
  - "=F" は期近つなぎ足で、限月交代の段差がある(水準比較は可、日次リターンは交代日に歪む)。
  - date は取引所現地日付。日本時間で「その日の引けを知り得る時刻」は銘柄ごとに違う(米国物は翌朝)。
    検証では date の翌営業日以降にしか使わないこと。
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import pandas as pd

from .common import DATA, Blocked, fetch, log, now_iso

SRC = "market"
OUT = DATA / "market"

# (symbol, 区分, 説明)
SYMBOLS = [
    # 為替
    ("JPY=X", "fx", "ドル円"), ("EURJPY=X", "fx", "ユーロ円"), ("CNYJPY=X", "fx", "人民元円"),
    ("AUDJPY=X", "fx", "豪ドル円"), ("GBPJPY=X", "fx", "ポンド円"), ("KRWJPY=X", "fx", "ウォン円"),
    ("THBJPY=X", "fx", "バーツ円"), ("EURUSD=X", "fx", "ユーロドル"), ("CNY=X", "fx", "ドル人民元"),
    ("DX-Y.NYB", "fx", "ドル指数"),
    # エネルギー
    ("CL=F", "energy", "WTI原油"), ("BZ=F", "energy", "ブレント原油"), ("NG=F", "energy", "米天然ガス(HH)"),
    ("TTF=F", "energy", "欧州天然ガス(TTF)"), ("HO=F", "energy", "ヒーティングオイル"), ("RB=F", "energy", "ガソリン(RBOB)"),
    ("MTF=F", "energy", "石炭(API2ロッテルダム)"),
    # 金属
    ("HG=F", "metal", "銅"), ("GC=F", "metal", "金"), ("SI=F", "metal", "銀"), ("PL=F", "metal", "プラチナ"),
    ("PA=F", "metal", "パラジウム"), ("ALI=F", "metal", "アルミ"), ("HRC=F", "metal", "米熱延鋼板"),
    ("TIO=F", "metal", "鉄鉱石62%"),
    # 農産物・木材
    ("ZW=F", "agri", "小麦(シカゴ)"), ("KE=F", "agri", "小麦(カンザス)"), ("ZC=F", "agri", "トウモロコシ"),
    ("ZS=F", "agri", "大豆"), ("ZM=F", "agri", "大豆ミール"), ("ZL=F", "agri", "大豆油"), ("ZR=F", "agri", "もみ米"),
    ("ZO=F", "agri", "オーツ"), ("KC=F", "agri", "コーヒー(アラビカ)"), ("SB=F", "agri", "粗糖"), ("CT=F", "agri", "綿花"),
    ("CC=F", "agri", "ココア"), ("OJ=F", "agri", "オレンジ果汁"), ("LE=F", "agri", "生牛"), ("HE=F", "agri", "豚赤身"),
    ("GF=F", "agri", "肥育素牛"), ("DC=F", "agri", "クラスIII牛乳"), ("LBS=F", "agri", "木材(旧限月系列)"),
    ("LBR=F", "agri", "木材(新系列)"),
    # 海運・物流の代理
    ("ZIM", "shipping", "ZIM(コンテナ船)"), ("BDRY", "shipping", "ドライバルク運賃先物ETF"), ("SBLK", "shipping", "Star Bulk(バルカー)"),
    ("GOGL", "shipping", "Golden Ocean(バルカー)"), ("DAC", "shipping", "Danaos(コンテナ船主)"), ("MATX", "shipping", "Matson"),
    ("FRO", "shipping", "Frontline(タンカー)"), ("2603.TW", "shipping", "長栄海運"), ("MAERSK-B.CO", "shipping", "マースク"),
    # 半導体・電子部品の代理
    ("SOXX", "semi", "半導体ETF"), ("SMH", "semi", "半導体ETF"), ("^SOX", "semi", "SOX指数"), ("MU", "semi", "Micron(メモリ)"),
    ("000660.KS", "semi", "SK hynix"), ("005930.KS", "semi", "Samsung電子"), ("TSM", "semi", "TSMC ADR"), ("2330.TW", "semi", "TSMC"),
    ("ASML", "semi", "ASML"), ("AMAT", "semi", "Applied Materials"), ("LRCX", "semi", "Lam Research"), ("KLAC", "semi", "KLA"),
    ("NVDA", "semi", "NVIDIA"), ("WDC", "semi", "Western Digital"), ("STX", "semi", "Seagate"),
    # 資源・素材・機械の代理
    ("COPX", "resource", "銅鉱山ETF"), ("XME", "resource", "金属鉱山ETF"), ("SLX", "resource", "鉄鋼ETF"), ("LIT", "resource", "リチウム・電池ETF"),
    ("URA", "resource", "ウランETF"), ("CCJ", "resource", "Cameco(ウラン)"), ("ALB", "resource", "Albemarle(リチウム)"),
    ("FCX", "resource", "Freeport(銅)"), ("NUE", "resource", "Nucor(電炉)"), ("CAT", "machine", "Caterpillar"), ("DE", "machine", "Deere"),
    ("JETS", "travel", "航空ETF"),
    # 金利・株価指数
    ("^TNX", "macro", "米10年金利"), ("^VIX", "macro", "VIX"), ("^GSPC", "macro", "S&P500"), ("^N225", "macro", "日経平均"),
    ("^KS11", "macro", "KOSPI"), ("000001.SS", "macro", "上海総合"), ("^HSI", "macro", "ハンセン"), ("^TWII", "macro", "台湾加権"),
]


def fetch_symbol(sym: str, p1: int, p2: int) -> pd.DataFrame | None:
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
           f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")
    r = fetch(url, timeout=60)
    if r.status_code != 200:
        log(SRC, f"{sym}: HTTP {r.status_code} {r.text[:120]}")
        return None
    j = r.json()["chart"]
    if j.get("error") or not j.get("result"):
        log(SRC, f"{sym}: {j.get('error')}")
        return None
    res = j["result"][0]
    ts = res.get("timestamp")
    if not ts:
        return pd.DataFrame()
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    off = res["meta"].get("gmtoffset", 0)
    df = pd.DataFrame({
        "date": [dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date().isoformat() for t in ts],
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
        "adjclose": adj if adj else q["close"], "volume": q["volume"],
    })
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last")
    return df


def update(only: list[str] | None = None) -> None:
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    status = []
    now = int(time.time())
    today = dt.date.today().isoformat()
    try:
        for sym, kind, desc in SYMBOLS:
            if only and sym not in only:
                continue
            p = OUT / "daily" / f"{sym}.csv"
            old = pd.read_csv(p) if p.exists() else None
            if old is not None and len(old):
                start = dt.date.fromisoformat(old["date"].iloc[-1]) - dt.timedelta(days=10)
                p1 = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp())
            else:
                p1 = 0
            new = fetch_symbol(sym, p1, now)
            if new is None:
                status.append((sym, kind, desc, "失敗", "", "", 0))
                continue
            # 当日(未確定の足)は保存しない
            new = new[new["date"] < today]
            if old is not None and len(old):
                df = pd.concat([old[old["date"] < new["date"].min()] if len(new) else old, new], ignore_index=True)
            else:
                df = new
            if len(df):
                df.to_csv(p, index=False)
                status.append((sym, kind, desc, "済", df["date"].iloc[0], df["date"].iloc[-1], len(df)))
            else:
                status.append((sym, kind, desc, "データなし", "", "", 0))
    except Blocked as e:
        log(SRC, f"拒否されたため停止: {e}")
    st = pd.DataFrame(status, columns=["symbol", "kind", "desc", "status", "first", "last", "rows"])
    sp = OUT / "symbols_status.csv"
    if sp.exists() and only:
        o = pd.read_csv(sp)
        st = pd.concat([o[~o.symbol.isin(st.symbol)], st])
    elif sp.exists():  # 途中停止で消さない
        o = pd.read_csv(sp)
        st = pd.concat([st, o[~o.symbol.isin(st.symbol)]])
    st["checked_at"] = now_iso()
    st.to_csv(sp, index=False)
    log(SRC, f"完了: 済 {(st.status == '済').sum()} / {len(st)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    update([s for s in a.only.split(",") if s] or None)


if __name__ == "__main__":
    main()
