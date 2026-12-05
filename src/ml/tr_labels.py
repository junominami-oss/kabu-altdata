"""short-v2: 配当込みトータルリターンのラベル(J-Quants 日足+権利落ち日の配当)を ml-v2 の行(営業日×現上場銘柄)に作る。
仕様: docs/experiments.md の short-v2 節。既存の data/ml/wide は読むだけ。出力は data/ml/v2tr/。

  python3 -m src.ml.tr_labels [--check]   → yT20.npy, ynT20.npy, exd_days.npy, exd_yld.npy(T×N float32)
  --check: Yahoo の調整後終値と J-Quants の R+DY を権利落ち日で突き合わせる(data/ml/v2tr/check_exdiv.json)
前提: python3 -m src.short.panel と python3 -m src.short.exdiv が流してあること。
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from .common import PX, ML, WIDE
from .features import sector_ids, shift

V2 = ML / "v2tr"
H = 20


def jq_grid(px):
    from src.short.panel import Panel
    p = Panel()
    ti = p.cal.get_indexer(px.cal)                                   # ml の営業日 → J-Quants の行
    ci = pd.Index(p.codes).get_indexer([str(c) + "0" for c in px.codes])
    return p, ti, ci


def to_ml(a, ti, ci, T, N, fill=np.nan):
    out = np.full((T, N), fill, np.float32)
    okt, okc = ti >= 0, ci >= 0
    out[np.ix_(np.where(okt)[0], np.where(okc)[0])] = a[np.ix_(ti[okt], ci[okc])]
    return out


def build(check=False):
    V2.mkdir(parents=True, exist_ok=True)
    px = PX(); T, N = px.T, px.N
    p, ti, ci = jq_grid(px)
    okt = ti >= 0
    same = np.array_equal(p.cal[ti[okt]].values, px.cal[okt].values) and (np.diff(ti[okt]) == 1).all()
    print("ml 営業日", T, "うち J-Quants にある日", int(okt.sum()), "連続で一致:", same, " 銘柄対応", int((ci >= 0).sum()), "/", N)
    R, DY, TPX, FIRST, LAST = p["R"].astype(np.float64), p["DY"].astype(np.float64), p["TPX"], p["FIRST"], p["LAST"]
    Tj = p.T
    tri = np.cumprod(1 + R + DY, axis=0)
    idx = np.arange(Tj)[:, None]
    tri[(idx < FIRST[None, :]) | (idx > LAST[None, :])] = np.nan
    e1, eh = shift(tri, -1), shift(tri, -(1 + H))
    b1 = np.r_[TPX[1:], np.nan][:, None]; bh = np.r_[TPX[1 + H:], np.full(1 + H, np.nan)][:, None]
    yj = eh / e1 - 1 - (bh / b1 - 1)
    y = to_ml(yj, ti, ci, T, N)
    np.save(V2 / f"yT{H}.npy", y)
    # 中立版(ml-v2 の targets と同じ: 業種 × 売買代金三分位の平均を引く)
    valid = np.load(WIDE / "_valid.npy"); tv20 = np.load(WIDE / "_tv20.npy")
    gid, names = sector_ids(px)
    tvv = np.where(valid, tv20, np.nan)
    with np.errstate(all="ignore"):
        q1, q2 = np.nanquantile(tvv, 1 / 3, axis=1)[:, None], np.nanquantile(tvv, 2 / 3, axis=1)[:, None]
    terc = (tvv > q1).astype(int) + (tvv > q2).astype(int)
    yv = np.where(valid, y, np.nan).astype(np.float64)
    yn = np.full_like(yv, np.nan)
    for g in range(len(names)):
        m = gid == g
        with np.errstate(all="ignore"):
            secm = np.nanmean(yv[:, m], axis=1)
        sub, tsub = yv[:, m], terc[:, m]
        adj = np.repeat(secm[:, None], m.sum(), axis=1)
        for k in range(3):
            mk = (tsub == k) & np.isfinite(sub)
            cnt = mk.sum(axis=1)
            mu = np.where(mk, sub, 0).sum(axis=1) / np.maximum(cnt, 1)
            adj = np.where((cnt >= 5)[:, None] & (tsub == k), mu[:, None], adj)
        yn[:, m] = sub - adj
    np.save(V2 / f"ynT{H}.npy", yn.astype(np.float32))
    from src.short.exdiv import load as exd_load
    EXD, EXY = exd_load()
    np.save(V2 / "exd_days.npy", to_ml(EXD, ti, ci, T, N)); np.save(V2 / "exd_yld.npy", to_ml(EXY, ti, ci, T, N, fill=0.0))
    yo = np.asarray(np.load(WIDE / f"yn{H}.npy", mmap_mode="r"))
    both = np.isfinite(yo) & np.isfinite(yn)
    print("ynT 有効行", int(np.isfinite(yn).sum()), " 既存 yn と両方ある行", int(both.sum()), " 相関", float(np.corrcoef(yo[both], yn[both])[0, 1]))
    if check:
        # 権利落ち日のリターン: Yahoo 調整後終値 / J-Quants の R / R+DY(利回り1%以上の権利落ち)
        AC = px["AC"]; ry = AC / shift(AC, 1) - 1
        Rm, DYm = to_ml(p["R"], ti, ci, T, N), to_ml(p["DY"], ti, ci, T, N, fill=0.0)
        lb = np.r_[np.nan, px["BC"][1:] / px["BC"][:-1] - 1][:, None]
        rt = np.r_[0.0, TPX[1:] / TPX[:-1] - 1]; rtm = np.full(T, np.nan); rtm[okt] = rt[ti[okt]]
        ex = (DYm >= 0.01) & np.isfinite(ry) & valid
        yr = px.cal.year.values[:, None] * np.ones((1, N), int)
        res = {}
        for lab, m in [("全期間", ex), ("2017〜2021", ex & (yr <= 2021)), ("2022〜2026", ex & (yr >= 2022))]:
            res[lab] = dict(n=int(m.sum()), div_yield=float(DYm[m].mean()),
                            yahoo_adj_excess=float((ry - lb)[m].mean()), jq_price_excess=float((Rm - rtm[:, None])[m].mean()),
                            jq_total_excess=float((Rm + DYm - rtm[:, None])[m].mean()),
                            yahoo_minus_jqprice=float((ry - Rm)[m].mean()), share_yahoo_adjusted=float(((ry - Rm)[m] > 0.5 * DYm[m]).mean()))
        # 既存ラベル yn20 と新ラベル ynT20 の差(権利落ちをまたぐ行 / またがない行)
        cs = np.cumsum(np.nan_to_num(DYm.astype(np.float64)), axis=0)
        span = shift(cs, -(1 + H)) - shift(cs, -1)                       # t+2〜t+21 の配当利回りの合計
        d = yo - yn
        for lab, m in [("またぐ(利回り1%以上)", both & (span >= 0.01)), ("またがない", both & (span == 0))]:
            res["ラベル差 yn−ynT " + lab] = dict(n=int(m.sum()), mean=float(d[m].mean()), span=float(span[m].mean()))
        (V2 / "check_exdiv.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    build("--check" in sys.argv)
