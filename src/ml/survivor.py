"""ml-v2 生存バイアスの実測(J-Quants 日足。上場廃止銘柄を含む)。

  python3 -m src.ml.survivor          # 取得済みの日足だけで計算 → reports/ml-v2.survivor.md, data/ml/survivor.json
J-Quants の日足(その日に上場していた全銘柄)だけを使い、「現在も上場している銘柄(=Yahoo 株価のある 3,696 銘柄)だけ」と
「廃止銘柄を含む全銘柄」で、(a) 等ウェイト平均、(b) 単純ルール(60日モメンタム上位10%、5日リバーサル上位10%、低ボラ上位10%)を比べる。
株価は AdjC(分割調整のみ、配当なし)、TOPIX も配当なし。廃止銘柄の最後の値付き日の後は (i) 0%(現金化できた)と (ii) −100% の両方を出す。
"""
from __future__ import annotations
import gzip, json
import numpy as np
import pandas as pd
from .common import PX, DATA, ML, ROOT

JQ = DATA / "jquants"


def load():
    fs = sorted((JQ / "bars_daily").glob("*.json.gz"))
    dates, cols = [], {}
    recs = []
    for f in fs:
        b = json.load(gzip.open(f)); rows = b["data"] if isinstance(b, dict) else b
        if not rows:
            continue
        df = pd.DataFrame(rows)[["Date", "Code", "AdjC", "Va", "C"]]
        recs.append(df)
    d = pd.concat(recs)
    d["AdjC"] = pd.to_numeric(d["AdjC"], errors="coerce").where(lambda x: x > 0); d["Va"] = pd.to_numeric(d["Va"], errors="coerce")
    d = d[d["Code"].str.len() == 5]
    C = d.pivot(index="Date", columns="Code", values="AdjC"); V = d.pivot(index="Date", columns="Code", values="Va")
    C.index = pd.to_datetime(C.index); V.index = C.index
    return C.sort_index(), V.sort_index()


def stock_codes():
    """普通株(33業種が付いている銘柄)。銘柄一覧の全時点の和集合。"""
    ok = set()
    for f in sorted((JQ / "master").glob("*.json.gz")):
        b = json.load(gzip.open(f)); rows = b["data"] if isinstance(b, dict) else b
        for r in rows:
            if r.get("S33") not in (None, "", "9999") and r["Code"].endswith("0") and "PRO" not in (r.get("MktNm") or ""):
                ok.add(r["Code"])
    return ok


def main():
    px = PX()
    C, V = load()
    cal_all = pd.to_datetime([x["Date"] for x in (lambda b: b["data"] if isinstance(b, dict) else b)(json.load(open(JQ / "topix.json")))])
    tp = pd.Series([x["C"] for x in (lambda b: b["data"] if isinstance(b, dict) else b)(json.load(open(JQ / "topix.json")))], index=cal_all)
    # 連続して取得できている日だけ使う(取得途中の穴をまたぐリターンは作らない)
    pos = pd.Index(cal_all).get_indexer(C.index)
    contig = np.r_[False, np.diff(pos) == 1]
    stocks = sorted(stock_codes() & set(C.columns))
    C, V = C[stocks], V[stocks]
    surv = np.array([c[:4] in set(px.codes) for c in stocks])
    Cv = C.values
    r = Cv[1:] / Cv[:-1] - 1
    r = np.vstack([np.full((1, Cv.shape[1]), np.nan), r])
    r[~contig] = np.nan
    r = np.clip(r, -0.9, 3.0)
    last = pd.DataFrame(Cv).apply(lambda s: s.last_valid_index()).values.astype(float)
    T = len(C)
    # 廃止: 最後の値付き日がデータ末尾より 10 営業日以上前で、現存でない
    delisted = ~surv & (last < T - 10)
    idx = np.arange(T)[:, None]
    gone_next = (idx == (last[None, :] + 1)) & delisted[None, :]          # 最後の日の翌日
    rb = np.array(tp.reindex(C.index).pct_change().values, dtype=float); rb[~contig] = np.nan
    yrs = C.index.year.values
    res = {"days": int(T), "first": str(C.index[0].date()), "last": str(C.index[-1].date()), "contig_days": int(contig.sum()),
           "n_stocks": len(stocks), "n_surv": int(surv.sum()), "n_delisted": int(delisted.sum())}
    V20 = V.rolling(20, min_periods=10).median().values
    have_prev = np.vstack([np.zeros((1, Cv.shape[1]), bool), np.isfinite(Cv[:-1])])

    def ew(mask_cols, death=None, band=None):
        rr = np.where(have_prev, r, np.nan)
        if death is not None:
            rr = np.where(gone_next, death, rr)
        m = np.isfinite(rr) & mask_cols[None, :]
        if band is not None:
            vb = np.vstack([np.full((1, Cv.shape[1]), np.nan), V20[:-1]])
            m &= (vb >= band[0]) & (vb < band[1])
        with np.errstate(all="ignore"):
            return np.where(m, rr, 0).sum(axis=1) / np.maximum(m.sum(axis=1), 1)

    allc = np.ones(len(stocks), bool)
    series = {"現存のみ": ew(surv), "廃止含む(最終日の後 0%)": ew(allc, 0.0), "廃止含む(最終日の翌日 −100%)": ew(allc, -1.0)}
    L = ["# ml-v2 生存バイアスの実測(J-Quants 日足)\n",
         f"自動生成(`python3 -m src.ml.survivor`)。日足 {res['first']}〜{res['last']} の {T} 日(うち前日と連続している {res['contig_days']} 日だけリターンに使用)。"
         f"普通株 {len(stocks)} 銘柄、うち現存(Yahoo 株価あり){res['n_surv']}、期間中に消えた {res['n_delisted']}。株価・TOPIX とも配当なし。\n",
         "## (a) 全銘柄等ウェイト(毎日入れ替え・コストなし)の対TOPIX 年率超過\n",
         "| 年 | 日数 | " + " | ".join(series) + " | 現存のみ − 廃止含む(0%) | 現存のみ − 廃止含む(−100%) | 年初の銘柄数(全/現存) |", "|---|---|" + "---|" * (len(series) + 3)]
    ok = contig & np.isfinite(rb)
    rows = []
    for y in list(sorted(set(yrs))) + ["全期間"]:
        m = ok & ((yrs == y) if y != "全期間" else True)
        if m.sum() < 20:
            continue
        v = {k: float((s[m] - rb[m]).mean() * 245) for k, s in series.items()}
        d0 = v["現存のみ"] - v["廃止含む(最終日の後 0%)"]; d1 = v["現存のみ"] - v["廃止含む(最終日の翌日 −100%)"]
        i0 = np.where(m)[0][0]
        nall, ns = int(np.isfinite(Cv[i0]).sum()), int(np.isfinite(Cv[i0][surv]).sum())
        rows.append((y, int(m.sum()), v, d0, d1))
        L.append(f"| {y} | {int(m.sum())} | " + " | ".join(f"{v[k] * 100:+.2f}%" for k in series) + f" | {d0 * 100:+.2f}% | {d1 * 100:+.2f}% | {nall} / {ns} |")
        res[f"ew|{y}"] = dict(v, d0=d0, d1=d1, n_all=nall, n_surv=ns)
    L.append("\n### 売買代金帯別(20日中央値、全期間、年率超過)\n")
    L.append("| 帯 | 現存のみ | 廃止含む(0%) | 廃止含む(−100%) | 差(0%) | 差(−100%) |"); L.append("|---|---|---|---|---|---|")
    for lab, band in [("1億円未満", (0, 1e8)), ("1〜10億円", (1e8, 1e9)), ("10億円以上", (1e9, np.inf))]:
        a0 = (ew(surv, None, band)[ok] - rb[ok]).mean() * 245; a1 = (ew(allc, 0.0, band)[ok] - rb[ok]).mean() * 245; a2 = (ew(allc, -1.0, band)[ok] - rb[ok]).mean() * 245
        L.append(f"| {lab} | {a0 * 100:+.2f}% | {a1 * 100:+.2f}% | {a2 * 100:+.2f}% | {(a0 - a1) * 100:+.2f}% | {(a0 - a2) * 100:+.2f}% |")
        res[f"band|{lab}"] = [float(a0), float(a1), float(a2)]
    # (b) 単純ルール: 週次、上位10%、20日先(t+1 引け → t+21 引け)。連続区間のみ
    L.append("\n## (b) 単純ルール上位10%の20日先リターン(t+1 引け → 20営業日後、対TOPIX、コスト前、週次)\n")
    L.append("| ルール | 現存のみ | 廃止含む(消えた後は最後の値のまま=0%) | 廃止含む(期間中に消えたら −100%) | 週数 |"); L.append("|---|---|---|---|---|")
    lr = np.log1p(np.nan_to_num(r)); cs = np.cumsum(lr, axis=0)
    lb = np.cumsum(np.log1p(np.nan_to_num(rb)))
    seg = np.cumsum(~contig)                         # 連続区間の番号
    wk = C.index.isocalendar().year.values * 100 + C.index.isocalendar().week.values
    we = np.where(np.r_[wk[1:] != wk[:-1], True])[0]
    vol = pd.DataFrame(np.where(contig[:, None], r, np.nan)).rolling(60, min_periods=40).std().values
    Cf = pd.DataFrame(Cv).ffill().values
    out = {k: {"s": [], "a0": [], "a1": []} for k in ["60日モメンタム", "5日リバーサル", "低ボラ(60日)"]}
    for t in we:
        if t - 60 < 0 or t + 21 >= T or seg[t - 60] != seg[t + 21]:
            continue
        live = np.isfinite(Cv[t]) & np.isfinite(Cv[t - 60])
        fwd = Cf[t + 21] / Cf[t + 1] - 1
        b = np.exp(lb[t + 21] - lb[t + 1]) - 1
        died = ~np.isfinite(Cv[t + 21]) & delisted
        sc = {"60日モメンタム": cs[t] - cs[t - 60], "5日リバーサル": -(cs[t] - cs[t - 5]), "低ボラ(60日)": -vol[t]}
        for k, s in sc.items():
            for uni, key in [(live & surv, "s"), (live, "a0"), (live, "a1")]:
                sv = np.where(uni & np.isfinite(s), s, np.nan)
                n = int(np.isfinite(sv).sum())
                if n < 100:
                    continue
                thr = np.nanquantile(sv, 0.9)
                top = sv >= thr
                f = np.where(died, -1.0, fwd) if key == "a1" else fwd
                out[k][key].append(float(np.nanmean(f[top])) - b)
    for k, v in out.items():
        if v["s"]:
            L.append(f"| {k} | {np.mean(v['s']) * 100:+.2f}% | {np.mean(v['a0']) * 100:+.2f}% | {np.mean(v['a1']) * 100:+.2f}% | {len(v['s'])} |")
            res[f"rule|{k}"] = [float(np.mean(v["s"])), float(np.mean(v["a0"])), float(np.mean(v["a1"])), len(v["s"])]
    # 廃止銘柄の最後の60日のリターン(TOB か破綻かの目安)
    lastret = []
    for jx in np.where(delisted)[0]:
        li = int(last[jx])
        if li - 60 >= 0 and np.isfinite(Cf[li - 60, jx]) and seg[li - 60] == seg[li]:
            lastret.append(Cv[li, jx] / Cf[li - 60, jx] - 1 - (np.exp(lb[li] - lb[li - 60]) - 1))
    if lastret:
        lastret = np.array(lastret)
        L.append(f"\n## 消えた銘柄の「最後の60営業日」の対TOPIX超過リターン({len(lastret)} 銘柄)\n")
        L.append(f"平均 {lastret.mean() * 100:+.1f}%、中央値 {np.median(lastret) * 100:+.1f}%、+10%超 {np.mean(lastret > 0.1) * 100:.0f}%、−30%未満 {np.mean(lastret < -0.3) * 100:.0f}%。"
                 "プラスが多ければ TOB・MBO 型(プレミアム付きで退出)、大きなマイナスが多ければ破綻型。\n")
        res["lastret"] = dict(n=len(lastret), mean=float(lastret.mean()), median=float(np.median(lastret)), up10=float(np.mean(lastret > 0.1)), dn30=float(np.mean(lastret < -0.3)))
    (ROOT / "reports" / "ml-v2.survivor.md").write_text("\n".join(L))
    (ML / "survivor.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(res)


if __name__ == "__main__":
    main()
