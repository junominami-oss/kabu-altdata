"""進捗率イベントの作成(H1・H2 の材料)。仕様は docs/experiments.md「進捗率から上方修正を先読みする 第1弾」。

入力: data/jquants/{fins_summary,bars_daily,master,forecast_obs,forecast_revisions}.parquet
出力: data/jquants/progress_events.parquet(1行 = 四半期決算短信1件)、data/jquants/progress_events_meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JQ = ROOT / "data" / "jquants"
LAST_EVENT_DATE = "2026-05-14"
SPLIT_DATE = "2025-07-01"
COMMON_MKT = {"0111", "0112", "0113"}
SIZE_BINS = [-np.inf, 0.3e8, 1e8, 10e8, np.inf]
SIZE_LABELS = ["<0.3億円", "0.3〜1億円", "1〜10億円", "10億円以上"]
COST_ONEWAY = {"<0.3億円": 0.005, "0.3〜1億円": 0.003, "1〜10億円": 0.001, "10億円以上": 0.0005}
FLAT = {"1Q": 0.25, "2Q": 0.50, "3Q": 0.75}
ETFS = ["13060", "13050", "13080", "13480", "14750"]


def load_prices():
    b = pd.read_parquet(JQ / "bars_daily.parquet", columns=["Date", "Code", "C", "UL", "Va", "AdjO", "AdjC", "MktCap"])
    b["Date"] = pd.to_datetime(b["Date"])
    piv = lambda c: b.pivot(index="Date", columns="Code", values=c).sort_index()
    AC_raw, AO, VA, MC, UL = piv("AdjC"), piv("AdjO"), piv("Va"), piv("MktCap"), piv("UL")
    traded = AC_raw.notna()
    AC = AC_raw.ffill()
    cal = AC.index
    m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "S33", "S33Nm", "Mkt"])
    m["Date"] = pd.to_datetime(m["Date"])
    # 基準: プライム全銘柄の時価総額加重・配当抜き日次リターン(前日 MktCap 加重、±30% 打ち切り)
    r = (AC / AC.shift(1) - 1).clip(-0.3, 0.3)
    snaps = sorted(m["Date"].unique())
    prime = pd.DataFrame(False, index=cal, columns=AC.columns)
    for i, s in enumerate(snaps):
        e = snaps[i + 1] if i + 1 < len(snaps) else cal[-1] + pd.Timedelta(days=1)
        codes = m[(m["Date"] == s) & (m["Mkt"] == "0111")]["Code"]
        codes = [c for c in codes if c in prime.columns]
        prime.loc[(cal >= s) & (cal < e), codes] = True
    w = MC.ffill().shift(1).where(prime & r.notna())
    bench_r = (r * w).sum(axis=1) / w.sum(axis=1)
    bench_r.iloc[0] = 0.0
    bench = (1 + bench_r.fillna(0)).cumprod()
    # 寄りまでの基準リターンは作れない(指数の始値が無い)ので、プライムの時価総額加重の 前日終値→始値 を使う
    ron = (AO / AC.shift(1) - 1).clip(-0.3, 0.3)
    w2 = MC.ffill().shift(1).where(prime & ron.notna())
    bench_on = (ron * w2).sum(axis=1) / w2.sum(axis=1)
    bench_open = bench.shift(1) * (1 + bench_on)
    etf_corr = {}
    for e in ETFS:
        if e in r.columns:
            x = r[e]
            ok = x.notna() & bench_r.notna()
            etf_corr[e] = {"corr": float(np.corrcoef(x[ok], bench_r[ok])[0, 1]), "n": int(ok.sum()),
                           "cum_etf": float((1 + x[ok]).prod() - 1), "cum_bench": float((1 + bench_r[ok]).prod() - 1)}
    last_px = traded.apply(lambda s: s[s].index.max())
    first_px = traded.apply(lambda s: s[s].index.min())
    info = {"etf_corr": etf_corr, "cal_n": len(cal), "cal_min": str(cal[0].date()), "cal_max": str(cal[-1].date()),
            "codes": int(AC.shape[1]),
            "codes_ending_early": int((last_px < cal[-1] - pd.Timedelta(days=10)).sum()),
            "codes_starting_late": int((first_px > cal[0] + pd.Timedelta(days=10)).sum()),
            "prime_n_first": int(prime.iloc[0].sum()), "prime_n_last": int(prime.iloc[-1].sum())}
    return dict(cal=cal, AC=AC, AO=AO, VA=VA, UL=UL, traded=traded, bench=bench, bench_open=bench_open,
                master=m, last_px=last_px, info=info)


def close_cutoff(d):
    return "15:00:00" if d < "2024-11-05" else "15:30:00"


def main():
    P = load_prices()
    cal, AC, AO = P["cal"], P["AC"], P["AO"]
    calv = cal.values
    f = pd.read_parquet(JQ / "fins_summary.parquet")
    f = f[~f["DocType"].str.contains("REIT")].copy()
    f["DiscTime"] = f["DiscTime"].replace("", None).fillna("23:59:00")
    f["ts"] = pd.to_datetime(f["DiscDate"] + " " + f["DiscTime"])
    stmt = f[f["DocType"].str.contains("FinancialStatements")].sort_values(["Code", "ts", "DiscNo"])
    rev = pd.read_parquet(JQ / "forecast_revisions.parquet")
    obs = pd.read_parquet(JQ / "forecast_obs.parquet")
    meta = {"prices": P["info"], "funnel": {}}

    # ---- 対象イベント
    q = stmt[stmt["CurPerType"].isin(["1Q", "2Q", "3Q"])].copy()
    meta["funnel"]["四半期短信(REIT除く)"] = len(q)
    con = q["OP"].notna() & q["FOP"].notna()
    nc = ~con & q["NCOP"].notna() & q["FNCOP"].notna()
    q["op_cum"] = np.where(con, q["OP"], np.where(nc, q["NCOP"], np.nan))
    q["fop"] = np.where(con, q["FOP"], np.where(nc, q["FNCOP"], np.nan))
    q["consolidated"] = con
    meta["funnel"]["うち累計OPが無い(銀行等)"] = int((q["OP"].isna() & q["NCOP"].isna()).sum())
    meta["funnel"]["うちOPはあるが通期OP予想が無い"] = int(((q["OP"].notna() | q["NCOP"].notna()) & q["fop"].isna()).sum())
    q = q[q["op_cum"].notna() & q["fop"].notna()]
    meta["funnel"]["OPと通期OP予想が両方ある"] = len(q)
    meta["funnel"]["うち通期OP予想が0以下"] = int((q["fop"] <= 0).sum())
    q = q[q["fop"] > 0]
    q = q.drop_duplicates(["Code", "CurPerType", "CurFYEn"], keep="first")      # 同じ期の再開示(訂正)は最初の1件
    meta["funnel"]["FOP>0・期ごとに最初の1件"] = len(q)
    meta["funnel"]["うち開示日が2026-05-15以降(結果が期間外)"] = int((q["DiscDate"] > LAST_EVENT_DATE).sum())
    q = q[q["DiscDate"] <= LAST_EVENT_DATE]

    # 銘柄一覧(開示日以前の最新の時点)
    m = P["master"].sort_values("Date")
    q = pd.merge_asof(q.sort_values("ts"), m.rename(columns={"Date": "mdate"}).sort_values("mdate"),
                      left_on="ts", right_on="mdate", by="Code", direction="backward")
    meta["funnel"]["うち銘柄一覧に無い/普通株3市場以外"] = int((~q["Mkt"].isin(COMMON_MKT)).sum())
    q = q[q["Mkt"].isin(COMMON_MKT) & q["Code"].isin(AC.columns)].reset_index(drop=True)
    meta["funnel"]["H1・H2の候補イベント"] = len(q)

    # ---- 進捗率と基準
    q["p"] = (q["op_cum"] / q["fop"]).clip(-1, 2)
    q["b_flat"] = q["CurPerType"].map(FLAT)
    q = q.sort_values("ts").reset_index(drop=True)
    b_ind = np.full(len(q), np.nan)
    for (s33, per), g in q.groupby(["S33", "CurPerType"]):
        d = g["DiscDate"].values; pv = g["p"].values
        for i, ix in enumerate(g.index):
            past = pv[d < d[i]]
            if len(past) >= 10:
                b_ind[ix] = np.median(past)
    q["b_ind_raw"] = b_ind
    q["b_ind"] = q["b_ind_raw"].fillna(q["b_flat"])
    # 会社自身の前年同四半期: 前年の累計OP ÷ 前年の通期実績OP
    fy = stmt[stmt["CurPerType"].eq("FY")].copy()
    fy["fy_op"] = fy["OP"].where(fy["OP"].notna(), fy["NCOP"])
    fy = fy.dropna(subset=["fy_op"]).drop_duplicates(["Code", "CurFYEn"], keep="first")[["Code", "CurFYEn", "fy_op", "ts"]]
    fy = fy.rename(columns={"CurFYEn": "prev_fy_end", "ts": "prev_fy_ts"})
    allq = stmt[stmt["CurPerType"].isin(["1Q", "2Q", "3Q"])].copy()
    allq["pq_op"] = allq["OP"].where(allq["OP"].notna(), allq["NCOP"])
    allq = allq.dropna(subset=["pq_op"]).drop_duplicates(["Code", "CurPerType", "CurFYEn"], keep="first")
    allq = allq[["Code", "CurPerType", "CurFYEn", "pq_op"]].rename(columns={"CurFYEn": "prev_fy_end"})
    q["prev_fy_end"] = (pd.to_datetime(q["CurFYSt"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    q = q.merge(allq, on=["Code", "CurPerType", "prev_fy_end"], how="left").merge(fy, on=["Code", "prev_fy_end"], how="left")
    ratio = q["pq_op"] / q["fy_op"]
    ok = (q["fy_op"] > 0) & (q["prev_fy_ts"] < q["ts"]) & ratio.between(0.02, 1.5)
    q["b_firm"] = ratio.where(ok)
    q["b_main"] = q["b_firm"].fillna(q["b_ind"])
    q["b_main_src"] = np.where(q["b_firm"].notna(), "自社前年", np.where(q["b_ind_raw"].notna(), "業種", "25/50/75"))
    for k in ["flat", "ind", "main"]:
        q[f"x_{k}"] = q["p"] - q[f"b_{k}"]

    # ---- 目的変数(H1)と売りの条件(H2)
    stmt_by = {c: g[["ts", "CurPerType", "CurFYEn", "OP", "NCOP"]].values for c, g in stmt.groupby("Code")}
    rev_op = rev[rev["op_chg"]].sort_values("ts")
    rev_by = {k: g[["ts", "op", "op_prev"]].values for k, g in rev_op.groupby(["Code", "fy_end"])}
    obs_op = obs[obs["op"].notna()].sort_values("ts")
    obs_by = {k: g[["ts", "op"]].values for k, g in obs_op.groupby(["Code", "fy_end"])}
    simul = set(zip(rev_op["Code"], rev_op["fy_end"], rev_op["ts"]))
    simul_dir = {(a, b, c): d for a, b, c, d in zip(rev_op["Code"], rev_op["fy_end"], rev_op["ts"], rev_op["op_dir"])}

    res = []
    for row in q.itertuples(index=False):
        ts = row.ts
        nxt = None
        for s in stmt_by[row.Code]:
            if s[0] > ts and not (s[1] == row.CurPerType and s[2] == row.CurFYEn):
                nxt = s; break
        key = (row.Code, row.CurFYEn)
        rv = [x for x in rev_by.get(key, []) if x[0] > ts and (nxt is None or x[0] <= nxt[0])]
        up = [x for x in rv if x[1] > x[2]]
        dn = [x for x in rv if x[1] < x[2]]
        ob = [x for x in obs_by.get(key, []) if x[0] > ts and (nxt is None or x[0] <= nxt[0])]
        last_f = ob[-1][1] if ob else row.fop
        land = np.nan
        if nxt is not None and row.CurPerType == "3Q" and nxt[1] == "FY" and nxt[2] == row.CurFYEn:
            a = nxt[3] if pd.notna(nxt[3]) else nxt[4]
            if pd.notna(a):
                land = a / row.fop - 1
        exit_ts = None
        if up:
            exit_ts = up[0][0]
        elif nxt is not None:
            exit_ts = nxt[0]
        res.append(dict(has_next=nxt is not None, next_ts=None if nxt is None else nxt[0],
                        next_per=None if nxt is None else nxt[1],
                        UP=bool(up), DOWN=bool(dn), n_rev=len(rv), rr=(last_f - row.fop) / row.fop, land=land,
                        up_ts=up[0][0] if up else None, exit_ts=exit_ts, exit_reason="上方修正" if up else ("次の決算" if nxt is not None else "次の決算なし"),
                        simul=simul_dir.get((row.Code, row.CurFYEn, ts), "none")))
    q = pd.concat([q, pd.DataFrame(res)], axis=1)

    # ---- 株価
    col = {c: i for i, c in enumerate(AC.columns)}
    ACv, AOv, VAv, TRv, ULv = AC.values, AO.values, P["VA"].values, P["traded"].values, P["UL"].values
    Bc, Bo = P["bench"].values, P["bench_open"].values
    N = len(cal)
    out = []
    for row in q.itertuples(index=False):
        j = col[row.Code]
        D = np.datetime64(row.DiscDate)
        i_ge = int(np.searchsorted(calv, D, side="left"))        # D 以降の最初の営業日
        buy = int(np.searchsorted(calv, D, side="right"))        # D より後の最初の営業日
        is_bd = i_ge < N and calv[i_ge] == D
        intraday = is_bd and row.DiscTime < close_cutoff(row.DiscDate)
        pre, post = (i_ge - 1, i_ge) if intraday else ((i_ge if is_bd else i_ge - 1), buy)
        d = dict(buy_date=None, tv20=np.nan, mom60=np.nan, react=np.nan, r_close=np.nan, r_open=np.nan,
                 hold_days=np.nan, exit_date=None, px_note="")
        if buy >= N or pre < 0 or post >= N:
            d["px_note"] = "期間外"; out.append(d); continue
        d["buy_date"] = cal[buy]
        v = VAv[max(0, i_ge - 20):i_ge, j]; v = v[~np.isnan(v)]
        if len(v) >= 10:
            d["tv20"] = float(np.median(v))
        p0 = i_ge - 1
        if p0 - 60 >= 0 and ACv[p0 - 60, j] > 0:
            d["mom60"] = ACv[p0, j] / ACv[p0 - 60, j] - Bc[p0] / Bc[p0 - 60]
        if ACv[pre, j] > 0:
            d["react"] = ACv[post, j] / ACv[pre, j] - Bc[post] / Bc[pre]
        # 売りの日
        if row.exit_ts is None or pd.isna(row.exit_ts):
            last = P["last_px"][row.Code]
            ex = int(np.searchsorted(calv, np.datetime64(last), side="left"))
            d["delisted_like"] = bool(ex < N - 5)
        else:
            ed = np.datetime64(pd.Timestamp(row.exit_ts).normalize())
            e_ge = int(np.searchsorted(calv, ed, side="left"))
            e_bd = e_ge < N and calv[e_ge] == ed
            tstr = pd.Timestamp(row.exit_ts).strftime("%H:%M:%S")
            ex = e_ge if (e_bd and tstr < close_cutoff(str(ed)[:10])) else int(np.searchsorted(calv, ed, side="right"))
        if ex >= N:
            d["px_note"] = "売りが期間外"; out.append(d); continue
        if ex <= buy:
            d["px_note"] = "買いの日以前に売り条件"; out.append(d); continue
        if not TRv[buy, j] or not (ACv[buy, j] > 0):
            d["px_note"] = "買いの日に値が付かず"; out.append(d); continue
        d["exit_date"] = cal[ex]; d["hold_days"] = ex - buy
        d["ul_buy"] = str(ULv[buy, j]) == "1"
        d["r_close"] = ACv[ex, j] / ACv[buy, j] - Bc[ex] / Bc[buy]
        d["raw_close"] = ACv[ex, j] / ACv[buy, j] - 1
        if buy + 1 < N and ex >= buy + 1 and AOv[buy + 1, j] > 0:
            d["r_open"] = ACv[ex, j] / AOv[buy + 1, j] - Bc[ex] / Bo[buy + 1]
        out.append(d)
    q = pd.concat([q, pd.DataFrame(out)], axis=1)
    q["size"] = pd.cut(q["tv20"], SIZE_BINS, labels=SIZE_LABELS, right=False).astype(object)
    q["cost_rt"] = q["size"].map(COST_ONEWAY).astype(float).fillna(0.005) * 2
    q["half"] = np.where(q["DiscDate"] < SPLIT_DATE, "前半", "後半")
    dd = pd.to_datetime(q["DiscDate"])
    q["season"] = dd.dt.year.astype(str) + "Q" + dd.dt.quarter.astype(str)
    q.loc[q["season"] == "2024Q3", "season"] = "2024Q4"      # 9/11〜9/30 は 2024Q4 に含める(仕様)
    meta["funnel"]["次の決算短信あり(H1対象)"] = int(q["has_next"].sum())
    meta["funnel"]["H2でリターンあり"] = int(q["r_close"].notna().sum())
    meta["px_note"] = q["px_note"].value_counts().to_dict()
    meta["exit_reason_h2"] = q[q["r_close"].notna()]["exit_reason"].value_counts().to_dict()
    meta["b_main_src"] = {f"{a}|{b}": int(n) for (a, b), n in q.groupby(["half", "b_main_src"]).size().items()}
    keep = ["Code", "DiscDate", "DiscTime", "ts", "DocType", "CurPerType", "CurFYEn", "consolidated", "S33", "S33Nm", "Mkt",
            "op_cum", "fop", "p", "b_flat", "b_ind", "b_firm", "b_main", "b_main_src", "x_flat", "x_ind", "x_main",
            "has_next", "next_ts", "next_per", "UP", "DOWN", "n_rev", "rr", "land", "up_ts", "exit_ts", "exit_reason", "simul",
            "buy_date", "exit_date", "hold_days", "tv20", "size", "cost_rt", "mom60", "react", "r_close", "raw_close", "r_open",
            "ul_buy", "delisted_like", "px_note", "half", "season"]
    q[[k for k in keep if k in q.columns]].to_parquet(JQ / "progress_events.parquet", index=False)
    (JQ / "progress_events_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
