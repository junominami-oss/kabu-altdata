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
LAST_EVENT_DATE = "2026-08-05"
TRAIN_END, CONFIRM_END = "2021-12-31", "2024-12-31"
COMMON_MKT = {"0101", "0102", "0104", "0106", "0107", "0111", "0112", "0113"}   # 東証一部・二部・マザーズ・JASDAQ(S/G)、プライム・スタンダード・グロース
CAP_BINS = [-np.inf, 1e4, 3e4, 1e5, np.inf]       # MktCap は百万円
CAP_LABELS = ["100億円未満", "100〜300億円", "300〜1,000億円", "1,000億円以上"]
SIZE_BINS = [-np.inf, 0.3e8, 1e8, 10e8, np.inf]
SIZE_LABELS = ["<0.3億円", "0.3〜1億円", "1〜10億円", "10億円以上"]
COST_ONEWAY = {"<0.3億円": 0.005, "0.3〜1億円": 0.003, "1〜10億円": 0.001, "10億円以上": 0.0005}
FLAT = {"1Q": 0.25, "2Q": 0.50, "3Q": 0.75}


def load_prices():
    parts = [pd.read_parquet(p, columns=["Date", "Code", "UL", "Va", "AdjO", "AdjC", "MktCap"])
             for p in sorted(JQ.glob("bars_daily_*.parquet"))]
    b = pd.concat(parts, ignore_index=True)
    del parts
    b["Date"] = pd.to_datetime(b["Date"])
    b = b.drop_duplicates(["Date", "Code"])
    b["UL"] = (b["UL"].astype(str) == "1").astype(float)
    piv = lambda c: b.pivot(index="Date", columns="Code", values=c).sort_index().astype("float32" if c == "UL" else "float64")
    AC_raw, AO, VA, MC, UL = piv("AdjC"), piv("AdjO"), piv("Va"), piv("MktCap"), piv("UL")
    del b
    traded = AC_raw.notna()
    AC = AC_raw.ffill()
    cal = AC.index
    t = pd.read_parquet(JQ / "topix.parquet")
    t["Date"] = pd.to_datetime(t["Date"])
    t = t.set_index("Date").reindex(cal)
    m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "S33", "S33Nm", "Mkt"])
    m["Date"] = pd.to_datetime(m["Date"])
    anyt = traded.values.any(axis=0)
    idx_last = np.where(anyt, len(cal) - 1 - traded.values[::-1].argmax(axis=0), -1)
    idx_first = np.where(anyt, traded.values.argmax(axis=0), -1)
    last_px = pd.Series(idx_last, index=AC.columns)
    info = {"cal_n": len(cal), "cal_min": str(cal[0].date()), "cal_max": str(cal[-1].date()), "codes": int(AC.shape[1]),
            "codes_ending_early": int(((idx_last >= 0) & (idx_last < len(cal) - 10)).sum()),
            "codes_starting_late": int((idx_first > 10).sum()),
            "topix_missing_days": int(t["C"].isna().sum()),
            "topix_first": float(t["C"].dropna().iloc[0]), "topix_last": float(t["C"].dropna().iloc[-1])}
    return dict(cal=cal, AC=AC, AO=AO, VA=VA, MC=MC.ffill(), UL=UL, traded=traded, bench=t["C"].ffill(), bench_open=t["O"],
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
    f["DiscTime"] = np.where(f["DiscTime"].str.len() == 5, f["DiscTime"] + ":00", f["DiscTime"])      # 古い年は HH:MM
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
    meta["funnel"]["うち開示日が2026-08-06以降(結果が期間外)"] = int((q["DiscDate"] > LAST_EVENT_DATE).sum())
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
    dnum = pd.to_datetime(q["DiscDate"]).values.astype("datetime64[D]").astype(np.int64)
    for (s33, per), g in q.groupby(["S33", "CurPerType"]):
        d = dnum[g.index.values]; pv = g["p"].values          # g は ts 順 = 開示日の昇順
        lo = np.searchsorted(d, d - 1095, side="left"); hi = np.searchsorted(d, d, side="left")
        for i, ix in enumerate(g.index):
            if hi[i] - lo[i] >= 10:
                b_ind[ix] = np.median(pv[lo[i]:hi[i]])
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
    hist = allq.merge(fy, on=["Code", "prev_fy_end"], how="inner")
    hist["ratio"] = hist["pq_op"] / hist["fy_op"]
    hist = hist[(hist["fy_op"] > 0) & hist["ratio"].between(0.02, 1.5)].sort_values("prev_fy_end")
    hist_by = {k: g[["prev_fy_end", "prev_fy_ts", "ratio"]].values for k, g in hist.groupby(["Code", "CurPerType"])}
    b_firm = np.full(len(q), np.nan); n_firm = np.zeros(len(q), int)
    for i, row in enumerate(q[["Code", "CurPerType", "CurFYEn", "ts"]].itertuples(index=False)):
        h = hist_by.get((row.Code, row.CurPerType))
        if h is None:
            continue
        v = [x[2] for x in h if x[0] < row.CurFYEn and x[1] < row.ts][-3:]      # 直近3決算期まで
        if v:
            b_firm[i] = np.median(v); n_firm[i] = len(v)
    q["b_firm"] = b_firm; q["n_firm"] = n_firm
    q["b_main"] = q["b_firm"].fillna(q["b_ind"])
    q["b_main_src"] = np.where(q["b_firm"].notna(), "自社過去", np.where(q["b_ind_raw"].notna(), "業種", "25/50/75"))
    for k in ["flat", "ind", "main"]:
        q[f"x_{k}"] = q["p"] - q[f"b_{k}"]

    # ---- 目的変数(H1)と売りの条件(H2)
    stmt_by = {c: g[["ts", "CurPerType", "CurFYEn", "OP", "NCOP"]].values for c, g in stmt.groupby("Code")}
    rev_op = rev[rev["op_chg"]].sort_values("ts")
    rev_by = {k: g[["ts", "op", "op_prev"]].values for k, g in rev_op.groupby(["Code", "fy_end", "consolidated"])}
    obs_op = obs[obs["op"].notna()].sort_values("ts")
    obs_by = {k: g[["ts", "op"]].values for k, g in obs_op.groupby(["Code", "fy_end", "consolidated"])}
    simul_dir = {(a, b, e, c): d for a, b, e, c, d in zip(rev_op["Code"], rev_op["fy_end"], rev_op["consolidated"], rev_op["ts"], rev_op["op_dir"])}

    res = []
    for row in q.itertuples(index=False):
        ts = row.ts
        nxt = None
        for s in stmt_by[row.Code]:
            if s[0] > ts and not (s[1] == row.CurPerType and s[2] == row.CurFYEn):
                nxt = s; break
        key = (row.Code, row.CurFYEn, bool(row.consolidated))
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
                        simul=simul_dir.get((row.Code, row.CurFYEn, bool(row.consolidated), ts), "none")))
    q = pd.concat([q, pd.DataFrame(res)], axis=1)

    # ---- 株価
    col = {c: i for i, c in enumerate(AC.columns)}
    ACv, AOv, VAv, TRv, ULv, MCv = AC.values, AO.values, P["VA"].values, P["traded"].values, P["UL"].values, P["MC"].values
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
        d = dict(buy_date=None, mcap=np.nan, tv20=np.nan, mom60=np.nan, react=np.nan, r_close=np.nan, r_open=np.nan,
                 hold_days=np.nan, exit_date=None, px_note="")
        if buy >= N or pre < 0 or post >= N:
            d["px_note"] = "期間外"; out.append(d); continue
        d["buy_date"] = cal[buy]
        v = VAv[max(0, i_ge - 20):i_ge, j]; v = v[~np.isnan(v)]
        if len(v) >= 10:
            d["tv20"] = float(np.median(v))
        p0 = i_ge - 1
        if p0 >= 0:
            d["mcap"] = MCv[p0, j]
        if p0 - 60 >= 0 and ACv[p0 - 60, j] > 0:
            d["mom60"] = ACv[p0, j] / ACv[p0 - 60, j] - Bc[p0] / Bc[p0 - 60]
        if ACv[pre, j] > 0:
            d["react"] = ACv[post, j] / ACv[pre, j] - Bc[post] / Bc[pre]
        # 売りの日
        if row.exit_ts is None or pd.isna(row.exit_ts):
            ex = int(P["last_px"][row.Code])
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
        d["ul_buy"] = bool(ULv[buy, j] == 1)
        d["r_close"] = ACv[ex, j] / ACv[buy, j] - Bc[ex] / Bc[buy]
        d["raw_close"] = ACv[ex, j] / ACv[buy, j] - 1
        if buy + 1 < N and ex >= buy + 1 and AOv[buy + 1, j] > 0 and Bo[buy + 1] > 0:
            d["r_open"] = ACv[ex, j] / AOv[buy + 1, j] - Bc[ex] / Bo[buy + 1]
        out.append(d)
    q = pd.concat([q, pd.DataFrame(out)], axis=1)
    q["size"] = pd.cut(q["tv20"], SIZE_BINS, labels=SIZE_LABELS, right=False).astype(object)
    q["cost_rt"] = q["size"].map(COST_ONEWAY).astype(float).fillna(0.005) * 2
    q["cap"] = pd.cut(q["mcap"], CAP_BINS, labels=CAP_LABELS, right=False).astype(object)
    q["half"] = np.where(q["DiscDate"] <= TRAIN_END, "学習", np.where(q["DiscDate"] <= CONFIRM_END, "確認", "最終"))
    q["year"] = q["DiscDate"].str[:4]
    dd = pd.to_datetime(q["DiscDate"])
    q["season"] = dd.dt.year.astype(str) + "Q" + dd.dt.quarter.astype(str)
    meta["funnel"]["次の決算短信あり(H1対象)"] = int(q["has_next"].sum())
    meta["funnel"]["H2でリターンあり"] = int(q["r_close"].notna().sum())
    meta["px_note"] = q["px_note"].value_counts().to_dict()
    meta["exit_reason_h2"] = q[q["r_close"].notna()]["exit_reason"].value_counts().to_dict()
    meta["b_main_src"] = {f"{a}|{b}": int(n) for (a, b), n in q.groupby(["half", "b_main_src"]).size().items()}
    keep = ["Code", "DiscDate", "DiscTime", "ts", "DocType", "CurPerType", "CurFYEn", "consolidated", "S33", "S33Nm", "Mkt",
            "op_cum", "fop", "p", "b_flat", "b_ind", "b_firm", "b_main", "b_main_src", "x_flat", "x_ind", "x_main",
            "has_next", "next_ts", "next_per", "UP", "DOWN", "n_rev", "rr", "land", "up_ts", "exit_ts", "exit_reason", "simul",
            "n_firm", "year", "buy_date", "exit_date", "hold_days", "mcap", "cap", "tv20", "size", "cost_rt", "mom60", "react", "r_close", "raw_close", "r_open",
            "ul_buy", "delisted_like", "px_note", "half", "season"]
    q[[k for k in keep if k in q.columns]].to_parquet(JQ / "progress_events.parquet", index=False)
    (JQ / "progress_events_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
