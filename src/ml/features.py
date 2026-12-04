"""ml-v2 特徴量と目的変数を作る(仕様: docs/experiments.md の ml-v2 節)。

出力: data/ml/wide/<名前>.npy(営業日 T × 銘柄 N、または市場共通なら T×1。float32)、data/ml/features.json(グループ表)。
実行: python3 -m src.ml.features [--only P,L,E,S,M,Y]   (約10〜15分。株価・開示を更新したら全部作り直す)
すべて t の引けまでの情報。開示は反応日(場中まで=当日、引け後=翌営業日)が t 以前のものだけ。
"""
from __future__ import annotations
import argparse, json, re, unicodedata
import numpy as np
import pandas as pd
from .common import PX, DATA, ML, WIDE, HORIZONS, MIN_HIST, wide_save

REG = {}   # name -> group


def save(name, arr, group):
    wide_save(name, arr)
    REG[name] = group


def shift(a, k):
    """行方向に k 日ずらす(k>0: 過去の値を今に)。"""
    out = np.full_like(a, np.nan, dtype=np.float64)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def roll(a, w, fn, minp=None):
    df = pd.DataFrame(a)
    r = df.rolling(w, min_periods=minp or max(2, int(w * 0.6)))
    return getattr(r, fn)().values


def base(px):
    AC, AO, BC, BO, BAD = px["AC"], px["AO"], px["BC"], px["BO"], px["BAD"]
    lr = np.log(AC / shift(AC, 1)); lr[BAD] = np.nan
    lb = np.log(BC / np.r_[np.nan, BC[:-1]])[:, None]
    hist = np.cumsum(np.isfinite(AC), axis=0)
    badc = np.cumsum(BAD, axis=0)
    bad250 = (badc - np.nan_to_num(shift(badc.astype(float), MIN_HIST + 1), nan=0.0)) > 0
    return lr, lb, hist, bad250


def sector_ids(px):
    sec = px.meta["sector33"].values
    names = sorted(pd.unique(sec))
    return np.array([names.index(s) for s in sec]), names


def group_mean(x, gid, ng, valid):
    """日ごと・グループごとの平均を各銘柄に戻す。"""
    out = np.full_like(x, np.nan, dtype=np.float64)
    xv = np.where(valid, x, np.nan)
    for g in range(ng):
        m = gid == g
        if m.any():
            with np.errstate(all="ignore"):
                out[:, m] = np.nanmean(xv[:, m], axis=1)[:, None]
    return out


# ---------------------------------------------------------------- P, L
def feats_price(px):
    AC, AO, BC, BO, TRD = px["AC"], px["AO"], px["BC"], px["BO"], px["TRD"]
    lr, lb, hist, bad250 = base(px)
    TV = px["TV"]
    tv20 = roll(TV, 20, "median", 10)
    valid = (hist >= MIN_HIST) & TRD & np.isfinite(tv20) & ~bad250
    np.save(WIDE / "_valid.npy", valid); np.save(WIDE / "_tv20.npy", tv20.astype(np.float32))
    ex = lr - lb
    cs = np.nancumsum(np.nan_to_num(ex), axis=0)
    ret = {}
    for k in [1, 5, 10, 20, 60, 120, 250]:
        r = cs - shift(cs, k)
        r[~np.isfinite(shift(AC, k))] = np.nan
        ret[k] = r
        save(f"ret{k}", r, "P")
    save("mom250_20", shift(ret[250], 20) - shift(ret[20], 20) * 0 if False else (cs - shift(cs, 250)) - ret[20], "P")
    save("mom120_20", ret[120] - ret[20], "P")
    on = np.log(AO / shift(AC, 1)) - np.log(BO / np.r_[np.nan, BC[:-1]])[:, None]
    idr = np.log(AC / AO) - np.log(BC / BO)[:, None]
    on[px["BAD"]] = np.nan; idr[px["BAD"]] = np.nan
    on0, id0 = np.nan_to_num(on), np.nan_to_num(idr)
    for k in [20, 60]:
        save(f"on{k}", roll(on0, k, "sum"), "P"); save(f"id{k}", roll(id0, k, "sum"), "P")
    save("gap_t", on, "P"); save("intr_t", idr, "P")
    save("max20", roll(lr, 20, "max"), "P"); save("min20", roll(lr, 20, "min"), "P")
    for k in [60, 250]:
        save(f"dist_hi{k}", np.log(AC / roll(AC, k, "max")), "P")
        save(f"dist_lo{k}", np.log(AC / roll(AC, k, "min")), "P")
    v20, v60 = roll(lr, 20, "std"), roll(lr, 60, "std")
    save("vol20", v20, "P"); save("vol60", v60, "P"); save("volr20_60", np.log(v20 / v60), "P")
    lbm = np.broadcast_to(lb, lr.shape).copy()
    def beta_ivol(w):
        mx, my = roll(lr, w, "mean"), roll(lbm, w, "mean")
        cov = roll(lr * lbm, w, "mean") - mx * my
        vb = roll(lbm * lbm, w, "mean") - my * my
        vx = roll(lr * lr, w, "mean") - mx * mx
        beta = cov / vb
        return beta, np.sqrt(np.maximum(vx - beta * cov, 0))
    b120, _ = beta_ivol(120); save("beta120", b120, "P")
    _, iv60 = beta_ivol(60); save("ivol60", iv60, "P")
    save("skew60", roll(lr, 60, "skew"), "P")
    save("range20", roll(np.log(px["AH"] / px["AL"]), 20, "mean", 10), "P")
    save("updays20", roll((lr > 0).astype(float) + np.where(np.isfinite(lr), 0, np.nan), 20, "mean"), "P")
    gid, names = sector_ids(px)
    sec = {}
    for k in [5, 20, 60]:
        sm = group_mean(ret[k], gid, len(names), valid)
        sec[k] = sm
        save(f"rel{k}", ret[k] - sm, "P")
        save(f"sec_mom{k}", sm, "S")
    save("sec_breadth20", group_mean((ret[20] > 0).astype(float), gid, len(names), valid), "S")
    save("sector", np.broadcast_to(gid[None, :].astype(float), lr.shape), "S")
    # L
    tv60 = roll(TV, 60, "median", 30)
    save("ltv20", np.log(tv20 + 1), "L"); save("ltv60", np.log(tv60 + 1), "L")
    save("tv5_60", np.log((roll(TV, 5, "mean", 3) + 1) / (roll(TV, 60, "mean", 30) + 1)), "L")
    save("tv20_250", np.log((roll(TV, 20, "mean", 10) + 1) / (roll(TV, 250, "mean", 120) + 1)), "L")
    sp = np.log((TV + 1) / (shift(tv20, 1) + 1))
    save("vspike", sp, "L"); save("vspike5", roll(sp, 5, "max", 3), "L")
    with np.errstate(all="ignore"):
        am = np.where(TV > 0, np.abs(lr) / TV, np.nan)
    save("amihud20", np.log(roll(am, 20, "mean", 10) * 1e8 + 1e-6), "L")
    save("zero60", roll((~TRD).astype(float), 60, "sum", 30), "L")
    save("lprice", np.log(px["RAW"]), "L")
    # M(市場共通 T×1)
    cb = np.log(BC)
    for k in [5, 20, 60]:
        save(f"mkt_ret{k}", (cb - np.r_[np.full(k, np.nan), cb[:-k]])[:, None], "M")
    save("mkt_vol20", pd.Series(lb[:, 0]).rolling(20).std().values[:, None], "M")
    ma200 = roll(AC, 200, "mean", 120)
    with np.errstate(all="ignore"):
        save("breadth200", np.nanmean(np.where(valid, (AC > ma200).astype(float), np.nan), axis=1)[:, None], "M")
        save("disp20", np.nanstd(np.where(valid, ret[20], np.nan), axis=1)[:, None], "M")
    return cs


# ---------------------------------------------------------------- 目的変数
def targets(px):
    AC, AO, BC, BO, BAD = px["AC"], px["AO"], px["BC"], px["BO"], px["BAD"]
    valid = np.load(WIDE / "_valid.npy"); tv20 = np.load(WIDE / "_tv20.npy")
    gid, names = sector_ids(px)
    badc = np.cumsum(BAD, axis=0).astype(float)
    # 規模三分位(日ごと、有効銘柄の tv20)
    tvv = np.where(valid, tv20, np.nan)
    with np.errstate(all="ignore"):
        q1, q2 = np.nanquantile(tvv, 1 / 3, axis=1)[:, None], np.nanquantile(tvv, 2 / 3, axis=1)[:, None]
    terc = (tvv > q1).astype(int) + (tvv > q2).astype(int)
    for h in HORIZONS:
        e1, eh = shift(AC, -1), shift(AC, -(1 + h))
        b1 = np.r_[BC[1:], np.nan][:, None]; bh = np.r_[BC[1 + h:], np.full(1 + h, np.nan)][:, None]
        y = eh / e1 - 1 - (bh / b1 - 1)
        badw = (shift(badc, -(1 + h)) - badc) > 0
        y[badw | ~np.isfinite(shift(badc, -(1 + h)))] = np.nan
        wide_save(f"y{h}", y)
        o1 = shift(AO, -1); bo1 = np.r_[BO[1:], np.nan][:, None]
        yo = eh / o1 - 1 - (bh / bo1 - 1); yo[~np.isfinite(y)] = np.nan
        wide_save(f"yo{h}", yo)
        # 中立版
        yv = np.where(valid, y, np.nan)
        yn = np.full_like(y, np.nan)
        for g in range(len(names)):
            m = gid == g
            with np.errstate(all="ignore"):
                secm = np.nanmean(yv[:, m], axis=1)
            sub, tsub = yv[:, m], terc[:, m]
            adj = np.repeat(secm[:, None], m.sum(), axis=1)
            for k in range(3):
                mk = (tsub == k) & np.isfinite(sub)
                cnt = mk.sum(axis=1)
                with np.errstate(all="ignore"):
                    mu = np.where(mk, sub, 0).sum(axis=1) / np.maximum(cnt, 1)
                use = (cnt >= 5)[:, None] & (tsub == k)
                adj = np.where(use, mu[:, None], adj)
            yn[:, m] = sub - adj
        wide_save(f"yn{h}", yn)
    print("targets done")


# ---------------------------------------------------------------- E
TYPES = {
    "bunbai": r"立会外分売", "po": r"公募|株式の?売出|新株式発行及び|売出しに関する|売出価格",
    "warrant": r"第三者割当|行使価額修正|新株予約権(?!.*(ストック|報酬|譲渡制限))", "split": r"株式分割|株式の分割",
    "yutai": r"株主優待", "cancel": r"自己株式の?消却", "sploss": r"特別損失|減損損失|評価損",
    "spgain": r"特別利益|売却益", "plan": r"中期経営計画|中期計画|事業計画", "holder": r"主要株主|筆頭株主",
    "tob": r"公開買付", "mkt": r"市場変更|市場区分|上場市場|指定替え|市場選択", "taishaku": r"貸借銘柄",
    "news": r"報道について|一部報道", "ceo": r"代表取締役.*異動|代表執行役.*異動|社長.*異動",
    "auditor": r"公認会計士等の異動|会計監査人の異動", "gc": r"継続企業の前提",
}
CNT_TYPES = ["rev", "divrev", "buyback", "monthly", "corr", "sploss", "warrant", "all"]


def load_events(px):
    ev = pd.read_parquet(DATA / "events.parquet", columns=[
        "pubdate", "date", "code", "company_code", "title", "session", "is_tanshin", "tanshin_kind", "is_revision",
        "is_actual_diff", "is_div_revision", "is_monthly", "is_buyback_decision", "is_buyback_status", "is_correction",
        "is_fund", "title_dir", "div_dir"])
    ev = ev[~ev["is_fund"] & ev["company_code"].str.endswith("0")]
    cidx = pd.Index(px.codes)
    ev["j"] = cidx.get_indexer(ev["code"])
    ev = ev[(ev["j"] >= 0) & (ev["date"] >= px.cal[0])].copy()
    calv = px.cal.values.astype("datetime64[ns]")
    d0 = ev["date"].values.astype("datetime64[ns]")
    i_ge = np.searchsorted(calv, d0, side="left"); i_gt = np.searchsorted(calv, d0, side="right")
    ev["R"] = np.where(ev["session"].isin(["pre", "intraday"]).values, i_ge, i_gt)   # 反応日の位置
    ev = ev[ev["R"] < px.T].copy()
    ev["title_n"] = ev["title"].map(lambda s: unicodedata.normalize("NFKC", s) if isinstance(s, str) else "")
    return ev


def last_idx_matrix(T, N, R, j):
    M = np.full((T, N), -1, dtype=np.int32)
    M[R, j] = R
    np.maximum.accumulate(M, axis=0, out=M)
    return M


def place_ffill(T, N, R, j, v):
    """(R, j) に v を置いて下方向に埋める(同じセルは後の行が勝つ)。"""
    M = np.full((T, N), np.nan, dtype=np.float32)
    M[R, j] = v
    return np.array(pd.DataFrame(M).ffill().values)


def feats_events(px, cs):
    T, N = px.T, px.N
    ev = load_events(px)
    tidx = np.arange(T)[:, None]

    def dsl(mask, name, cnt=False):
        e = ev[mask]
        M = last_idx_matrix(T, N, e["R"].values, e["j"].values)
        d = np.where(M >= 0, np.minimum(tidx - M, 500), np.nan)
        save(f"dsl_{name}", d, "E")
        if cnt:
            C = np.zeros((T, N), dtype=np.float32)
            np.add.at(C, (e["R"].values, e["j"].values), 1)
            C = np.cumsum(C, axis=0)
            save(f"cnt250_{name}", C - np.nan_to_num(shift(C, 250)), "E")
            if name == "all":
                save("cnt20_all", C - np.nan_to_num(shift(C, 20)), "E")

    tn = ev["title_n"]
    masks = {
        "tanshin": ev["is_tanshin"], "tanshin_fy": ev["is_tanshin"] & (ev["tanshin_kind"] == "fy"),
        "rev": ev["is_revision"], "rev_up": ev["is_revision"] & (ev["title_dir"] == "up"),
        "rev_down": ev["is_revision"] & (ev["title_dir"] == "down"), "divrev": ev["is_div_revision"],
        "div_up": ev["is_div_revision"] & (ev["div_dir"] == "up"), "div_down": ev["is_div_revision"] & (ev["div_dir"] == "down"),
        "buyback": ev["is_buyback_decision"], "buyback_st": ev["is_buyback_status"], "monthly": ev["is_monthly"],
        "corr": ev["is_correction"], "actdiff": ev["is_actual_diff"], "all": pd.Series(True, index=ev.index),
    }
    for k, pat in TYPES.items():
        masks[k] = tn.str.contains(pat, regex=True)
    counts = {k: int(m.sum()) for k, m in masks.items()}
    (ML / "event_type_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1))
    for k, m in masks.items():
        dsl(m.values, k, cnt=k in CNT_TYPES)

    # 決算の初日反応
    AC, AO, BC, BO, BAD = px["AC"], px["AO"], px["BC"], px["BO"], px["BAD"]
    def react(R, j):
        ok = R >= 1
        Rm = np.maximum(R - 1, 0)
        r = AC[R, j] / AC[Rm, j] - 1 - (BC[R] / BC[Rm] - 1)
        g = AO[R, j] / AC[Rm, j] - 1 - (BO[R] / BC[Rm] - 1)
        bad = BAD[R, j] | ~ok
        return np.where(bad, np.nan, r), np.where(bad, np.nan, g)

    te = ev[ev["is_tanshin"]].sort_values(["j", "R", "pubdate"]).drop_duplicates(["j", "R"], keep="last").copy()
    te["react"], te["gap"] = react(te["R"].values, te["j"].values)
    te.to_parquet(ML / "earn_events.parquet")
    g = te.groupby("j")["react"]
    te["m4"] = g.transform(lambda s: s.rolling(4, min_periods=2).mean())
    te["m8"] = g.transform(lambda s: s.rolling(8, min_periods=4).mean())
    te["s8"] = g.transform(lambda s: s.rolling(8, min_periods=4).std())
    te["p8"] = g.transform(lambda s: (s > 0).astype(float).where(s.notna()).rolling(8, min_periods=4).mean())
    R, j = te["R"].values, te["j"].values
    for col, name in [("react", "er_last"), ("gap", "er_gap"), ("m4", "er_m4"), ("m8", "er_m8"), ("s8", "er_s8"), ("p8", "er_p8")]:
        save(name, place_ffill(T, N, R, j, te[col].values.astype(np.float32)), "E")
    Mlast = last_idx_matrix(T, N, R, j)
    d = tidx - Mlast
    er = wide_arr = np.load(WIDE / "er_last.npy")
    save("er_recent", np.where((Mlast >= 0) & (d <= 60), np.nan_to_num(er), 0.0), "E")       # 対照 R3 と同じ形
    cs_at = np.where(Mlast >= 0, np.take_along_axis(cs, np.maximum(Mlast, 0), axis=0), np.nan)
    save("ret_since_er", cs - cs_at, "E")
    kind = te["tanshin_kind"].map({"fy": 0, "q1": 1, "q2": 2, "q3": 3}).astype(float).values
    save("er_kind", place_ffill(T, N, R, j, kind), "E")
    save("er_after", place_ffill(T, N, R, j, (te["session"] == "after").astype(float).values), "E")
    # 決算期末からの月数
    fm = te["title_n"].str.extract(r"(\d{4})年\s*(\d{1,2})月期")[1].astype(float).values
    FM = place_ffill(T, N, R, j, fm)
    mon = px.cal.month.values[:, None]
    save("mfe", np.where(np.isfinite(FM), (mon - FM) % 12, np.nan), "M")
    save("month", mon.astype(float), "M")
    # 次の決算予定日までの日数
    calv = px.cal.values.astype("datetime64[ns]")
    pred = np.searchsorted(calv, (px.cal[R] + pd.Timedelta(days=364)).values.astype("datetime64[ns]"), side="left")
    okp = pred < T
    NX = np.full((T, N), 10 ** 6, dtype=np.int32)
    np.minimum.at(NX, (pred[okp], j[okp]), pred[okp])
    NX = np.minimum.accumulate(NX[::-1], axis=0)[::-1]
    dte = NX - tidx
    # データ末尾より先の予定日(T 以降)も、前年の決算から計算できる
    fut = te.assign(pred=pred)[~okp]
    if len(fut):
        extra = (px.cal[fut["R"].values] + pd.Timedelta(days=364))
        bd = np.busday_count(px.cal[-1].date(), extra.values.astype("datetime64[D]"))
        nxt = pd.Series(bd + (T - 1), index=fut["j"].values).groupby(level=0).min()
        col = np.full(N, 10 ** 6); col[nxt.index.values] = nxt.values
        dte = np.minimum(dte, col[None, :] - tidx)
    save("dte", np.where((dte >= 0) & (dte <= 240), dte, np.nan), "E")
    # 修正単独・配当修正への反応
    tset = set(zip(te["j"].values, te["R"].values))
    for mask, name in [(ev["is_revision"], "rv_last"), (ev["is_div_revision"], "dv_last")]:
        e = ev[mask].drop_duplicates(["j", "R"])
        e = e[[(a, b) not in tset for a, b in zip(e["j"].values, e["R"].values)]]
        r, _ = react(e["R"].values, e["j"].values)
        save(name, place_ffill(T, N, e["R"].values, e["j"].values, r.astype(np.float32)), "E")
    print("events done", counts)


# ---------------------------------------------------------------- S, M(ドライバー)
IIP_MAP = {"鉄鋼": ["鉄鋼業"], "非鉄金属": ["非鉄金属工業"], "金属製品": ["金属製品工業"],
           "機械": ["生産用機械工業", "はん用・生産用・業務用機械工業"], "電気機器": ["電子部品・デバイス工業"],
           "輸送用機器": ["輸送機械工業"], "化学": ["化学工業"], "ガラス・土石製品": ["窯業・土石製品工業"],
           "パルプ・紙": ["パルプ・紙・紙加工品工業"], "繊維製品": ["繊維工業"], "食料品": ["食料品・たばこ工業"],
           "石油・石炭製品": ["石油・石炭製品工業"], "ゴム製品": ["ゴム製品工業"], "精密機器": ["業務用機械工業", "精密機械工業", "はん用・生産用・業務用機械工業"]}


def iip_series():
    """業種 → 月次の (生産3か月平均の前3か月比, 出荷/在庫の3か月変化)。基準年は時期で切り替える。"""
    out_p, out_s = {}, {}
    use = {"iip_2010": (0, 201712), "iip_2015": (201801, 202212), "iip_2020": (202301, 999999)}
    log = {}
    for base_name, (lo, hi) in use.items():
        d = pd.read_parquet(DATA / "drivers" / "estat_files" / "tidy" / f"{base_name}.parquet")
        d = d[d["table"].str.startswith("季調済:業種別")]
        for sec, cands in IIP_MAP.items():
            nm = next((c for c in cands if (d["name"] == c).any()), None)
            log[f"{base_name}:{sec}"] = nm
            if nm is None:
                continue
            x = d[d["name"] == nm].pivot_table(index="ym", columns="measure", values="value", aggfunc="first").sort_index()
            x.index = pd.PeriodIndex([f"{int(v) // 100}-{int(v) % 100:02d}" for v in x.index], freq="M")
            x = x.asfreq("M")
            p3 = np.log(x["生産"].rolling(3).mean()); f1 = p3 - p3.shift(3)
            if "出荷" in x and "在庫" in x:
                si = np.log(x["出荷"] / x["在庫"]); f2 = si.rolling(3).mean() - si.rolling(3).mean().shift(3)
            else:
                f2 = f1 * np.nan
            ym = x.index.year * 100 + x.index.month
            m = (ym >= lo) & (ym <= hi)
            out_p.setdefault(sec, []).append(f1[m]); out_s.setdefault(sec, []).append(f2[m])
    (ML / "iip_map_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    P = pd.DataFrame({k: pd.concat(v) for k, v in out_p.items()}); S = pd.DataFrame({k: pd.concat(v) for k, v in out_s.items()})
    return P[~P.index.duplicated()].sort_index(), S[~S.index.duplicated()].sort_index()


def feats_drivers(px):
    from src.research.pre_earnings_drivers import driver_matrix, quarter_change, trade_scores, TRADE_MAP, DRIVERS
    T, N = px.T, px.N
    ext, D, off = driver_matrix(px.cal)
    Q, sd = quarter_change(D)
    Qv = Q.values[off:]
    # M: 20日変化
    for i, s in enumerate(DRIVERS):
        x = D[s]
        ch = (x - x.shift(20)) if s == "^TNX" else np.log(x / x.shift(20))
        save(f"drv20_{i:02d}", ch.values[off:][:, None], "M")
    vix = pd.read_csv(DATA / "drivers" / "market" / "daily" / "^VIX.csv", parse_dates=["date"]).set_index("date")["close"]
    vix.index = vix.index + pd.Timedelta(days=1)
    vix = vix[~vix.index.duplicated()].dropna()
    save("vix", vix.reindex(vix.index.union(px.cal)).ffill().reindex(px.cal).values[:, None], "M")
    (ML / "driver_names.json").write_text(json.dumps(DRIVERS))
    # S2a 日次版
    gid, names = sector_ids(px)
    te = pd.read_parquet(ML / "earn_events.parquet")
    te = te[np.isfinite(te["react"]) & (te["R"] >= 7)]
    X = Qv[te["R"].values - 7]
    ok = np.isfinite(X).all(axis=1)
    te, X = te[ok], X[ok]
    sec_e = gid[te["j"].values]; Rv = te["R"].values; yv = te["react"].values
    k = X.shape[1]; lam = 1000.0
    pen = np.eye(k + 1); pen[0, 0] = 0
    S2 = np.full((T, len(names)), np.nan)
    grid = np.arange(250, T, 21)
    for g in range(len(names)):
        m = sec_e == g
        o = np.argsort(Rv[m]); Rg, Zg, yg = Rv[m][o], np.hstack([np.ones((m.sum(), 1)), X[m][o]]), yv[m][o]
        A = np.zeros((k + 1, k + 1)); b = np.zeros(k + 1); p = 0
        for t0 in grid:
            p1 = np.searchsorted(Rg, t0, side="left")       # R < t0
            if p1 > p:
                A += Zg[p:p1].T @ Zg[p:p1]; b += Zg[p:p1].T @ yg[p:p1]; p = p1
            if p >= 200:
                beta = np.linalg.solve(A + lam * pen, b)
                S2[t0:t0 + 21, g] = Qv[t0:t0 + 21] @ beta[1:]
    save("s2a", S2[:, gid], "S")
    # 貿易統計・鉱工業指数(月 M の営業日に使えるのは M−2 月分)
    a, bb = trade_scores(px.cal)
    mm = pd.PeriodIndex(px.cal, freq="M") - 2
    secn = px.meta["sector33"].values
    s3a = np.full((T, N), np.nan); s3b = np.full((T, N), np.nan)
    for s, gc in TRADE_MAP.items():
        m = secn == s
        s3a[:, m] = a[gc].reindex(mm).values[:, None]; s3b[:, m] = bb[gc].reindex(mm).values[:, None]
    save("trade_yoy", s3a, "S"); save("trade_acc", s3b, "S")
    P, S = iip_series()
    i1 = np.full((T, N), np.nan); i2 = np.full((T, N), np.nan)
    for s in P.columns:
        m = secn == s
        i1[:, m] = P[s].reindex(mm).values[:, None]; i2[:, m] = S[s].reindex(mm).values[:, None]
    save("iip_prod", i1, "S"); save("iip_si", i2, "S")
    print("drivers done")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="P,E,S,Y")
    a = ap.parse_args(); only = set(a.only.split(","))
    WIDE.mkdir(parents=True, exist_ok=True)
    px = PX()
    regf = ML / "features.json"
    if regf.exists():
        REG.update(json.loads(regf.read_text()))
    cs = None
    if "P" in only:
        cs = feats_price(px); print("price done", flush=True)
    if "Y" in only:
        targets(px)
    if "E" in only:
        if cs is None:
            lr, lb, _, _ = base(px); cs = np.nancumsum(np.nan_to_num(lr - lb), axis=0)
        feats_events(px, cs)
    if "S" in only:
        feats_drivers(px)
    regf.write_text(json.dumps(REG, ensure_ascii=False, indent=1))
    print("features", len(REG), pd.Series(REG).value_counts().to_dict())


if __name__ == "__main__":
    main()
