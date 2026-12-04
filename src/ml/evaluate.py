"""ml-v2 評価: 順位相関、分位別リターン、売買の模擬。仕様: docs/experiments.md の ml-v2 節。

  python3 -m src.ml.evaluate --stage tune      # 調整期間(テスト年 2016〜2021)だけ。保有規則を選んで data/ml/strategy.json に固定
  python3 -m src.ml.evaluate --stage confirm   # 〜2024年
  python3 -m src.ml.evaluate --stage holdout   # 〜2026年(最終。1回だけ)
出力: reports/ml-v2.tables.<stage>.md と data/ml/results_<stage>.json。
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from .common import (PX, ML, WIDE, PRED, HORIZONS, COST_BINS, COST_VALS, LIQ_LABELS, ROOT, wide_load, week_ends,
                     month_ends, limit_width)

STAGE_END = {"tune": 2021, "confirm": 2024, "holdout": 2026}
PERIODS = {"調整 2016〜2021": (2016, 2021), "確認 2022〜2024": (2022, 2024), "最終 2025〜2026": (2025, 2026)}
RULES = {"R1 60日モメンタム": ("ret60", 1), "R2 5日リバーサル": ("ret5", -1), "R3 決算ドリフト": ("er_recent", 1),
         "R4 低ボラ(後付け)": ("ivol60", -1)}


def pct(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.{nd}f}%"


def num(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def nw_t(x, lag):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    n = len(x)
    if n < 8:
        return np.nan
    e = x - x.mean()
    v = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(max(v, 1e-18) / n)


class Env:
    def __init__(self, end_year, start_year=2016):
        px = PX(); self.px = px
        self.cal, self.T, self.N = px.cal, px.T, px.N
        self.year = self.cal.year.values
        self.end = int(np.searchsorted(self.year, end_year, side="right"))      # 評価に使う最後の日の次
        self.start = int(np.searchsorted(self.year, start_year, side="left"))
        AC, AO, BC, BO, RAW, TRD, BAD = px["AC"], px["AO"], px["BC"], px["BO"], px["RAW"], px["TRD"], px["BAD"]
        prev = np.vstack([np.full((1, self.N), np.nan), AC[:-1]])
        f32 = lambda a: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        rcc = AC / prev - 1; rcc[BAD] = 0
        ron = AO / prev - 1; ron[BAD] = 0
        rid = AC / AO - 1; rid[BAD] = 0
        self.rcc, self.ron, self.rid = f32(rcc), f32(ron), f32(rid)
        rprev = np.vstack([np.full((1, self.N), np.nan), RAW[:-1]])
        w = limit_width(rprev)
        ropen = RAW * AO / AC
        self.LU = RAW >= rprev + w * 0.999; self.LD = RAW <= rprev - w * 0.999
        self.LUo = ropen >= rprev + w * 0.999; self.LDo = ropen <= rprev - w * 0.999
        self.TRD = TRD; self.RAW = RAW.astype(np.float32)
        self.rb = np.r_[0.0, BC[1:] / BC[:-1] - 1]
        self.rb_on = np.r_[0.0, BO[1:] / BC[:-1] - 1]
        self.valid = np.load(WIDE / "_valid.npy"); self.tv20 = np.load(WIDE / "_tv20.npy")
        self.band = np.digitize(np.nan_to_num(self.tv20), COST_BINS)            # 0: <1億, 1: 1〜10億, 2: 10億以上
        self.cost = COST_VALS[self.band].astype(np.float32)
        self.we = week_ends(self.cal); self.me = month_ends(self.cal)
        self.hist750 = np.cumsum(np.isfinite(AC), axis=0) >= 750
        px.drop("AC", "AO", "AH", "AL", "TV", "VOL")
        self.Y = {}

    def y(self, name):
        if name not in self.Y:
            self.Y[name] = np.load(WIDE / f"{name}.npy")
        return self.Y[name]

    def universe(self, u):
        v = self.valid
        return {"全銘柄": v, "10億円以上": v & (self.band == 2), "1〜10億円": v & (self.band == 1), "1億円未満": v & (self.band == 0)}[u]

    def scores(self, run, model, h):
        S = np.full((self.T, self.N), np.nan, dtype=np.float32)
        for Y in range(2016, self.year[self.end - 1] + 1):
            f = PRED / run / f"{model}_h{h}_{Y}.npy"
            if f.exists():
                days = np.load(PRED / run / f"days_{Y}.npy")
                S[days] = np.load(f)
        S[self.end:] = np.nan
        return S

    def rule(self, name):
        f, sgn = RULES[name]
        S = np.load(WIDE / f"{f}.npy") * sgn
        S[~self.valid] = np.nan; S[self.end:] = np.nan
        return S


def rank_rows(A):
    """行ごとの順位(欠損は欠損)。"""
    return pd.DataFrame(A).rank(axis=1).values


def ic_series(env, S, yname, dates, U):
    y = env.y(yname)[dates]; s = np.where(U[dates], S[dates], np.nan)
    ok = np.isfinite(y) & np.isfinite(s)
    s, y = np.where(ok, s, np.nan), np.where(ok, y, np.nan)
    rs, ry = rank_rows(s), rank_rows(y)
    n = ok.sum(axis=1)
    rs = rs - np.nanmean(rs, axis=1, keepdims=True); ry = ry - np.nanmean(ry, axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        ic = np.nansum(rs * ry, axis=1) / np.sqrt(np.nansum(rs ** 2, axis=1) * np.nansum(ry ** 2, axis=1))
    ic[n < 30] = np.nan
    return pd.Series(ic, index=dates)


def decile_series(env, S, yname, dates, U, nq=10):
    """日ごとの分位別平均(dates × nq)とユニバース平均。"""
    y = env.y(yname)[dates]; s = np.where(U[dates], S[dates], np.nan)
    ok = np.isfinite(y) & np.isfinite(s)
    s = np.where(ok, s, np.nan)
    r = pd.DataFrame(s).rank(axis=1, pct=True).values
    q = np.minimum(np.floor(r * nq), nq - 1)
    out = np.full((len(dates), nq), np.nan)
    for k in range(nq):
        m = q == k
        with np.errstate(all="ignore"):
            out[:, k] = np.where(m, y, 0).sum(axis=1) / np.maximum(m.sum(axis=1), 1)
        out[m.sum(axis=1) < 3, k] = np.nan
    with np.errstate(all="ignore"):
        um = np.nanmean(np.where(ok, y, np.nan), axis=1)
    return out, um


def simulate(env, S, U, dec, mode="buffer", top=0.10, exit_=0.30, K=None, exec_="close", elig=None, start=None, end=None):
    """ロングのみの模擬。dec: 判断日の位置(t)。約定は t+1。戻り値: 日次の DataFrame。"""
    start = env.start if start is None else start; end = env.end if end is None else end
    decset = np.zeros(env.T + 1, dtype=bool); decset[np.asarray(dec) + 1] = True
    N = env.N
    w = np.zeros(N)
    rec = []
    for d in range(start, end):
        cost = 0.0; to = 0.0
        trade = decset[d]
        if trade and exec_ == "open":
            r1 = float(w @ env.ron[d]); w = w * (1 + env.ron[d]) / (1 + r1)
        else:
            r1 = float(w @ env.rcc[d]); w = w * (1 + env.rcc[d]) / (1 + r1)
        if trade:
            t = d - 1
            s = S[t]; u = U[t] & np.isfinite(s)
            if elig is not None:
                ue = u & elig[t]
            else:
                ue = u
            nu = int(u.sum())
            if nu >= 20:
                rk = np.full(N, np.inf); order = np.argsort(-np.where(u, s, -np.inf)); rk[order[:nu]] = np.arange(nu)
                held = w > 1e-9
                if K:
                    cand = order[:nu][ue[order[:nu]]]
                    topset = np.zeros(N, dtype=bool); topset[cand[:K]] = True
                    keep_lim = rk[cand[min(3 * K, len(cand)) - 1]] if len(cand) else -1
                    stay = held & u & (rk <= keep_lim)
                else:
                    topset = rk < np.ceil(top * nu)
                    stay = held & u & (rk < exit_ * nu)
                target = topset | stay if mode == "buffer" else topset
                if exec_ == "open":
                    can_buy = env.TRD[d] & ~env.LUo[d]; can_sell = env.TRD[d] & ~env.LDo[d]
                else:
                    can_buy = env.TRD[d] & ~env.LU[d]; can_sell = env.TRD[d] & ~env.LD[d]
                stuck = held & ~target & ~can_sell
                tf = target & (held | can_buy)
                if K and mode == "buffer" and tf.sum() > K:      # K銘柄を超えたら順位の悪い新規から外す
                    extra = int(tf.sum() - K); newc = np.where(tf & ~held)[0]
                    drop = newc[np.argsort(-rk[newc])][:extra]; tf[drop] = False
                n = int(tf.sum())
                wn = np.where(stuck, w, 0.0)
                if n > 0:
                    per = (1 - wn.sum()) / (max(n, K) if K else n)
                    wn = np.where(tf, per, wn)
                dw = np.abs(wn - w)
                cost = float(dw @ env.cost[t]); to = float(dw.sum() / 2)
                w = wn
        if trade and exec_ == "open":
            r2 = float(w @ env.rid[d]); w = w * (1 + env.rid[d]) / (1 + r2)
            gross = (1 + r1) * (1 + r2) - 1
        else:
            gross = r1
        rec.append((d, gross, cost, to, int((w > 1e-9).sum()), float(w.sum())))
    df = pd.DataFrame(rec, columns=["d", "gross", "cost", "to", "n", "inv"])
    df["net"] = (1 + df["gross"]) * (1 - df["cost"]) - 1
    df["rb"] = env.rb[df["d"].values]
    df["date"] = env.cal[df["d"].values]
    return df


def ew_universe(env, U, start, end):
    """ユニバース等ウェイト(毎日入れ替え、コストなし)の日次リターン。"""
    out = np.zeros(end - start)
    for i, d in enumerate(range(start, end)):
        m = U[d - 1]
        out[i] = env.rcc[d][m].mean() if m.any() else 0.0
    return out


def perf(df, y0, y1, col="net"):
    m = (df["date"].dt.year >= y0) & (df["date"].dt.year <= y1)
    x = df[m]
    if len(x) < 20:
        return None
    ex = x[col] - x["rb"]
    wk = ex.groupby([x["date"].dt.isocalendar().year, x["date"].dt.isocalendar().week]).sum()
    cum = ex.cumsum()
    return dict(ann=float(ex.mean() * 245), t=float(wk.mean() / wk.std(ddof=1) * np.sqrt(len(wk))), n_weeks=int(len(wk)),
                ann_gross=float((x["gross"] - x["rb"]).mean() * 245), to=float(x["to"].mean() * 245),
                mdd=float((cum - cum.cummax()).min()), n=float(x["n"].mean()), inv=float(x["inv"].mean()),
                vol=float(ex.std() * np.sqrt(245)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=list(STAGE_END))
    ap.add_argument("--run", default="B"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    end_year = STAGE_END[a.stage]
    env = Env(end_year)
    periods = {k: v for k, v in PERIODS.items() if v[0] <= end_year}
    run = a.run
    out = []; res = {}
    W = out.append
    W(f"# ml-v2 集計表(段階 {run}、{a.stage}: 〜{end_year}年)\n")
    W("自動生成(`python3 -m src.ml.evaluate`)。IC = 予測と目的変数の日ごとのスピアマン相関の週平均(各週の最終営業日 t、約定 t+1 引け)。t値は Newey-West(ラグ = h/5 週)。\n")
    we = env.we[(env.we >= env.start) & (env.we < env.end)]
    models = {}
    for h in HORIZONS:
        models[f"LightGBM {h}日"] = env.scores(run, "lgb", h)
        if (PRED / run / f"ridge_h{h}_2016.npy").exists() or (PRED / run / f"ridge_h{h}_2020.npy").exists():
            models[f"リッジ {h}日"] = env.scores(run, "ridge", h)
    for r in RULES:
        models[r] = env.rule(r)
    Uall = env.universe("全銘柄")
    have = np.isfinite(models["LightGBM 20日"])
    first_year = int(env.year[np.where(have.any(axis=1))[0][0]])
    periods = {k: (max(v[0], first_year), v[1]) for k, v in periods.items() if v[1] >= first_year}

    def psel(dates, p):
        y0, y1 = periods[p]; yy = env.year[dates]
        return dates[(yy >= y0) & (yy <= y1)]

    # 1. IC
    W("## 1. 順位相関(IC)\n")
    ics = {}
    for h in HORIZONS:
        W(f"### 目的変数 {h}日(業種・規模中立 yn / TOPIX超過 y)、全銘柄\n")
        W("| モデル | " + " | ".join(f"{p} IC(yn) (t) / IC(y) / 週数" for p in periods) + " |"); W("|---|" + "---|" * len(periods))
        for mname, S in models.items():
            if mname.startswith(("LightGBM", "リッジ")) and not mname.endswith(f" {h}日"):
                continue
            s_n = ic_series(env, S, f"yn{h}", we, Uall); s_y = ic_series(env, S, f"y{h}", we, Uall)
            ics[(mname, h)] = s_n
            cells = []
            for p in periods:
                dd = psel(we, p)
                x = s_n.reindex(dd)
                cells.append(f"{num(x.mean(), 4)} ({num(nw_t(x.values, max(1, h // 5)), 1)}) / {num(s_y.reindex(dd).mean(), 4)} / {int(x.notna().sum())}")
                res[f"ic|{mname}|{h}|{p}"] = [float(x.mean()), float(nw_t(x.values, max(1, h // 5)))]
            W(f"| {mname} | " + " | ".join(cells) + " |")
        W("")
    W("### 年別 IC(yn、20日、全銘柄)\n")
    yrs = sorted(set(env.year[we]))
    yrs = [y for y in yrs if y >= first_year]
    names20 = [m for m in models if m.endswith(" 20日") or m in RULES]
    W("| モデル | " + " | ".join(str(y) for y in yrs) + " |"); W("|---|" + "---|" * len(yrs))
    for m in names20:
        s = ics[(m, 20)]
        W(f"| {m} | " + " | ".join(num(s[env.year[s.index] == y].mean(), 3) for y in yrs) + " |")
    W("\n### 流動性帯別 IC(yn、20日。帯の中だけで順位を付け直す)\n")
    W("| モデル | 帯 | " + " | ".join(periods) + " |"); W("|---|---|" + "---|" * len(periods))
    for m in names20:
        for u in ["10億円以上", "1〜10億円", "1億円未満"]:
            s = ic_series(env, models[m], "yn20", we, env.universe(u))
            W(f"| {m} | {u} | " + " | ".join(f"{num(s.reindex(psel(we, p)).mean(), 4)} ({num(nw_t(s.reindex(psel(we, p)).values, 4), 1)})" for p in periods) + " |")
    W("\n### LightGBM − 対照 の IC の差(同じ週どうし、yn)\n")
    W("| ホライズン | 対照 | " + " | ".join(periods) + " |"); W("|---|---|" + "---|" * len(periods))
    for h in HORIZONS:
        for m in [x for x in models if not x.startswith("LightGBM")]:
            if (m, h) not in ics:
                continue
            dser = ics[(f"LightGBM {h}日", h)] - ics[(m, h)]
            W(f"| {h}日 | {m} | " + " | ".join(f"{num(dser.reindex(psel(we, p)).mean(), 4)} ({num(nw_t(dser.reindex(psel(we, p)).values, max(1, h // 5)), 1)})" for p in periods) + " |")
            for p in periods:
                res[f"icdiff|{m}|{h}|{p}"] = [float(dser.reindex(psel(we, p)).mean()), float(nw_t(dser.reindex(psel(we, p)).values, max(1, h // 5)))]

    # 2. 分位別
    W("\n## 2. スコア十分位別の超過リターン(各週の最終営業日 t、t+1 引け → h 日後、対TOPIX、コスト前)\n")
    for h in HORIZONS:
        S = models[f"LightGBM {h}日"]
        for u in ["全銘柄", "10億円以上"]:
            dq, um = decile_series(env, S, f"y{h}", we, env.universe(u))
            W(f"### LightGBM {h}日、{u}\n")
            W("| 期間 | " + " | ".join(f"D{k + 1}" for k in range(10)) + " | ユニバース平均 | D10−平均 (t) | D10−D1 (t) |"); W("|---|" + "---|" * 13)
            for p in periods:
                sel = np.isin(we, psel(we, p))
                top_ex = dq[sel, 9] - um[sel]; ls = dq[sel, 9] - dq[sel, 0]
                W(f"| {p} | " + " | ".join(pct(np.nanmean(dq[sel, k])) for k in range(10)) + f" | {pct(np.nanmean(um[sel]))} | {pct(np.nanmean(top_ex))} ({num(nw_t(top_ex, max(1, h // 5)), 1)}) | {pct(np.nanmean(ls))} ({num(nw_t(ls, max(1, h // 5)), 1)}) |")
                res[f"dec|{h}|{u}|{p}"] = dict(d10=float(np.nanmean(dq[sel, 9])), d1=float(np.nanmean(dq[sel, 0])), um=float(np.nanmean(um[sel])),
                                               top_ex=[float(np.nanmean(top_ex)), float(nw_t(top_ex, max(1, h // 5)))], ls=[float(np.nanmean(ls)), float(nw_t(ls, max(1, h // 5)))])
            W("")
    W("### 上位10%の平均(20日、対TOPIX、コスト前)と ユニバース平均との差: モデル別\n")
    W("| モデル | ユニバース | " + " | ".join(f"{p} D10 / D10−平均 (t)" for p in periods) + " |"); W("|---|---|" + "---|" * len(periods))
    for m in names20:
        for u in ["全銘柄", "10億円以上"]:
            dq, um = decile_series(env, models[m], "y20", we, env.universe(u))
            cells = []
            for p in periods:
                sel = np.isin(we, psel(we, p)); te = dq[sel, 9] - um[sel]
                cells.append(f"{pct(np.nanmean(dq[sel, 9]))} / {pct(np.nanmean(te))} ({num(nw_t(te, 4), 1)})")
            W(f"| {m} | {u} | " + " | ".join(cells) + " |")
    W("\n### 寄りで買う場合との比較(LightGBM 20日、上位10%、全銘柄)\n")
    W("| 期間 | t+1 引け買い | t+1 寄り買い |"); W("|---|---|---|")
    dq_c, _ = decile_series(env, models["LightGBM 20日"], "y20", we, Uall); dq_o, _ = decile_series(env, models["LightGBM 20日"], "yo20", we, Uall)
    for p in periods:
        sel = np.isin(we, psel(we, p))
        W(f"| {p} | {pct(np.nanmean(dq_c[sel, 9]))} | {pct(np.nanmean(dq_o[sel, 9]))} |")

    # 3. 売買の模擬
    W("\n## 3. 売買の模擬(ロングのみ、対TOPIX、週次、t+1 引け約定)\n")
    sf = ML / "strategy.json"
    U10 = env.universe("10億円以上")
    sims = {}

    def sim(mname, u, mode, dec="week", exec_="close", **kw):
        key = (mname, u, mode, dec, exec_, json.dumps(kw, sort_keys=True, default=str))
        if key not in sims:
            dd = {"week": we, "day": np.arange(env.start, env.end - 1), "month": env.me[(env.me >= env.start) & (env.me < env.end)]}[dec]
            dd = dd[dd + 1 < env.end]
            sims[key] = simulate(env, models[mname], env.universe(u), dd, mode=mode, exec_=exec_, **kw)
        return sims[key]

    tune_p = list(PERIODS)[0]
    if a.stage == "tune" and not sf.exists():
        W("### 保有規則の選択(調整期間、10億円以上、コスト控除後の年率超過)\n")
        W("| スコア | 規則 | 年率超過(控除後) | (控除前) | t | 回転率/年 | 最大DD |"); W("|---|---|---|---|---|---|---|")
        cands = []
        for h in HORIZONS:
            for mode in ["plain", "buffer"]:
                p = perf(sim(f"LightGBM {h}日", "10億円以上", mode), *PERIODS[tune_p])
                cands.append((p["ann"], h, mode))
                W(f"| LightGBM {h}日 | {'毎回入れ替え(上位10%)' if mode == 'plain' else 'バッファ(10%で買い、30%外で売り)'} | {pct(p['ann'])} | {pct(p['ann_gross'])} | {num(p['t'], 1)} | {num(p['to'], 1)} | {pct(p['mdd'], 1)} |")
        best = max(cands)
        sf.write_text(json.dumps(dict(h=best[1], mode=best[2], table=[list(c) for c in cands]), indent=1))
        W("")
    strat = json.loads(sf.read_text())
    H, MODE = strat["h"], strat["mode"]
    main_m = f"LightGBM {H}日"
    W(f"**主戦略(調整期間で固定)**: スコア = LightGBM {H}日、規則 = {'バッファ(上位10%で買い、上位30%から外れたら売り)' if MODE == 'buffer' else '上位10%を毎回入れ替え'}、週次、t+1 引け。\n")

    def prow(label, df, base=None):
        cells = []
        for p in periods:
            r = perf(df, *periods[p])
            if r is None:
                cells.append("—"); continue
            cells.append(f"{pct(r['ann'])} ({num(r['t'], 1)}) / 前 {pct(r['ann_gross'])} / 回転 {num(r['to'], 1)} / DD {pct(r['mdd'], 0)} / {r['n']:.0f}銘柄")
            res[f"pf|{label}|{p}"] = r
        W(f"| {label} | " + " | ".join(cells) + " |")

    hdr = "| | " + " | ".join(f"{p}: 年率超過・控除後 (週次t) / 控除前 / 回転率(年) / 最大DD / 平均保有数" for p in periods) + " |"
    W("### 主戦略: ユニバース別\n"); W(hdr); W("|---|" + "---|" * len(periods))
    for u in ["10億円以上", "全銘柄", "1〜10億円", "1億円未満"]:
        prow(f"{main_m}・{u}", sim(main_m, u, MODE))
    W("\n### ユニバース等ウェイト(毎日入れ替え・コストなし)の対TOPIX年率超過 = 生存バイアスと小型株効果を含む物差し\n")
    W("| ユニバース | " + " | ".join(periods) + " |"); W("|---|" + "---|" * len(periods))
    ew = {}
    for u in ["10億円以上", "全銘柄", "1〜10億円", "1億円未満"]:
        e = ew_universe(env, env.universe(u), env.start, env.end)
        ew[u] = pd.Series(e - env.rb[env.start:env.end], index=env.cal[env.start:env.end])
        W(f"| {u} | " + " | ".join(pct(ew[u][(ew[u].index.year >= periods[p][0]) & (ew[u].index.year <= periods[p][1])].mean() * 245) for p in periods) + " |")
        for p in periods:
            res[f"ew|{u}|{p}"] = float(ew[u][(ew[u].index.year >= periods[p][0]) & (ew[u].index.year <= periods[p][1])].mean() * 245)
    W("\n### モデル別(同じ規則。対照のリッジは同じホライズン)\n"); W(hdr); W("|---|" + "---|" * len(periods))
    cmp_models = [main_m] + ([f"リッジ {H}日"] if f"リッジ {H}日" in models else []) + list(RULES)
    for u in ["10億円以上", "全銘柄"]:
        for m in cmp_models:
            prow(f"{m}・{u}", sim(m, u, MODE))
    W("\n### 主戦略 − 対照(週次の控除後リターンの差、年率)\n")
    W("| 対照 | ユニバース | " + " | ".join(periods) + " |"); W("|---|---|" + "---|" * len(periods))
    for u in ["10億円以上", "全銘柄"]:
        a0 = sim(main_m, u, MODE)
        for m in cmp_models[1:] + ["ユニバース等ウェイト"]:
            if m == "ユニバース等ウェイト":
                dx = (a0["net"] - a0["rb"]).values - ew[u].values
            else:
                dx = (a0["net"] - sim(m, u, MODE)["net"]).values
            dxs = pd.Series(dx, index=a0["date"])
            cells = []
            for p in periods:
                x = dxs[(dxs.index.year >= periods[p][0]) & (dxs.index.year <= periods[p][1])]
                wk = x.groupby([x.index.isocalendar().year, x.index.isocalendar().week]).sum()
                tt = wk.mean() / wk.std(ddof=1) * np.sqrt(len(wk))
                cells.append(f"{pct(x.mean() * 245)} ({num(tt, 1)})")
                res[f"pfdiff|{m}|{u}|{p}"] = [float(x.mean() * 245), float(tt)]
            W(f"| {m} | {u} | " + " | ".join(cells) + " |")
    W("\n### 年別(主戦略、控除後の対TOPIX超過 / 同じユニバースの等ウェイトとの差)\n")
    W("| ユニバース | " + " | ".join(str(y) for y in yrs) + " |"); W("|---|" + "---|" * len(yrs))
    for u in ["10億円以上", "全銘柄"]:
        df = sim(main_m, u, MODE); ex = pd.Series((df["net"] - df["rb"]).values, index=df["date"])
        W(f"| {u} | " + " | ".join(f"{pct(ex[ex.index.year == y].sum(), 1)} / {pct((ex - ew[u])[ex.index.year == y].sum(), 1)}" for y in yrs) + " |")
        res[f"year|{u}"] = {int(y): [float(ex[ex.index.year == y].sum()), float((ex - ew[u])[ex.index.year == y].sum())] for y in yrs}
    for m in ["R1 60日モメンタム", "R4 低ボラ(後付け)"]:
        df = sim(m, "10億円以上", MODE); ex = pd.Series((df["net"] - df["rb"]).values, index=df["date"])
        W(f"| (参考){m}・10億円以上 | " + " | ".join(pct(ex[ex.index.year == y].sum(), 1) for y in yrs) + " |")
    W("\n### 判断の頻度・約定・規則を変えた場合(10億円以上 / 全銘柄)\n"); W(hdr); W("|---|" + "---|" * len(periods))
    for u in ["10億円以上", "全銘柄"]:
        prow(f"週次・寄り約定・{u}", sim(main_m, u, MODE, exec_="open"))
        prow(f"週次・{'毎回入れ替え' if MODE == 'buffer' else 'バッファ'}・{u}", sim(main_m, u, "plain" if MODE == "buffer" else "buffer"))
        prow(f"毎日・LightGBM 5日・{u}", sim("LightGBM 5日", u, MODE, dec="day"))
        prow(f"毎日・{main_m}・{u}", sim(main_m, u, MODE, dec="day"))
        prow(f"毎月・LightGBM 60日・{u}", sim("LightGBM 60日", u, MODE, dec="month"))
        prow(f"毎月・{main_m}・{u}", sim(main_m, u, MODE, dec="month"))
    W("\n### 資金別の想定(全銘柄から、買える銘柄だけ。tv20 の1% ≥ 1銘柄の金額、100株の金額 ≤ 1銘柄の金額)\n"); W(hdr); W("|---|" + "---|" * len(periods))
    for cap, K in [(1e6, 10), (1e7, 20), (1e8, 50)]:
        per = cap / K
        elig = (env.tv20 * 0.01 >= per) & (env.RAW * 100 <= per)
        prow(f"資金 {cap / 1e4:,.0f}万円・{K}銘柄", sim(main_m, "全銘柄", MODE, K=K, elig=elig))
        res[f"elig|{cap:.0f}"] = float(np.where(env.valid, elig, False)[env.start:env.end].sum(axis=1).mean())
    W("\n買える銘柄数の平均: " + "、".join(f"{c / 1e4:,.0f}万円 {res[f'elig|{c:.0f}']:.0f}" for c in [1e6, 1e7, 1e8]) + "。\n")
    W("### 上場からの年数の感度(評価対象を「株価が750営業日以上ある銘柄」に絞る。学習は同じモデル)\n"); W(hdr); W("|---|" + "---|" * len(periods))
    ddw = we[we + 1 < env.end]
    for u in ["10億円以上", "全銘柄"]:
        prow(f"750日以上・{main_m}・{u}", simulate(env, models[main_m], env.universe(u) & env.hist750, ddw, mode=MODE))
    s750 = ic_series(env, models["LightGBM 20日"], "yn20", we, Uall & env.hist750)
    W("\nIC(yn、20日、750日以上の銘柄のみ): " + "、".join(f"{p} {num(s750.reindex(psel(we, p)).mean(), 4)} ({num(nw_t(s750.reindex(psel(we, p)).values, 4), 1)})" for p in periods) + "\n")
    (ROOT / "reports" / f"ml-v2.tables.{a.stage}{a.tag}.md").write_text("\n".join(out))
    (ML / f"results_{a.stage}{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print("written", a.stage)


if __name__ == "__main__":
    main()
