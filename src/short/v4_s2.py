"""short-v4: 権利付最終日の1営業日前の引けで売り建玉を買い戻す規則(c1)。仕様: docs/experiments.md の short-v4 節。

  python3 -m src.short.v4_s2            # 計算 → data/short/v4/runs/<モデル>_<版>_<fb|fb_c1|fbL>.{daily,trades,side,cov}.parquet
  python3 -m src.short.v4_s2 --report   # 集計 → reports/short-v4.tables.md、data/short/v4/summary.json

fb は short-v3 と同じ売買(売り側の日次の内訳を取るために流し直す。日次リターンが short-v3 の出力と一致することを確かめる)。
fb_c1 = fb + 規則 c1。fbL = 点検用(新規売り停止を1日ずらす: 約定日 d の判断に申込日 d−1 の表を使う)。
lib.py・v3_s2.py は書き換えない(v3_s2.FeeBook を継承)。日証金の表は data/short/jsf/(git 管理外)。
"""
from __future__ import annotations
import copy, json, sys
import numpy as np
import pandas as pd
from . import lib
from .lib import run_model
from .panel import SH, ROOT
from .exdiv import future_days
from .v2_s2 import scores, START
from .v3_s2 import FeeBook, setup, JSF, RUNS as V3RUNS, MODELS, VAR
from .report import stats, pct

V4 = SH / "v4"; RUNS = V4 / "runs"
WIN = {"A 2023-04〜2024": ("2023-04-03", "2024-12-31"), "B 2025〜2026": ("2025-01-01", "2026-12-31"), "A+B 通し": ("2023-04-03", "2026-12-31")}
GATE = {"確認 2022〜2024": ("2022-01-01", "2024-12-31"), "最終 2025〜2026": ("2025-01-01", "2026-12-31"), "2022〜2026 通し": ("2022-01-01", "2026-12-31")}
VERS = {"fb": "fb(short-v3)", "fb_c1": "**fb_c1(規則あり)**"}


def cum_mats(env):
    """COVER[d] = d が権利付最終日の1営業日前(d−1 の申込分の表の基準日から計算)。BLOCK[d] = d が cum−1 か cum(同じく d−1 の表から)。
    PEX[d] = COVER が立つ建玉の権利落ち日の位置。どれも申込日 d−1 の行だけから作る(先読みなし)。"""
    j = pd.read_parquet(JSF / "jsf_daily.parquet", columns=["date", "code", "market", "record_date"])
    j = j[j["market"] == "東証"]
    ti = env.cal.get_indexer(j["date"]); ci = pd.Index(env.codes).get_indexer(j["code"] + "0")
    rec = pd.to_datetime(j["record_date"], format="%Y%m%d", errors="coerce").values
    ok = (ti >= 0) & (ci >= 0) & ~np.isnat(rec)
    ti, ci, rec = ti[ok], ci[ok], rec[ok]
    calx = env.cal.append(future_days(env.cal)[:300]).values
    p = np.searchsorted(calx, rec, side="right") - 1 - 2          # 権利付最終日の位置
    T, N = env.T, env.N
    COVER = np.zeros((T, N), bool); BLOCK = np.zeros((T, N), bool); PEX = np.zeros((T, N), np.int32)
    a = (p == ti + 2) & (ti + 1 < T)                               # 明日(ti+1)が cum−1
    COVER[ti[a] + 1, ci[a]] = True; BLOCK[ti[a] + 1, ci[a]] = True; PEX[ti[a] + 1, ci[a]] = p[a] + 1
    b = (p == ti + 1) & (ti + 1 < T)                               # 明日が cum
    BLOCK[ti[b] + 1, ci[b]] = True
    pairs = pd.DataFrame({"ci": ci, "rec": rec}).drop_duplicates()
    info = dict(pairs=int(len(pairs)), codes=int(pairs["ci"].nunique()), cover_days=int(COVER.sum()),
                per_code_year=float(len(pairs) / pairs["ci"].nunique() / ((env.cal[-1] - pd.Timestamp("2023-04-03")).days / 365.25)),
                month=pd.Series(pd.DatetimeIndex(pairs["rec"]).month).value_counts(normalize=True).sort_index().round(3).to_dict())
    return COVER, BLOCK, PEX, info


class V4Book(FeeBook):
    COVER = None; PEX = None
    side = None; cov = None

    def __init__(self, env, sign, name):
        super().__init__(env, sign, name)
        self.cflag = np.zeros(env.N, bool); self.cpex = np.zeros(env.N, np.int32)

    def mark(self, d):
        ps, bor, dv = super().mark(d)
        if self.sign < 0:
            fee = float(FeeBook.daily[d])
            V4Book.side[d, :4] = (ps, bor - fee, fee, dv)
            if V4Book.COVER is not None:
                hit = (self.w > 1e-12) & V4Book.COVER[d] & ~self.cflag
                if hit.any():
                    self.pend |= hit; self.cflag |= hit; self.cpex[hit] = V4Book.PEX[d][hit]
        return ps, bor, dv

    def set(self, d, wn, cost_row):
        if self.sign < 0:
            cl = (self.w > 1e-12) & (wn <= 1e-12)
            cc = cl & self.cflag
            for jx in np.where(cc)[0]:
                V4Book.cov.append((d, jx, float(self.w[jx]), int(self.cpex[jx]), int(self.e_d[jx])))
            self.cflag[cl] = False
        c = super().set(d, wn, cost_row)
        if self.sign < 0:
            V4Book.side[d, 4] = c
        return c


def run(env, S, cover=None, pex=None, **kw):
    FeeBook.log = []; FeeBook.daily = np.zeros(env.T); FeeBook.miss = np.zeros(env.T, int)
    V4Book.COVER = cover; V4Book.PEX = pex; V4Book.side = np.zeros((env.T, 5)); V4Book.cov = []
    orig = lib.Book; lib.Book = V4Book
    try:
        df, tr = run_model(env, S, **kw)
    finally:
        lib.Book = orig
    d = df["d"].values
    df["fee"] = FeeBook.daily[d]; df["borrow"] = df["borrow"] - df["fee"]
    sd = pd.DataFrame(V4Book.side[d], columns=["ps", "bor", "fee", "div_s", "spread_s"]); sd.insert(0, "d", d); sd["date"] = df["date"].values
    cv = pd.DataFrame(V4Book.cov, columns=["d", "j", "w", "pex", "e_d"])
    return df, tr, sd, cv


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    env, env_b, m = setup()
    COVER, BLOCK, PEX, info = cum_mats(env)
    print("基準日:", info, flush=True)
    excl = np.zeros_like(BLOCK); excl[:-1] = BLOCK[1:]                      # 判断日 t の行 = 約定日 t+1 が cum−1 か cum
    env_L = copy.copy(env); stl = np.zeros_like(m["STOP"]); stl[1:] = m["STOP"][:-1]; env_L.can_short = env.can_short & ~stl
    start = int(np.searchsorted(env.cal.values, np.datetime64(START)))
    RUNS.mkdir(parents=True, exist_ok=True)
    (V4 / "info.json").write_text(json.dumps(info, ensure_ascii=False, default=float))
    for model in MODELS:
        S = scores(env, model); has = np.isfinite(S)
        tk = env.shortable("taishaku") & has
        for nm, kw in {"tk": dict(elig_s=tk, univ_l=tk), "all": dict(elig_s=tk, univ_l=has)}.items():
            for ver, e, a in [("fb", env_b, {}), ("fb_c1", env_b, dict(cover=COVER, pex=PEX, excl=excl)), ("fbL", env_L, {})]:
                name = f"{model}_{nm}_{ver}"
                if only and only not in name:
                    continue
                df, tr, sd, cv = run(e, S, start=start, hedge=False, **kw, **a)
                for x, suf in [(df, "daily"), (tr, "trades"), (sd, "side"), (cv, "cov")]:
                    x.to_parquet(RUNS / f"{name}.{suf}.parquet")
                x = df[df["date"] >= "2023-04-03"]
                ann = (1 + x["ret"]).prod() ** (245 / len(x)) - 1
                msg = ""
                if ver == "fb":
                    o = pd.read_parquet(V3RUNS / f"{name}.daily.parquet")
                    msg = f"  short-v3 の出力との日次リターンの最大差 {np.abs(o['ret'].values - df['ret'].values).max():.2e}"
                print(name, f"2023-04〜 年率 {ann*100:+.2f}%  逆日歩 年 {x['fee'].sum()/len(x)*245*100:.2f}%  建玉 {len(tr)}  買い戻し {len(cv)}{msg}", flush=True)
    print("V4_S2 DONE")


# ---------------------------------------------------------------- 集計
def L(name):
    return [pd.read_parquet(RUNS / f"{name}.{s}.parquet") for s in ("daily", "trades", "side", "cov")]


def report():
    env, env_b, m = setup()
    info = json.loads((V4 / "info.json").read_text())
    cal = env.cal; out = []; summ = {"info": info}
    W = out.append
    W("# short-v4 の集計表(自動生成: `python3 -m src.short.v4_s2 --report`)\n")
    W("規則 c1 = 権利付最終日(日証金の基準日から計算)の1営業日前の引けで売り建玉を買い戻す。約定日が cum−1・cum の新規売りはしない。fb = short-v3 の主版(逆日歩+新規売り停止)。"
      "窓 A = 2023-04-03〜2024-12-30、B = 2025-01-06〜2026-12-04。\n")
    W(f"日証金の基準日: 銘柄×基準日の組 {info['pairs']:,}({info['codes']:,}銘柄、1銘柄あたり年 {info['per_code_year']:.2f} 回)。基準日の月の分布: "
      + "、".join(f"{int(float(k))}月 {v*100:.0f}%" for k, v in info["month"].items()) + "。\n")
    R = {(mo, nm, v): L(f"{mo}_{nm}_{v}") for mo in MODELS for nm in VAR for v in ("fb", "fb_c1", "fbL")}
    yrs = lambda x: len(x) / 245
    W("## 1. fb と fb_c1(コスト控除後年率、カッコは週次 t)\n")
    W("| モデル | 版 | 売買 | " + " | ".join(WIN) + " | 逆日歩 年率(A / B) | スプレッド 年率(A / B) | 最大DD(A / B) | 平均の売り建玉比率(A / B) |"); W("|---|---|---|" + "---|" * (len(WIN) + 4))
    for mo in MODELS:
        for nm in VAR:
            for v in VERS:
                df, tr, sd, cv = R[mo, nm, v]; c = []; f = []; s = []; dd = []; gs = []
                for w, (a, b) in WIN.items():
                    o = stats(df, tr, a, b); x = df[(df["date"] >= a) & (df["date"] <= b)]
                    fee = float(x["fee"].sum() / yrs(x))
                    summ[f"{mo}_{nm}_{v}|{w}"] = dict(ann=o["ann"], t=o["t"], dd=o["dd"], fee=fee, spread=o["spread"], g_s=o["g_s"], n_s=o["n_s"], pnl_s=o["pnl_s"], pnl_l=o["pnl_l"], div=o["div"], borrow=o["borrow"])
                    c.append(f"{pct(o['ann'])}({o['t']:.1f})")
                    if not w.startswith("A+B"):
                        f.append(f"{fee*100:.2f}%"); s.append(f"{o['spread']*100:.2f}%"); dd.append(pct(o["dd"], 1)); gs.append(f"{o['g_s']*100:.1f}%")
                W(f"| {MODELS[mo]} | {VAR[nm]} | {VERS[v]} | " + " | ".join(c) + f" | {' / '.join(f)} | {' / '.join(s)} | {' / '.join(dd)} | {' / '.join(gs)} |")
    W("")
    W("## 2. 差(fb_c1 − fb)の内訳(年率ポイント。プラス = 規則で良くなった)\n")
    W("売り側の日次の記録から。(ア) 逆日歩、(イ) 配当相当額、(ウ) 貸株料、(エ) 売り側のスプレッド、(オ) 売り側の値動き(権利落ちの値下がりを含む)、(カ) = (イ)+(オ) 配当込みの値動き。"
      "「うち相場分」は、売り建玉比率の差 × 貸借銘柄の等金額平均(配当込み)の日次リターン(売りが薄い日に相場が動いた分)。残差 = 買い側のわずかなずれと複利。\n")
    W("| モデル | 版 | 窓 | 年率の差 | (ア) 逆日歩 | (イ) 配当相当額 | (ウ) 貸株料 | (エ) スプレッド | (オ) 売りの値動き | (カ)=(イ)+(オ) | (カ)のうち相場分 | 残差 |"); W("|---|---|---|" + "---|" * 9)
    TRm = np.nan_to_num(env.R) + np.nan_to_num(env.DY); um = env.shortable("taishaku") & env.TRD
    tpx_r = (TRm * um).sum(axis=1) / np.maximum(um.sum(axis=1), 1)          # 貸借銘柄の等金額平均(配当込み)。TOPIX は配当落ちで下がるので使わない
    for mo in MODELS:
        for nm in VAR:
            d0, _, s0, _ = R[mo, nm, "fb"]; d1, _, s1, _ = R[mo, nm, "fb_c1"]
            for w, (a, b) in WIN.items():
                k = ((d0["date"] >= a) & (d0["date"] <= b)).values; y = k.sum() / 245
                df_ = lambda col, sg: sg * (s1[col].values[k].sum() - s0[col].values[k].sum()) / y
                fee, dv, bo, sp, ps = df_("fee", -1), df_("div_s", -1), df_("bor", -1), df_("spread_s", -1), df_("ps", 1)
                gprev0 = np.r_[0.0, d0["g_s"].values[:-1]]; gprev1 = np.r_[0.0, d1["g_s"].values[:-1]]
                mkt = ((gprev0 - gprev1) * tpx_r[d0["d"].values])[k].sum() / y
                da = summ[f"{mo}_{nm}_fb_c1|{w}"]["ann"] - summ[f"{mo}_{nm}_fb|{w}"]["ann"]
                summ[f"{mo}_{nm}|diff|{w}"] = dict(ann=da, fee=fee, div=dv, bor=bo, spread=sp, ps=ps, tot=dv + ps, mkt=mkt, resid=da - (fee + dv + bo + sp + ps),
                                                  t=summ[f"{mo}_{nm}_fb_c1|{w}"]["t"] - summ[f"{mo}_{nm}_fb|{w}"]["t"])
                W(f"| {mo} | {VAR[nm]} | {w} | **{da*100:+.2f}** | {fee*100:+.2f} | {dv*100:+.2f} | {bo*100:+.2f} | {sp*100:+.2f} | {ps*100:+.2f} | {(dv+ps)*100:+.2f} | {mkt*100:+.2f} | {(da-(fee+dv+bo+sp+ps))*100:+.2f} |")
    W("")
    W("## 3. 規則で買い戻した建玉のその後(配当込みリターン。建玉の比率で加重。プラス = 株が上がった = 買い戻して得、マイナス = 下落を取り逃した)\n")
    W("| モデル | 版 | 窓 | 買い戻し件数 | 年あたり件数 | 1件の比率(平均) | 権利落ち日の引けまで | +5営業日 | +10営業日 | +20営業日 | 同 貸借銘柄平均(配当込み)との差(落ち日 / +5 / +10 / +20) | 20営業日以内に建て直し | 建て直しまで(中央値、営業日) | 買い戻し前の保有日数(中央値) |"); W("|---|---|---|" + "---|" * 11)
    TR = np.nan_to_num(env.R) + np.nan_to_num(env.DY); LTR = np.log1p(TR).cumsum(axis=0); LT = np.log1p(tpx_r).cumsum()
    for mo in MODELS:
        for nm in VAR:
            _, tr1, _, cv = R[mo, nm, "fb_c1"]
            cv = cv.copy(); cv["date"] = cal[cv["d"].values]
            ent = tr1[tr1["side"] == "S"].groupby("j")["e_d"].apply(lambda s: np.sort(s.values)).to_dict()
            nx = []
            for r in cv.itertuples():
                e = ent.get(r.j, np.array([])); i = np.searchsorted(e, r.d, side="right")
                nx.append(e[i] - r.d if i < len(e) else np.nan)
            cv["re"] = nx
            for w, (a, b) in WIN.items():
                x = cv[(cv["date"] >= a) & (cv["date"] <= b)]
                if not len(x):
                    continue
                ws = x["w"].values; cells = []; ex = []
                for kk in (0, 5, 10, 20):
                    hi = np.minimum(x["pex"].values + kk, env.T - 1); okk = (x["pex"].values + kk) <= env.T - 1
                    r_ = np.expm1(LTR[hi, x["j"].values] - LTR[x["d"].values, x["j"].values]); rt = np.exp(LT[hi] - LT[x["d"].values]) - 1
                    cells.append(float((ws * r_)[okk].sum() / ws[okk].sum())); ex.append(float((ws * (r_ - rt))[okk].sum() / ws[okk].sum()))
                y = ((cal >= a) & (cal <= b) & (cal >= "2023-04-03")).sum() / 245
                summ[f"{mo}_{nm}|cov|{w}"] = dict(n=len(x), per_year=len(x) / y, w=float(ws.mean()), ret=cells, ex=ex, re20=float((x["re"] <= 20).mean()), re_med=float(x["re"].median()), held=float((x["d"] - x["e_d"]).median()),
                                                 wsum_year=float(ws.sum() / y))
                W(f"| {mo} | {VAR[nm]} | {w} | {len(x):,} | {len(x)/y:,.0f} | {ws.mean()*100:.3f}% | " + " | ".join(pct(c) for c in cells) + " | " + " / ".join(pct(c) for c in ex)
                  + f" | {(x['re'] <= 20).mean()*100:.0f}% | {x['re'].median():.0f} | {(x['d'] - x['e_d']).median():.0f} |")
    W("\n年あたりの買い戻し額(比率の合計)は summary.json の wsum_year。これ × 上のリターンが、年率での取り逃し(または得)の概算。\n")
    W("## 4. 関門の判定に使う期間(2023-03 以前は逆日歩ゼロ・規則なし。short-v3 と同じ数え方)\n")
    W("| モデル | 版 | 売買 | " + " | ".join(GATE) + " |"); W("|---|---|---|" + "---|" * len(GATE))
    for mo in MODELS:
        for nm in VAR:
            for v in VERS:
                df, tr, _, _ = R[mo, nm, v]; c = []
                for w, (a, b) in GATE.items():
                    o = stats(df, tr, a, b); summ[f"{mo}_{nm}_{v}|{w}"] = dict(ann=o["ann"], t=o["t"])
                    c.append(f"{pct(o['ann'])}(t {o['t']:.2f})")
                W(f"| {MODELS[mo]} | {VAR[nm]} | {VERS[v]} | " + " | ".join(c) + " |")
    W("")
    W("## 5. 年別(その年の累積。2023年は 04-03 から、2026年は 12-04 まで)\n")
    W("| モデル | 版 | 売買 | 2023 | 2024 | 2025 | 2026 | 逆日歩 2023 / 2024 / 2025 / 2026 |"); W("|---|---|---|---|---|---|---|---|")
    for mo in MODELS:
        for nm in VAR:
            for v in VERS:
                df = R[mo, nm, v][0]; c = []; fz = []
                for yv in (2023, 2024, 2025, 2026):
                    x = df[(df["date"] >= max(pd.Timestamp(f"{yv}-01-01"), pd.Timestamp("2023-04-03"))) & (df["date"] <= f"{yv}-12-31")]
                    c.append(pct((1 + x["ret"]).prod() - 1)); fz.append(f"{x['fee'].sum()*100:.2f}%")
                    summ[f"{mo}_{nm}_{v}|y{yv}"] = dict(cum=float((1 + x["ret"]).prod() - 1), fee=float(x["fee"].sum()))
                W(f"| {mo} | {VAR[nm]} | {VERS[v]} | " + " | ".join(c) + " | " + " / ".join(fz) + " |")
    W("")
    W("## 6. 点検(試行に数えない)\n")
    W("### 6-1. 新規売り停止を1日ずらした版(fbL: 約定日 d の判断に申込日 d−1 の表を使う)と fb の差\n")
    W("| モデル | 版 | " + " | ".join(f"{w}: fb → fbL(差)" for w in WIN) + " |"); W("|---|---|" + "---|" * len(WIN))
    for mo in MODELS:
        for nm in VAR:
            df, tr, _, _ = R[mo, nm, "fbL"]; c = []
            for w, (a, b) in WIN.items():
                o = stats(df, tr, a, b); o0 = summ[f"{mo}_{nm}_fb|{w}"]; summ[f"{mo}_{nm}_fbL|{w}"] = dict(ann=o["ann"], t=o["t"])
                c.append(f"{pct(o0['ann'])}({o0['t']:.1f})→ {pct(o['ann'])}({o['t']:.1f})({(o['ann']-o0['ann'])*100:+.2f})")
            W(f"| {mo} | {VAR[nm]} | " + " | ".join(c) + " |")
    st = m["STOP"]; t0 = m["t0"]
    a_ = st[t0 + 1:]; b_ = st[t0:-1]
    W(f"\n停止の持続: 約定日 d に停止中の銘柄・日のうち d−1 も停止中 {(a_ & b_).sum()/a_.sum()*100:.2f}%。d−1 に停止中で d は解除済み(d−1 の表だと売れるのに見送る){(b_ & ~a_).sum()/b_.sum()*100:.2f}%。\n")
    summ["stop_persist"] = dict(prev_also=float((a_ & b_).sum() / a_.sum()), released=float((b_ & ~a_).sum() / b_.sum()))
    W("### 6-2. 規則をかけても残る配当相当額の支払い(売り側、年率)と、fb の配当支払いのうち日証金の基準日の権利落ち日に当たる割合\n")
    W("| モデル | 版 | 窓 | fb の配当相当額 | fb_c1 の配当相当額 | fb の逆日歩 | fb_c1 の逆日歩 |"); W("|---|---|---|---|---|---|---|")
    for mo in MODELS:
        for nm in VAR:
            d0, _, s0, _ = R[mo, nm, "fb"]; _, _, s1, _ = R[mo, nm, "fb_c1"]
            for w, (a, b) in WIN.items():
                k = ((d0["date"] >= a) & (d0["date"] <= b)).values; y = k.sum() / 245
                v = [s0["div_s"].values[k].sum() / y, s1["div_s"].values[k].sum() / y, s0["fee"].values[k].sum() / y, s1["fee"].values[k].sum() / y]
                summ[f"{mo}_{nm}|left|{w}"] = dict(div_fb=v[0], div_c1=v[1], fee_fb=v[2], fee_c1=v[3])
                W(f"| {mo} | {VAR[nm]} | {w} | {v[0]*100:.2f}% | {v[1]*100:.2f}% | {v[2]*100:.2f}% | {v[3]*100:.2f}% |")
    W("")
    (ROOT / "reports" / "short-v4.tables.md").write_text("\n".join(out) + "\n")
    (V4 / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print("\n".join(out))


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
