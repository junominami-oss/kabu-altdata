"""short-v2 の集計表。 python3 -m src.short.v2_report [--nodiag] → reports/short-v2.tables.md(自動生成)、data/short/v2/summary.json
data/short/v2/runs/ と data/short/runs/(short-v1)を読むだけ。点検(IC・権利落ちの割合)は data/short/v2/diag.json に保存。
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from .panel import SH, ROOT, Panel
from .report import stats, weekly, pct

V2 = SH / "v2"; RUNS = V2 / "runs"; ML = ROOT / "data" / "ml"
PER = {"調整 2018〜2021": ("2018-01-01", "2021-12-31"), "確認 2022〜2024": ("2022-01-01", "2024-12-31"), "最終 2025〜2026": ("2025-01-01", "2026-12-31"),
       "2022〜2026 通し": ("2022-01-01", "2026-12-31"), "全期間 2018〜2026": ("2018-01-01", "2026-12-31")}
P3 = list(PER)[:3]
MODELS = {"B2": "B2(short-v1 のモデル。2012年〜学習・Yahoo ラベル)", "Y17": "Y17(対照。2017年〜学習・Yahoo ラベル)",
          "T": "**T(主版。2017年〜学習・配当込みラベル)**", "TX": "TX(T+権利落ち日数の特徴量)"}
VAR = {"tk": "(i) 貸借内", "all": "(ii) 買いは全銘柄"}


def load(name, v1=False):
    d = (SH / "runs") if v1 else RUNS
    return pd.read_parquet(d / f"{name}.daily.parquet"), pd.read_parquet(d / f"{name}.trades.parquet")


def st(df, tr, per, mult=1.0):
    a, b = PER[per] if per in PER else per
    if mult != 1.0:
        df = df.copy(); df["ret"] = df["ret"] - (mult - 1.0) * df["spread"]
    return stats(df, tr, a, b)


def cell(o, dd=True):
    if o is None:
        return "—"
    return f"{pct(o['ann'])}(t {o['t']:.1f})" + (f"/ DD {pct(o['dd'], 1)}" if dd else "")


def side(tr, per):
    a, b = PER[per]
    y = tr[(tr["e_date"] >= a) & (tr["e_date"] <= b)]
    yrs = (min(pd.Timestamp(b), tr["x_date"].max()) - pd.Timestamp(a)).days / 365.25
    return {s: y.loc[y["side"] == s, "contrib"].sum() / yrs for s in ("S", "L")}, {s: int((y["side"] == s).sum()) for s in ("S", "L")}, \
           {s: float(y.loc[y["side"] == s, "w"].sum() / yrs) for s in ("S", "L")}, {s: float(y.loc[y["side"] == s, "days"].mean()) for s in ("S", "L")}


def diag():
    from src.ml.common import PX, week_ends
    from src.ml.tr_labels import jq_grid, to_ml
    px = PX(); T, N = px.T, px.N
    p, ti, ci = jq_grid(px)
    valid = np.load(ML / "wide" / "_valid.npy")
    tk = to_ml(p["MR"].astype(np.float32), ti, ci, T, N) == 2
    exd = np.load(ML / "v2tr" / "exd_days.npy"); exy = np.load(ML / "v2tr" / "exd_yld.npy")
    ynT = np.load(ML / "v2tr" / "ynT20.npy"); yT = np.load(ML / "v2tr" / "yT20.npy"); yn = np.load(ML / "wide" / "yn20.npy")
    x10 = exd <= 10; x10h = x10 & (exy >= 0.015); x30h = (exd > 10) & (exd <= 30) & (exy >= 0.015)
    we = week_ends(px.cal); we = we[px.cal.year.values[we] >= 2018]
    S = {}
    for m in MODELS:
        Sm = np.full((T, N), np.nan, np.float32)
        for Y in range(2018, 2027):
            f = (ML / "preds" / "B2" if m == "B2" else ML / "v2tr" / "preds" / m) / f"lgb_h20_{Y}.npy"
            if f.exists():
                Sm[np.load(f.parent / f"days_{Y}.npy")] = np.load(f)
        Sm[~valid] = np.nan; S[m] = Sm
    rows = []
    for t in we:
        r = dict(date=str(px.cal[t].date()))
        v = valid[t]; u = v & tk[t]
        # 権利落ち前の銘柄の、その後20日の中立リターン(モデルと無関係)
        for lab, msk in [("x10h", x10h[t]), ("x30h", x30h[t]), ("none", ~np.isfinite(exd[t]))]:
            for un, uu in [("all", v), ("tk", u)]:
                a = ynT[t][uu & msk]; a = a[np.isfinite(a)]
                r[f"ynT_{lab}_{un}"] = float(a.mean()) if len(a) >= 5 else np.nan
                a = yn[t][uu & msk]; a = a[np.isfinite(a)]
                r[f"yn_{lab}_{un}"] = float(a.mean()) if len(a) >= 5 else np.nan
        r["n_tk"] = int(u.sum()); r["n_tk_x10"] = int((u & x10[t]).sum()); r["n_tk_x10h"] = int((u & x10h[t]).sum())
        for m, Sm in S.items():
            s = Sm[t]; uu = u & np.isfinite(s)
            if uu.sum() < 100:
                continue
            rk = pd.Series(np.where(uu, s, np.nan)).rank(pct=True).values
            bot = rk <= 0.10; top = rk > 0.90
            r[f"{m}_nbot"] = int(bot.sum()); r[f"{m}_bot_x10"] = int((bot & x10[t]).sum()); r[f"{m}_bot_x10h"] = int((bot & x10h[t]).sum())
            r[f"{m}_top_x10h"] = int((top & x10h[t]).sum())
            for lab, yy in [("icT", ynT[t]), ("icY", yn[t])]:
                ok = v & np.isfinite(s) & np.isfinite(yy)
                r[f"{m}_{lab}"] = float(pd.Series(s[ok]).rank().corr(pd.Series(yy[ok]).rank())) if ok.sum() > 100 else np.nan
            for lab, msk in [("d1", bot), ("d10", top), ("u", uu)]:
                a = yT[t][msk]; a = a[np.isfinite(a)]
                r[f"{m}_{lab}"] = float(a.mean()) if len(a) else np.nan
        rows.append(r)
    df = pd.DataFrame(rows); df.to_json(V2 / "diag.json", orient="records")
    # モデル間のスコアの順位相関(週末、全有効行)と Y17 と C02 の一致
    cors = {}
    for a, b in [("B2", "Y17"), ("Y17", "T"), ("T", "TX"), ("B2", "T")]:
        c = [pd.Series(S[a][t]).rank().corr(pd.Series(S[b][t]).rank()) for t in we[::4]]
        cors[f"{a}-{b}"] = float(np.nanmean(c))
    mx = []
    for Y in range(2020, 2027):
        f = ML / "preds" / "C02" / f"lgb_h20_{Y}.npy"; g = ML / "v2tr" / "preds" / "Y17" / f"lgb_h20_{Y}.npy"
        if f.exists() and g.exists():
            a, b = np.load(f), np.load(g); n = min(len(a), len(b)); ok = np.isfinite(a[:n]) & np.isfinite(b[:n])
            mx.append(float(np.abs(a[:n][ok] - b[:n][ok]).max()))
    cors["Y17_vs_C02_maxabs"] = max(mx) if mx else None
    (V2 / "diag_cors.json").write_text(json.dumps(cors))


def tmean(x):
    x = pd.Series(x).dropna()
    return (x.mean(), x.mean() / x.std(ddof=1) * np.sqrt(len(x)), len(x)) if len(x) > 3 else (np.nan, np.nan, len(x))


def main():
    if "--nodiag" not in sys.argv or not (V2 / "diag.json").exists():
        diag()
    L = []; W = L.append; SUM = {}
    p = Panel()
    W(f"# short-v2 集計表(自動生成 `python3 -m src.short.v2_report`)\n\nJ-Quants 日足 {p.cal[0].date()}〜{p.cal[-1].date()}。売買は 2018-01-04 以降。数字はコスト控除後の年率(週次 t)/ 最大DD。仕様は docs/experiments.md の short-v2 節。")
    # 1. 主表
    W("\n## 1. S2 の3期間(モデル別)\n"); W("| モデル | 版 | " + " | ".join(PER) + " | 建玉件数(調整/確認/最終) |"); W("|---|---|" + "---|" * (len(PER) + 1))
    for m, ml in MODELS.items():
        for v, vl in VAR.items():
            df, tr = load(f"{m}_{v}")
            os_ = {q: st(df, tr, q) for q in PER}
            SUM[f"{m}_{v}"] = {q: {k: (float(x) if isinstance(x, (int, float, np.floating, np.integer)) else str(x)) for k, x in o.items()} for q, o in os_.items()}
            W(f"| {ml} | {vl} | " + " | ".join(cell(os_[q]) for q in PER) + " | " + " / ".join(f"{os_[q]['n_tr']:,}" for q in P3) + " |")
    W("\n参考: short-v1 の報告値(B2、2017年開始、J-Quants 2026-12-03 まで。期間の切り方は 調整 2017〜2021)\n")
    W("| 版 | 調整 2017〜2021 | 確認 | 最終 | 2018〜2021 だけ |"); W("|---|---|---|---|---|")
    for v, nm in [("(i)", "S2_tk"), ("(ii)", "S2_all")]:
        df, tr = load(nm, v1=True)
        W(f"| {v} | " + " | ".join(cell(stats(df, tr, a, b)) for a, b in [("2017-01-01", "2021-12-31"), PER[P3[1]], PER[P3[2]], PER[P3[0]]]) + " |")
    # 2. 内訳
    W("\n## 2. 内訳(年率)\n"); W("| モデル・版 | 期間 | 売りの値動き | 買いの値動き | スプレッド | 貸株料 | 配当(純支払) | 控除後 | 年率ボラ | 平均銘柄数 売/買 | 最悪の週 |"); W("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for v in VAR:
            df, tr = load(f"{m}_{v}")
            for q in P3:
                o = st(df, tr, q)
                W(f"| {m} {VAR[v]} | {q} | {pct(o['pnl_s'])} | {pct(o['pnl_l'])} | {pct(-o['spread'])} | {pct(-o['borrow'])} | {pct(-o['div'])} | {pct(o['ann'])} | {pct(o['vol'], 1)} | {o['n_s']:.0f}/{o['n_l']:.0f} | {pct(o['worst_w'], 1)}({o['worst_w_date']}) |")
    # 3. 側別の寄与
    W("\n## 3. 売り側・買い側の寄与(建玉ごとの寄与を建てた期間で合計、年率、スプレッド・貸株料・配当込み)と回転\n")
    W("| モデル・版 | 期間 | 売り側の寄与 | 買い側の寄与 | 新規建ての合計(年、資金比)売/買 | 平均保有営業日 売/買 |"); W("|---|---|---|---|---|---|")
    for m in MODELS:
        for v in list(VAR) + (["tk_m", "all_m"] if m == "T" else []) + (["tk_x10", "all_x10"] if m in ("B2", "T") else []):
            df, tr = load(f"{m}_{v}")
            for q in P3:
                c, n, tw, hd = side(tr, q)
                SUM.setdefault(f"side_{m}_{v}", {})[q] = dict(S=c["S"], L=c["L"], tw_S=tw["S"], tw_L=tw["L"])
                W(f"| {m} {v} | {q} | {pct(c['S'])} | {pct(c['L'])} | {tw['S']:.1f} / {tw['L']:.1f} | {hd['S']:.0f} / {hd['L']:.0f} |")
    # 4. 差の分解
    W("\n## 4. short-v1 との差の分解(控除後年率の差、ポイント)\n"); W("| 版 | 期間 | B2 | Y17 | T | TX | Y17−B2(学習期間) | **T−Y17(ラベル=権利落ち)** | TX−T(特徴量) | 売り側の寄与: B2 / Y17 / T / TX |"); W("|---|---|---|---|---|---|---|---|---|---|")
    for v in VAR:
        for q in PER:
            a = {m: st(*load(f"{m}_{v}"), q)["ann"] for m in MODELS}
            sc = {m: side(load(f"{m}_{v}")[1], q)[0]["S"] for m in MODELS} if q in P3 else None
            W(f"| {VAR[v]} | {q} | " + " | ".join(pct(a[m]) for m in MODELS) + f" | {pct(a['Y17'] - a['B2'])} | **{pct(a['T'] - a['Y17'])}** | {pct(a['TX'] - a['T'])} | " + (" / ".join(pct(sc[m]) for m in MODELS) if sc else "") + " |")
    # 5. 売買代金区分
    W("\n## 5. 売買代金区分別((i) の規則を区分内だけで実行)\n"); W("| モデル | 区分 | " + " | ".join(PER) + " |"); W("|---|---|" + "---|" * len(PER))
    for m in ("B2", "T"):
        for b, bl in [("hi", "10億円以上"), ("mid", "1〜10億円"), ("lo", "1億円未満")]:
            df, tr = load(f"{m}_{b}")
            SUM[f"{m}_{b}"] = {q: dict(ann=float(st(df, tr, q)["ann"]), t=float(st(df, tr, q)["t"])) for q in PER}
            W(f"| {m} | {bl} | " + " | ".join(cell(st(df, tr, q)) for q in PER) + " |")
    # 6. スプレッド感度
    W("\n## 6. スプレッド感度(同じ売買でスプレッドの仮定だけ 1倍 / 1.5倍 / 2倍)\n"); W("| モデル・版 | 倍率 | " + " | ".join(PER) + " |"); W("|---|---|" + "---|" * len(PER))
    names = [f"{m}_{v}" for m in MODELS for v in VAR] + ["B2_hi", "T_hi", "B2_tk_x10", "B2_all_x10", "T_tk_x10", "T_all_x10", "T_tk_m", "T_all_m", "B2_cap1000", "T_cap1000"]
    for nm in names:
        df, tr = load(nm)
        for k in (1.0, 1.5, 2.0):
            os_ = {q: st(df, tr, q, k) for q in PER}
            SUM[f"sp{k}_{nm}"] = {q: dict(ann=float(o["ann"]), t=float(o["t"]), dd=float(o["dd"])) for q, o in os_.items()}
            W(f"| {nm} | {k}倍 | " + " | ".join(cell(os_[q], False) for q in PER) + " |")
    # 7. 除外・月次
    W("\n## 7. 権利落ち除外版(x10)、月次版(m)、資金1,000万円・売り20+買い20(cap1000。台帳の比較用。関門の判定には使わない)\n"); W("| モデル・版 | " + " | ".join(PER) + " | スプレッド(年率、3期間) | 建玉件数 |"); W("|---|" + "---|" * (len(PER) + 2))
    for nm in ["B2_tk", "B2_tk_x10", "B2_all", "B2_all_x10", "T_tk", "T_tk_x10", "T_all", "T_all_x10", "T_tk_m", "T_all_m", "B2_cap1000", "B2_cap1000_x10", "T_cap1000", "T_cap1000_x10"]:
        df, tr = load(nm); os_ = {q: st(df, tr, q) for q in PER}
        SUM[nm] = {q: {k: float(o[k]) for k in ("ann", "t", "dd", "spread", "n_tr", "div", "pnl_s", "pnl_l", "vol")} for q, o in os_.items()}
        W(f"| {nm} | " + " | ".join(cell(os_[q]) for q in PER) + " | " + " / ".join(pct(-os_[q]['spread'], 1) for q in P3) + " | " + " / ".join(f"{os_[q]['n_tr']:,}" for q in P3) + " |")
    # 8. 年別
    W("\n## 8. 年別(控除後、%)\n"); yrs = list(range(2018, 2027)); W("| モデル・版 | " + " | ".join(str(y) for y in yrs) + " |"); W("|---|" + "---|" * len(yrs))
    for nm in ["B2_tk", "Y17_tk", "T_tk", "TX_tk", "B2_all", "T_all", "T_hi", "T_tk_x10", "T_tk_m", "T_all_m"]:
        df, _ = load(nm); yr = df.groupby(df["date"].dt.year)["ret"].apply(lambda r: (1 + r).prod() - 1)
        SUM[f"yr_{nm}"] = {int(y): float(v) for y, v in yr.items()}
        W(f"| {nm} | " + " | ".join(f"{yr.get(y, np.nan) * 100:+.1f}" for y in yrs) + " |")
    # 9. 点検
    dg = pd.read_json(V2 / "diag.json"); dg["date"] = pd.to_datetime(dg["date"])
    W("\n## 9. 権利落ち10営業日以内の銘柄と最下位10%(貸借銘柄内、週末ごとの合計)\n")
    W("| 期間 | モデル | 最下位10%に占める「権利落ち10営業日以内」 | うち予想利回り1.5%以上 | 貸借全体での割合(同) | 「10営業日以内・利回り1.5%以上」のうち最下位10%に入る割合 | 同・最上位10%に入る割合 |"); W("|---|---|---|---|---|---|---|")
    for q in P3:
        a, b = PER[q]; x = dg[(dg["date"] >= a) & (dg["date"] <= b)]
        for m in MODELS:
            nb = x[f"{m}_nbot"].sum()
            r = dict(bot_x10=x[f"{m}_bot_x10"].sum() / nb, bot_x10h=x[f"{m}_bot_x10h"].sum() / nb, base_x10=x["n_tk_x10"].sum() / x["n_tk"].sum(), base_x10h=x["n_tk_x10h"].sum() / x["n_tk"].sum(),
                     x10h_in_bot=x[f"{m}_bot_x10h"].sum() / x["n_tk_x10h"].sum(), x10h_in_top=x[f"{m}_top_x10h"].sum() / x["n_tk_x10h"].sum())
            SUM.setdefault("exd", {})[f"{q}|{m}"] = {k: float(v) for k, v in r.items()}
            W(f"| {q} | {m} | {r['bot_x10']*100:.1f}% | {r['bot_x10h']*100:.1f}% | {r['base_x10']*100:.1f}% / {r['base_x10h']*100:.1f}% | {r['x10h_in_bot']*100:.1f}% | {r['x10h_in_top']*100:.1f}% |")
    W("\n## 10. 権利落ち前の銘柄のその後20日(t+1 引け→20営業日、業種・規模中立、週末ごとの平均の平均。カッコは週次 t)\n")
    W("| 期間 | 対象 | ラベル | 10営業日以内・利回り1.5%以上 | 11〜30営業日・利回り1.5%以上 | 60営業日以内に権利落ちなし |"); W("|---|---|---|---|---|---|")
    for q in P3:
        a, b = PER[q]; x = dg[(dg["date"] >= a) & (dg["date"] <= b)]
        for un, ul in [("all", "全銘柄"), ("tk", "貸借")]:
            for yl, yy in [("配当込み(J-Quants)", "ynT"), ("既存(Yahoo 調整後終値)", "yn")]:
                c = [tmean(x[f"{yy}_{k}_{un}"]) for k in ("x10h", "x30h", "none")]
                SUM.setdefault("exd_ret", {})[f"{q}|{un}|{yy}"] = [[float(z) for z in cc] for cc in c]
                W(f"| {q} | {ul} | {yl} | " + " | ".join(f"{pct(cc[0])}(t {cc[1]:.1f}、{cc[2]}週)" for cc in c) + " |")
    W("\n## 11. IC(週次、全有効行、スコアと20日中立リターンの順位相関)と貸借内の十分位(配当込み20日、対TOPIX[配当なし])\n")
    W("| 期間 | モデル | IC 対 配当込みラベル(t) | IC 対 既存ラベル | 最下位10% | 最上位10% | 貸借平均 | 最上位−最下位(t) |"); W("|---|---|---|---|---|---|---|---|")
    for q in P3:
        a, b = PER[q]; x = dg[(dg["date"] >= a) & (dg["date"] <= b)]
        for m in MODELS:
            i1, i2 = tmean(x[f"{m}_icT"]), tmean(x[f"{m}_icY"]); ls = tmean(x[f"{m}_d10"] - x[f"{m}_d1"])
            SUM.setdefault("ic", {})[f"{q}|{m}"] = dict(icT=float(i1[0]), icY=float(i2[0]), d1=float(x[f"{m}_d1"].mean()), d10=float(x[f"{m}_d10"].mean()), u=float(x[f"{m}_u"].mean()), ls=float(ls[0]), ls_t=float(ls[1]))
            W(f"| {q} | {m} | {i1[0]:.3f}({i1[1]:.1f}) | {i2[0]:.3f} | {pct(x[f'{m}_d1'].mean())} | {pct(x[f'{m}_d10'].mean())} | {pct(x[f'{m}_u'].mean())} | {pct(ls[0])}({ls[1]:.1f}) |")
    cors = json.loads((V2 / "diag_cors.json").read_text()); SUM["cors"] = cors
    W("\nスコアの順位相関(4週おきの週末の平均): " + "、".join(f"{k} {v:.3f}" for k, v in cors.items() if "C02" not in k) + f"。Y17 と ml-v2 の C02(2020〜2026)の予測値の差の最大: {cors.get('Y17_vs_C02_maxabs')}")
    ck = ML / "v2tr" / "check_exdiv.json"
    if ck.exists():
        c = json.loads(ck.read_text()); SUM["check"] = c
        W("\n## 12. Yahoo の調整後終値は配当を調整しているか(利回り1%以上の権利落ち日、現上場銘柄)\n"); W("| 期間 | 件数 | 平均利回り | Yahoo 調整後終値の当日リターン(対TOPIX ETF) | J-Quants 終値の当日リターン(対TOPIX) | J-Quants+配当 | Yahoo が配当分を調整済みの割合 |"); W("|---|---|---|---|---|---|---|")
        for k in ("全期間", "2017〜2021", "2022〜2026"):
            o = c[k]; W(f"| {k} | {o['n']:,} | {pct(o['div_yield'])} | {pct(o['yahoo_adj_excess'])} | {pct(o['jq_price_excess'])} | {pct(o['jq_total_excess'])} | {o['share_yahoo_adjusted']*100:.1f}% |")
        for k, o in c.items():
            if k.startswith("ラベル差"):
                W(f"\n{k}: {o['n']:,} 行、平均 {pct(o['mean'], 3)}(またいだ配当の平均 {pct(o['span'])})")
    (ROOT / "reports" / "short-v2.tables.md").write_text("\n".join(L) + "\n")
    (V2 / "summary.json").write_text(json.dumps(SUM, ensure_ascii=False, indent=1, default=str))
    print("written", len(L))


if __name__ == "__main__":
    main()
