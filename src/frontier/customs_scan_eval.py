"""customs-scan v2: 採用した対応の評価(売上の先読み、決算前の売買)。仕様: docs/experiments.md。

使い方: python -m src.frontier.customs_scan_eval --upto confirm|final
出力: data/frontier/customs_scan/events_<set>.parquet、reports/frontier-customs-v2.tables.md(final は .final.md)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .common import COST1, FD, ROOT, cmean, cdiff, pct, size_of, tf
from .customs_scan_lib import CONF_END, JQ, LEARN_END, OUT, Series, common_factor, mi, quarters, universe

SETS = {"A": "", "B": "_B", "C": "_C", "D": "_D"}


def ols_cl(y, X, cl):
    """最小二乗(定数項つき)。係数、クラスタ頑健 t、決定係数。"""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    sc = pd.DataFrame(X * e[:, None]).groupby(np.asarray(cl)).sum().values
    G = len(sc)
    V = XtXi @ (sc.T @ sc) @ XtXi * (G / max(G - 1, 1))
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, b / np.sqrt(np.diag(V)), r2


class Market:
    def __init__(self, codes) -> None:
        tp = pd.read_parquet(JQ / "topix.parquet")
        self.cal = pd.DatetimeIndex(pd.to_datetime(tp.Date))
        self.tpx = tp.C.values
        codes = set(codes)
        cs, vs = [], []
        for f in sorted(JQ.glob("bars_daily_*.parquet")):
            d = pd.read_parquet(f, columns=["Date", "Code", "AdjC", "Va"])
            d = d[d.Code.isin(codes)]
            cs.append(d.pivot(index="Date", columns="Code", values="AdjC"))
            vs.append(d.pivot(index="Date", columns="Code", values="Va"))
        C, V = pd.concat(cs), pd.concat(vs)
        C.index, V.index = pd.to_datetime(C.index), pd.to_datetime(V.index)
        self.C, self.V = C.reindex(self.cal), V.reindex(self.cal)
        # 月 m(通し番号)が使える最初の営業日 D0 = m+2 月の第1営業日
        ym = self.cal.year * 12 + self.cal.month - 1
        first = pd.Series(np.arange(len(self.cal)), index=ym).groupby(level=0).first()
        self.first = first  # index: 年*12+月-1 → その月の第1営業日の位置

    def d0(self, m: int):
        k = m + 2 + 2015 * 12
        return int(self.first[k]) if k in self.first.index else None

    def avail(self, i: int) -> int:
        """営業日位置 i の日に使える最新の月(通し番号)。"""
        d = self.cal[i]
        return d.year * 12 + d.month - 1 - 2 - 2015 * 12

    def idx_on_or_after(self, d) -> int:
        return int(self.cal.searchsorted(pd.Timestamp(d).normalize(), "left"))

    def exit_idx(self, ts) -> int:
        d = ts.normalize()
        i = int(self.cal.searchsorted(d, "left"))
        if i < len(self.cal) and self.cal[i] == d:
            cut = 15 * 60 if d < pd.Timestamp("2024-11-05") else 15 * 60 + 30
            if ts.hour * 60 + ts.minute < cut:
                return i
            return i + 1
        return i

    def trade(self, code, b: int, x: int):
        if b is None or b < 0 or x >= len(self.cal) or code not in self.C.columns:
            return np.nan, np.nan, "値なし"
        if x <= b:
            return np.nan, np.nan, "買いの日以前に発表"
        c = self.C[code].values
        if not (c[b] > 0 and c[x] > 0):
            return np.nan, np.nan, "値なし"
        tv = np.nanmedian(self.V[code].values[max(b - 20, 0):b]) if b > 0 else np.nan
        return (c[x] / c[b] - 1) - (self.tpx[x] / self.tpx[b] - 1), tv, ""


def build_events(st: str, S: Series, q: pd.DataFrame, uni: pd.DataFrame, mk: Market, fo: pd.DataFrame, fr: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_csv(FD / "customs_map_v2.csv", dtype={"Code": str, "custom": str, "hs": str})
    m = m[m.set == st]
    s33 = dict(zip(uni.Code, uni.S33))
    qu = q[q.Code.isin(set(uni.Code))].copy()
    qu["s33"] = qu.Code.map(s33)
    prev = qu[["Code", "t", "g", "ts"]].rename(columns={"g": "g_prev", "ts": "ts_prev"})
    prev["t"] += 3
    qu = qu.merge(prev, on=["Code", "t"], how="left")
    grp = qu.groupby(["s33", "ymend"])
    for col in ("g", "g_prev"):   # 同業種・同じ期末月の他社の中央値(自社を除く)
        med = []
        for _, d in grp:
            v = d[col].values
            ok = np.isfinite(v)
            out = np.full(len(v), np.nan)
            if ok.sum() >= 4:
                for i in range(len(v)):
                    mm = ok.copy()
                    mm[i] = False
                    out[i] = np.median(v[mm])
            med.append(pd.Series(out, index=d.index))
        qu["sec_now" if col == "g" else "sec_prev"] = pd.concat(med)
    fy = q[q.months == 12][["Code", "ymend", "sales", "ts", "cons"]].rename(columns={"ymend": "fy_ymend", "sales": "fy_sales", "ts": "fy_ts", "cons": "fy_cons"})
    fog = {k: d.sort_values("ts") for k, d in fo.groupby("Code")}
    frk = set(zip(fr.Code, fr.fy_end, fr.DiscDate, fr.sales_pct > 0))
    fro = set(zip(fr[fr.op_dir == "up"].Code, fr[fr.op_dir == "up"].fy_end, fr[fr.op_dir == "up"].DiscDate))
    rows = []
    for code, mm in m.groupby("Code"):
        js = [int(S.kidx[k]) for k in (mm.custom + "|" + mm.hs)]
        lags = mm.lag.astype(int).tolist()
        conf = mm.confidence.iloc[0] if "confidence" in mm else ""
        best = {"高": 0, "中": 1, "低": 2, "未点検": 3}
        conf = sorted(mm.confidence.tolist(), key=lambda c: best.get(c, 9))[0]
        d = qu[qu.Code == code].sort_values("t")
        d = d[(d.t >= 15) & (d.t < S.T + 0)]
        x3_all = {int(t): S.combo_x(js, lags, int(t)) for t in d.t}
        fyc = fy[fy.Code == code]
        f_c = fog.get(code)
        for r in d.itertuples():
            if not np.isfinite(r.g) or pd.isna(r.ts):
                continue
            ev = {"set": st, "Code": code, "ymend": r.ymend, "t": r.t, "ts": r.ts, "months": r.months, "g": r.g, "conf": conf,
                  "lagmin": min(lags), "nser": len(js), "sec_now": r.sec_now, "sec_prev": r.sec_prev, "X3": x3_all[int(r.t)]}
            # 発表日の予測と買いの日
            bA = bB = None
            if pd.notna(r.ts_ly):
                ip = mk.idx_on_or_after(r.ts_ly.normalize() + pd.Timedelta(days=364))
                if ip < len(mk.cal):
                    bA = ip - 5
                    for mth in range(int(r.t) - min(lags), int(r.t) - max(lags) - 3, -1):
                        i0 = mk.d0(mth)
                        if i0 is not None and i0 + 1 < ip:
                            bB, mB = i0 + 1, mth
                            break
            cut_ts = r.ts
            for b in (bA, bB):
                if b is not None and b >= 0:
                    cut_ts = min(cut_ts, mk.cal[b] + pd.Timedelta(hours=15))
            # 係数(買いの日より前に開示済みの四半期だけ)
            h = d[(d.ts < cut_ts) & (d.t < r.t)]
            hx = np.array([x3_all[int(t)] for t in h.t])
            ok = np.isfinite(hx) & np.isfinite(h.g.values)
            a = bcoef = np.nan
            if ok.sum() >= 8 and np.var(hx[ok]) > 0:
                bcoef = float(np.clip(np.cov(hx[ok], h.g.values[ok])[0, 1] / np.var(hx[ok], ddof=1), 0, 2))
                a = float(h.g.values[ok].mean() - bcoef * hx[ok].mean())
            ev["a"], ev["b"] = a, bcoef
            ev["g_prev"] = r.g_prev if pd.notna(r.ts_prev) and r.ts_prev < cut_ts else np.nan
            # 会社計画
            fyend = pd.Timestamp(r.CurFYEn)
            pfy = fyc[(fyc.fy_ymend == (fyend.year - 1) * 100 + fyend.month) & (fyc.fy_ts < cut_ts)]
            fs = np.nan
            if f_c is not None:
                ff = f_c[(f_c.fy_end == r.CurFYEn) & (f_c.ts < cut_ts) & f_c.sales.notna() & (f_c.consolidated == r.cons)]
                if len(ff):
                    fs = float(ff.sales.iloc[-1])
            ev["fsales_pre"] = fs
            ev["g_plan"] = float(np.log(fs / pfy.fy_sales.iloc[0])) if len(pfy) and fs > 0 and pfy.fy_sales.iloc[0] > 0 and pfy.fy_cons.iloc[0] == r.cons else np.nan
            if r.months < 12 and fs > 0 and len(pfy) and r.months_ly == r.months and r.cons_ly == r.cons:
                ev["px"] = r.sales / fs - r.cum_ly / pfy.fy_sales.iloc[0]
                dd = r.ts.strftime("%Y-%m-%d")
                ev["up_s"] = float((code, r.CurFYEn, dd, True) in frk)
                ev["up_o"] = float((code, r.CurFYEn, dd) in fro)
            # 売買
            xi = mk.exit_idx(r.ts)
            for nm, b in (("A", bA), ("B", bB)):
                if b is None or b < 0:
                    ev["note_" + nm] = "予測日なし"
                    continue
                av = mk.avail(b) if nm == "A" else mB
                ev["X_" + nm] = S.combo_x(js, lags, int(r.t), avail=av, min_months=2)
                ret, tv, note = mk.trade(code, b, xi)
                ev["ret_" + nm], ev["tv_" + nm], ev["note_" + nm] = ret, tv, note
                ev["buy_" + nm], ev["hold_" + nm] = mk.cal[b], xi - b
            rows.append(ev)
    e = pd.DataFrame(rows)
    for c in ("X_A", "X_B", "ret_A", "ret_B", "px", "up_s", "up_o", "tv_A", "tv_B"):
        if c not in e:
            e[c] = np.nan
    e["gh3"] = e.a + e.b * e.X3
    for nm in "AB":
        e["gh_" + nm] = e.a + e.b * e["X_" + nm]
        e["D_" + nm] = e["gh_" + nm] - e.g_plan
        e["ACC_" + nm] = e["gh_" + nm] - e.g_prev
    return e


def report(st: str, e: pd.DataFrame, plist: list[str], train: str, L: list[str]) -> dict:
    A_ = L.append
    res = {}
    A_(f"\n## 集合{st}: 売上の先読み\n")
    A_("対象 = 対応のある会社の四半期(g あり)。ĝ = a + b·X(係数は買いの日より前の開示だけで逐次推定)。MAE は3者が揃う同じ標本。回帰は g を [g_prev, sec_prev] に、次に X を足す(t は期末月クラスタ)。\n")
    A_("| 版 | 期間 | 件数(社) | corr(g, ĝ) | corr(g, g_prev) | MAE ĝ | MAE g_prev | MAE sec_prev | 対照のみ R² | +X の R² 増分 | X の係数(t) | 同業種の同期中央値も入れた X の係数(t) | 加速/減速の向きの的中率 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ver, xc, gc in (("X3(3か月全部)", "X3", "gh3"), ("Xpre(売買Bの買いの日に使える月)", "X_B", "gh_B")):
        for p in plist:
            d = e[(e.period == p)].dropna(subset=["g", gc, xc, "g_prev", "sec_prev"])
            if len(d) < 30:
                A_(f"| {ver} | {p} | {len(d)} | | | | | | | | | | |")
                continue
            b0, _, r0 = ols_cl(d.g, [d.g_prev, d.sec_prev], d.ymend)
            b1, t1, r1 = ols_cl(d.g, [d.g_prev, d.sec_prev, d[xc]], d.ymend)
            d2 = d.dropna(subset=["sec_now"])
            b2, t2, _ = ols_cl(d2.g, [d2.g_prev, d2.sec_prev, d2.sec_now, d2[xc]], d2.ymend)
            hit = (np.sign(d[gc] - d.g_prev) == np.sign(d.g - d.g_prev)).mean()
            mae = lambda c: (d.g - d[c]).abs().mean()
            A_(f"| {ver} | {p} | {len(d):,}({d.Code.nunique()}) | {d.g.corr(d[gc]):.3f} | {d.g.corr(d.g_prev):.3f} | {mae(gc):.4f} | {mae('g_prev'):.4f} | {mae('sec_prev'):.4f} | {r0:.3f} | {r1-r0:+.4f} | {b1[3]:+.3f}({t1[3]:.2f}) | {b2[4]:+.3f}({t2[4]:.2f}) | {hit*100:.1f}% |")
            res[f"sales|{xc}|{p}"] = {"n": len(d), "coef": b1[3], "t": t1[3], "mae_hat": mae(gc), "mae_prev": mae("g_prev"), "dr2": r1 - r0, "t_secnow": t2[4]}
    tr = e[e.period == train]
    A_(f"\n### 集合{st}: 進捗率の超過分・同時の上方修正(1Q〜3Q。D = ĝ − g_plan の三分位、境界は{train}期間で固定)\n")
    A_("| 版 | 期間 | 件数 | 進捗超過 下位/中位/上位 | 進捗超過 ~ D の係数(t)[対照 g_prev−g_plan 入り] | 売上予想の上方修正率 下位/中位/上位 | 上方修正 ~ D の係数(t)[対照入り] | 営業利益予想の上方修正率 下位/上位 |\n|---|---|---|---|---|---|---|---|")
    for ver, gc in (("X3", "gh3"), ("Xpre", "gh_B")):
        dd = e.assign(D=e[gc] - e.g_plan, ctl=e.g_prev - e.g_plan).dropna(subset=["D", "ctl", "px", "up_s"])
        cuts = dd[dd.period == train].D.quantile([1 / 3, 2 / 3]).values
        for p in plist:
            d = dd[dd.period == p]
            if len(d) < 30 or not np.all(np.isfinite(cuts)):
                A_(f"| {ver} | {p} | {len(d)} | | | | | |")
                continue
            tc = np.where(d.D <= cuts[0], 0, np.where(d.D <= cuts[1], 1, 2))
            pxw = d.px.clip(-0.3, 0.3)
            b, t, _ = ols_cl(pxw, [d.ctl, d.D], d.ymend)
            bu, tu, _ = ols_cl(d.up_s, [d.ctl, d.D], d.ymend)
            A_(f"| {ver} | {p} | {len(d):,} | " + " / ".join(pct(pxw[tc == k].mean()) for k in range(3)) + f" | {b[2]:+.3f}({t[2]:.2f}) | "
               + " / ".join(f"{d.up_s[tc == k].mean()*100:.1f}%" for k in range(3)) + f" | {bu[2]:+.3f}({tu[2]:.2f}) | {d.up_o[tc == 0].mean()*100:.1f}% / {d.up_o[tc == 2].mean()*100:.1f}% |")
            res[f"px|{gc}|{p}"] = {"n": len(d), "coef": b[2], "t": t[2]}
            res[f"up|{gc}|{p}"] = {"n": len(d), "coef": bu[2], "t": tu[2]}
    A_(f"\n## 集合{st}: 株価(TOPIX 超過、往復コスト控除後。上位/下位は信号の三分位、境界は{train}期間で固定)\n")
    for nm, lab in (("A", "売買A: 予測発表日の5営業日前の引け→発表後最初の引け"), ("B", "売買B: 使える最新月の D0 の翌営業日の引け→発表後最初の引け")):
        d0 = e[e["ret_" + nm].notna()].copy()
        ex = e["note_" + nm].value_counts().to_dict() if "note_" + nm in e else {}
        lo, hi = d0["ret_" + nm].quantile([0.005, 0.995])
        d0["ret"] = d0["ret_" + nm].clip(lo, hi)
        d0["size"] = size_of(d0["tv_" + nm].values).values
        d0["net"] = d0.ret - 2 * d0["size"].map(COST1).fillna(0.005)
        d0["buy"] = d0["buy_" + nm]
        d0["qtr"] = d0.ymend
        A_(f"\n### {lab}\n")
        A_(f"売買できた件数 {len(d0):,}(除外: {', '.join(f'{k or '成立'} {v:,}' for k, v in ex.items())})。平均保有 {d0['hold_'+nm].mean():.1f} 営業日。\n")
        A_("| 信号 | 期間 | 件数 上位/下位 | 上位 平均超過 | 上位 コスト控除後(買いの日クラスタ t) | 四半期ごとの平均の t(正の期数) | 下位 平均超過 | 上位−下位(t) | 全件の平均超過 |\n|---|---|---|---|---|---|---|---|---|")
        for sg, sl in (("D_", "主: D = ĝ − g_plan"), ("ACC_", "副: 加速 ĝ − g_prev"), ("X_", "副: X そのもの")):
            d = d0.dropna(subset=[sg + nm])
            cuts = d[d.period == train][sg + nm].quantile([1 / 3, 2 / 3]).values
            if not np.all(np.isfinite(cuts)):
                continue
            d = d.assign(tc=np.where(d[sg + nm] <= cuts[0], 0, np.where(d[sg + nm] <= cuts[1], 1, 2)))
            for p in plist:
                x = d[d.period == p]
                top, bot = x[x.tc == 2], x[x.tc == 0]
                if len(top) < 5 or len(bot) < 5:
                    A_(f"| {sl} | {p} | {len(top)}/{len(bot)} | | | | | | |")
                    continue
                mn, tn, _ = cmean(top.net, top.buy)
                qm = top.groupby("qtr").net.mean()
                tq = qm.mean() / (qm.std(ddof=1) / np.sqrt(len(qm))) if len(qm) > 2 else np.nan
                xx = x[x.tc != 1]
                df, tv, _, _ = cdiff(xx.ret, (xx.tc == 2).astype(float), xx.buy)
                A_(f"| {sl} | {p} | {len(top):,}/{len(bot):,} | {pct(top.ret.mean())} | {pct(mn)}({tf(tn)}) | {tf(tq)}({int((qm>0).sum())}/{len(qm)}) | {pct(bot.ret.mean())} | {pct(df)}({tf(tv)}) | {pct(x.ret.mean())} |")
                res[f"trade{nm}|{sg}|{p}"] = {"n": len(top), "net": mn, "t": tn, "diff": df, "t_diff": tv, "tq": tq}
            if sg == "D_":
                keep = d
        # 内訳(主の信号 D の上位三分位)
        x = keep[keep.period.isin(plist) & (keep.tc == 2)]
        xb = keep[keep.period.isin(plist) & (keep.tc == 0)]
        A_(f"\n内訳(主の信号 D の上位三分位。コスト控除後の平均、件数、[上位−下位 控除前]):\n")
        def brk(col, vals, title):
            out = []
            for v in vals:
                a, b = x[x[col] == v], xb[xb[col] == v]
                if len(a):
                    out.append(f"{v} {pct(a.net.mean())}({len(a)}件)[{pct(a.ret.mean() - b.ret.mean()) if len(b) else ''}]")
            A_(f"- {title}: " + "、".join(out))
        x = x.assign(year=x.ts.dt.year, qt=x.months.map({3: "1Q", 6: "2Q", 9: "3Q", 12: "FY"}))
        xb = xb.assign(year=xb.ts.dt.year, qt=xb.months.map({3: "1Q", 6: "2Q", 9: "3Q", 12: "FY"}))
        brk("year", sorted(x.year.unique()), "開示年別")
        brk("size", ["1億円未満", "1〜10億円", "10億円以上"], "売買代金別")
        brk("conf", ["高", "中", "低", "未点検"], "目視の確度別")
        brk("lagmin", [0, 1], "lag 別")
        brk("qt", ["1Q", "2Q", "3Q", "FY"], "四半期種別")
    return res


def pair_check(st: str, S: Series, q, uni, cf, plist, L) -> pd.DataFrame:
    """採用した組と、時間ずらし(k=4)で採用された偽の組の、未使用期間での相関。"""
    sfx = SETS[st]
    th = json.load(open(OUT / f"discover_summary{sfx}.json"))["theta"]
    x = S.yoy_full()
    xs = x - S.total_yoy()[:, None]
    real = pd.read_parquet(OUT / f"pairs_real{sfx}.parquet")
    real = real[real.r_star >= th]
    pl = pd.read_parquet(OUT / f"pairs_placebo_k4{sfx}.parquet")
    pl = pl[pl.r_star >= th]
    qq = q[q.g.notna() & (q.t >= 15) & (q.t < S.T)].copy()
    qq["gs"] = qq.g - qq.ymend.map(cf)
    qq["period"] = np.where(qq.ts <= LEARN_END, "学習", np.where(qq.ts <= CONF_END, "確認", "最終"))
    byc = {k: d for k, d in qq.groupby("Code")}
    out = {}
    for nm, pr in (("real", real), ("placebo", pl)):
        rows = []
        for r in pr.itertuples():
            d = byc.get(r.Code)
            j = int(S.kidx[r.key])
            row = {"Code": r.Code, "key": r.key, "lag": r.lag}
            for p, minn in (("確認", 8), ("最終", 5)):
                if p not in plist:
                    continue
                dd = d[d.period == p]
                if len(dd) >= minn:
                    a, b = dd.gs.values, xs[dd.t.values - r.lag, j]
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= minn:
                        row["rs_" + p] = np.corrcoef(a[ok], b[ok])[0, 1]
                        row["rr_" + p] = np.corrcoef(dd.g.values[ok], x[dd.t.values - r.lag, j][ok])[0, 1]
            rows.append(row)
        out[nm] = pd.DataFrame(rows)
    L.append(f"\n## 集合{st}: 採用した組は未使用期間でも相関するか(θ={th}。偽 = 時間を4四半期ずらして採用条件を通った組を、ずらさずに測ったもの)\n")
    L.append("| 期間 | 種別 | 組の数 | r*(共通要因を引いた相関)中央値 | r* ≥ 0.5 の割合 | r* ≤ 0 の割合 | 素の相関 中央値 | 素の相関 ≥ 0.5 の割合 |\n|---|---|---|---|---|---|---|---|")
    for p in ("確認", "最終"):
        if p not in plist or (st in "CD" and p == "確認"):
            continue
        for nm, lab in (("real", "採用"), ("placebo", "偽(時間ずらし)")):
            d = out[nm]
            if "rs_" + p not in d:
                continue
            v, w = d["rs_" + p].dropna(), d["rr_" + p].dropna()
            L.append(f"| {p} | {lab} | {len(v):,} | {v.median():.3f} | {(v>=0.5).mean()*100:.1f}% | {(v<=0).mean()*100:.1f}% | {w.median():.3f} | {(w>=0.5).mean()*100:.1f}% |")
    return out["real"]


def main(upto: str) -> None:
    final = upto == "final"
    q = quarters()
    uni = universe()
    cf = common_factor(q, uni.Code)
    fo = pd.read_parquet(JQ / "forecast_obs.parquet", columns=["Code", "fy_end", "consolidated", "ts", "sales"])
    fr = pd.read_parquet(JQ / "forecast_revisions.parquet", columns=["Code", "fy_end", "DiscDate", "sales_pct", "op_dir"])
    m = pd.read_csv(FD / "customs_map_v2.csv", dtype={"Code": str})
    mk = Market(m.Code.unique())
    L = [f"# customs-scan v2 集計表({'最終期間を含む' if final else '確認期間まで(最終期間は未集計)'})\n"]
    allres, checks = {}, []
    Sd = {}
    for st in SETS:
        ext = st in "CD"
        key = "ext" if ext else "base"
        if key not in Sd:
            Sd[key] = Series(202409, 3) if ext else Series()
        S = Sd[key]
        e = build_events(st, S, q, uni, mk, fo, fr)
        if ext:
            e["period"] = np.where(e.ts <= CONF_END, "探索(〜2024)", "最終")
            plist, train = (["探索(〜2024)", "最終"] if final else ["探索(〜2024)"]), "探索(〜2024)"
        else:
            e["period"] = np.where(e.ts <= LEARN_END, "学習", np.where(e.ts <= CONF_END, "確認", "最終"))
            plist, train = (["学習", "確認", "最終"] if final else ["学習", "確認"]), "学習"
        if not final:   # 最終期間の行は作っても保存・集計しない
            e = e[e.period != "最終"]
        e.to_parquet(OUT / f"events_{st}.parquet", index=False)
        chk = pair_check(st, S, q, uni, cf, ["確認", "最終"] if final else ["確認"], L)
        chk.insert(0, "set", st)
        checks.append(chk)
        allres[st] = report(st, e, plist, train, L)
    pd.concat(checks, ignore_index=True).to_parquet(OUT / ("pair_check_final.parquet" if final else "pair_check.parquet"), index=False)
    json.dump(allres, open(OUT / ("eval_final.json" if final else "eval_confirm.json"), "w"), ensure_ascii=False, indent=1, default=float)
    out = ROOT / "reports" / ("frontier-customs-v2.final.md" if final else "frontier-customs-v2.tables.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--upto") + 1] if "--upto" in sys.argv else "confirm")
