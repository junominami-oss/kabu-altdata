"""short-v1 の売買模擬(空売りの制約つき)。仕様: docs/experiments.md の short-v1 節。

run_model : 週次のスコア順位で売り(と買い)を持つ(S1・S2)。
run_events: イベントごとに売り(と買い)を建て、決めた日に手仕舞う(S3〜S5)。
どちらも (日次 DataFrame, 建玉ごとの DataFrame) を返す。重みは自己資金に対する比率。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .panel import Panel, SH

BORROW = 0.0115
COST_VALS = np.array([0.005, 0.003, 0.001])
STOP = 0.20
BAN = 20
RUNS = SH / "runs"


class Env:
    def __init__(self):
        p = Panel(); self.p = p
        self.cal, self.codes, self.T, self.N = p.cal, p.codes, p.T, p.N
        self.R, self.AC, self.RB, self.TPX = p["R"], p["AC"], p["RB"], p["TPX"]
        self.TRD, self.UL, self.LL, self.DY = p["TRD"], p["UL"], p["LL"], p["DY"]
        self.MR, self.CM, self.GY, self.TV20 = p["MR"], p["CM"], p["GY"], p["TV20"]
        self.LAST, self.FIRST = p["LAST"], p["FIRST"]
        self.band = np.digitize(np.nan_to_num(self.TV20), [1e8, 1e9]).astype(np.int8)
        self.cost = COST_VALS[self.band].astype(np.float32)
        ssr = self.R <= -0.10
        ssr_prev = np.vstack([np.zeros((1, self.N), bool), ssr[:-1]])
        self.can_short = self.TRD & ~self.LL & ~ssr & ~ssr_prev          # 新規売りできる日
        self.can_cover = self.TRD & ~self.UL                              # 買い戻せる日
        self.can_buy = self.TRD & ~self.UL
        self.can_sell = self.TRD & ~self.LL
        self.cdays = np.r_[1, np.diff(self.cal.values).astype("timedelta64[D]").astype(int)]
        self.delist = self.LAST < self.T - 6                              # 期間の終わりより前に値が途切れた銘柄
        wk = self.cal.isocalendar().year.values * 100 + self.cal.isocalendar().week.values
        self.we = np.where(np.r_[wk[1:] != wk[:-1], True])[0]
        self.wk = wk

    def shortable(self, mode="taishaku"):
        return (self.MR == 2) if mode == "taishaku" else ((self.MR == 1) | (self.MR == 2))


class Book:
    """片側(売り or 買い)の建玉。w は自己資金比(正の数)。"""
    def __init__(self, env, sign, name):
        self.env, self.sign, self.name = env, sign, name
        N = env.N
        self.w = np.zeros(N); self.e_px = np.zeros(N); self.e_d = np.full(N, -1); self.contrib = np.zeros(N)
        self.costs = np.zeros((N, 3)); self.pend = np.zeros(N, bool); self.ban = np.zeros(N, int); self.maxw = np.zeros(N)
        self.why = np.zeros(N, np.int8)
        self.trades = []

    def mark(self, d):
        """日次の値動き・貸株料・配当を反映し、(損益, 貸株料, 配当) を返す。"""
        env = self.env; r = env.R[d]
        pnl_i = self.sign * self.w * r
        bor_i = self.w * BORROW * env.cdays[d] / 365 if self.sign < 0 else 0.0
        div_i = -self.sign * self.w * env.DY[d]                      # 売り: 支払い(正)、買い: 受け取り(負)
        self.contrib += pnl_i - bor_i - div_i
        self.costs[:, 1] += bor_i; self.costs[:, 2] += div_i
        self.w = self.w * (1 + r)
        return float(pnl_i.sum()), float(np.sum(bor_i)), float(div_i.sum())

    def set(self, d, wn, cost_row):
        """終値で重みを wn に変える。スプレッドを返す。"""
        env = self.env
        dw = np.abs(wn - self.w); c_i = dw * cost_row
        self.contrib -= c_i; self.costs[:, 0] += c_i
        new = (self.w <= 1e-12) & (wn > 1e-12)
        self.e_px[new] = env.AC[d, new]; self.e_d[new] = d
        self.maxw = np.where(new, wn, np.maximum(self.maxw, wn))
        closed = np.where((self.w > 1e-12) & (wn <= 1e-12))[0]
        for j in closed:
            self.trades.append((self.name, j, self.e_d[j], d, self.sign * (env.AC[d, j] / self.e_px[j] - 1), self.contrib[j], self.maxw[j],
                                self.costs[j, 0], self.costs[j, 1], self.costs[j, 2], env.TPX[d] / env.TPX[self.e_d[j]] - 1, int(self.why[j])))
            self.contrib[j] = 0; self.costs[j] = 0; self.maxw[j] = 0; self.pend[j] = False; self.why[j] = 0
        self.w = wn
        return float(c_i.sum())

    def rescale(self, g):
        self.w = self.w / g

    def flush(self, d):
        """期間末に残った建玉を記録(未決済)。"""
        env = self.env
        for j in np.where(self.w > 1e-12)[0]:
            self.trades.append((self.name, j, self.e_d[j], d, self.sign * (env.AC[d, j] / self.e_px[j] - 1), self.contrib[j], self.maxw[j],
                                self.costs[j, 0], self.costs[j, 1], self.costs[j, 2], env.TPX[d] / env.TPX[self.e_d[j]] - 1, 9))


TR_COLS = ["side", "j", "e_d", "x_d", "ret", "contrib", "w", "c_spread", "c_borrow", "c_div", "tpx", "why"]


def _finish(env, rec, books, hedge_on):
    df = pd.DataFrame(rec, columns=["d", "pnl_s", "pnl_l", "pnl_h", "spread", "borrow", "div", "n_s", "n_l", "g_s", "g_l", "ret"])
    df["date"] = env.cal[df["d"].values]
    tr = pd.DataFrame([t for b in books for t in b.trades], columns=TR_COLS)
    if len(tr):
        tr["code"] = np.array(env.codes)[tr["j"].values]
        tr["e_date"] = env.cal[tr["e_d"].values]; tr["x_date"] = env.cal[tr["x_d"].values]
        tr["days"] = tr["x_d"] - tr["e_d"]
    return df, tr


def run_model(env, S, elig_s, univ_l=None, hedge=True, stop=False, excl=None, K=None, start=None, end=None,
              top=0.10, exit_=0.30, cap=0.02, K_l=None):
    """S: T×N スコア(欠損=対象外)。elig_s: 売りの順位づけに入る銘柄。univ_l: 買い側のユニバース(None なら買いなし)。"""
    T, N = env.T, env.N
    start = start or 0; end = end or T
    dec = np.zeros(T + 1, bool); dec[env.we + 1] = True
    sb = Book(env, -1, "S"); lb = Book(env, +1, "L")
    wh = 0.0
    rec = []
    for d in range(start, end):
        ps, bor, dv_s = sb.mark(d)
        pl, _, dv_l = lb.mark(d) if univ_l is not None else (0.0, 0.0, 0.0)
        ph = wh * env.RB[d]; wh *= (1 + env.RB[d])
        spread = 0.0
        t = d - 1
        # 売り側
        held = sb.w > 1e-12
        wn = sb.w.copy()
        if dec[d] and t >= 0:
            s = S[t]; u = elig_s[t] & np.isfinite(s); nu = int(u.sum())
            if nu >= 20:
                rk = np.full(N, np.inf); order = np.argsort(np.where(u, s, np.inf)); rk[order[:nu]] = np.arange(nu)
                if K:
                    bottom = rk < K; stay = held & (rk < 3 * K)
                else:
                    bottom = rk < np.ceil(top * nu); stay = held & (rk < exit_ * nu)
                sb.pend |= held & ~stay & ~bottom
                sb.why[held & ~stay & ~bottom] = 1
                newc = bottom & ~held & env.can_short[d] & (sb.ban <= d)
                if excl is not None:
                    newc &= ~excl[t]
                keep = held & ~sb.pend
                if K and (keep.sum() + newc.sum()) > K:
                    cand = np.where(newc)[0]; room = max(K - int(keep.sum()), 0)
                    drop = cand[np.argsort(rk[cand])][room:]; newc[drop] = False
                tgt = keep | newc; n = int(tgt.sum())
                if n > 0:
                    per = min(1.0 / (max(n, K) if K else n), cap if not K else 1.0)
                    up_ok = env.can_short[d]; dn_ok = env.can_cover[d]
                    adj = tgt & np.where(per > sb.w, up_ok, dn_ok)
                    wn = np.where(adj, per, wn)
                if hedge:
                    wh = 1.0
        cv = sb.pend & env.can_cover[d]
        cv |= (sb.w > 1e-12) & (env.LAST == d) & env.delist            # 上場廃止: 最終取引日の終値で清算
        wn = np.where(cv, 0.0, wn)
        if (wn != sb.w).any():
            spread += sb.set(d, wn, env.cost[d])
        if stop:
            hit = (sb.w > 1e-12) & (env.AC[d] >= (1 + STOP) * sb.e_px) & ~sb.pend
            sb.pend |= hit; sb.ban[hit] = d + BAN; sb.why[hit] = 2
        # 買い側
        if univ_l is not None:
            heldl = lb.w > 1e-12; wl = lb.w.copy()
            if dec[d] and t >= 0:
                s = S[t]; u = univ_l[t] & np.isfinite(s); nu = int(u.sum())
                if nu >= 20:
                    rk = np.full(N, np.inf); order = np.argsort(-np.where(u, s, -np.inf)); rk[order[:nu]] = np.arange(nu)
                    if K_l:
                        topset = rk < K_l; stay = heldl & (rk < 3 * K_l)
                    else:
                        topset = rk < np.ceil(top * nu); stay = heldl & (rk < exit_ * nu)
                    lb.pend |= heldl & ~stay & ~topset
                    newc = topset & ~heldl & env.can_buy[d]
                    keep = heldl & ~lb.pend
                    if K_l and (keep.sum() + newc.sum()) > K_l:
                        cand = np.where(newc)[0]; room = max(K_l - int(keep.sum()), 0)
                        newc[cand[np.argsort(rk[cand])][room:]] = False
                    tgt = keep | newc; n = int(tgt.sum())
                    if n > 0:
                        per = 1.0 / max(n, K_l) if K_l else min(1.0 / n, cap)
                        adj = tgt & np.where(per > lb.w, env.can_buy[d], env.can_sell[d])
                        wl = np.where(adj, per, wl)
            cv = lb.pend & env.can_sell[d]
            cv |= (lb.w > 1e-12) & (env.LAST == d) & env.delist
            wl = np.where(cv, 0.0, wl)
            if (wl != lb.w).any():
                spread += lb.set(d, wl, env.cost[d])
        ret = ps + pl + ph - bor - dv_s - dv_l - spread
        g = 1 + ret
        sb.rescale(g); lb.rescale(g); wh /= g
        rec.append((d, ps, pl, ph, spread, bor, dv_s + dv_l, int((sb.w > 1e-12).sum()), int((lb.w > 1e-12).sum()), float(sb.w.sum()), float(lb.w.sum()), ret))
    sb.flush(end - 1); lb.flush(end - 1)
    return _finish(env, rec, [sb, lb], hedge)


def run_events(env, ev_s, ev_l=None, hedge=True, stop=False, excl=None, size=0.01, share_cap=None, gross_cap=1.0, start=None, end=None):
    """ev_s / ev_l: DataFrame(j, e=建てる日(引け), x=手仕舞う日(引け), prio=小さいほど優先)。
    size: 1件あたりの比率(固定)。share_cap を与えると「その日の新規で空き枠を等分、上限 share_cap」(S3)。
    gross_cap=None なら容量の上限なし(1件あたりの統計用)。"""
    T, N = env.T, env.N
    start = start or 0; end = end or T
    books, evs = [], []
    for sign, name, ev in [(-1, "S", ev_s), (+1, "L", ev_l)]:
        if ev is None:
            continue
        b = Book(env, sign, name); b.x = np.full(N, -1)
        ev = ev.sort_values(["e", "prio"])
        by = {int(k): g for k, g in ev.groupby("e")}
        books.append(b); evs.append(by)
    rec = []
    for d in range(start, end):
        tot = dict(S=(0.0, 0.0, 0.0), L=(0.0, 0.0, 0.0))
        for b in books:
            tot[b.name] = b.mark(d)
        gs = sum(b.w.sum() for b in books if b.sign < 0); gl = sum(b.w.sum() for b in books if b.sign > 0)
        ph = 0.0
        if hedge:
            ph = max(gs_prev - gl_prev, 0.0) * env.RB[d] if d > start else 0.0
        spread = 0.0
        for b, by in zip(books, evs):
            short = b.sign < 0
            ok_in = env.can_short[d] if short else env.can_buy[d]
            ok_out = env.can_cover[d] if short else env.can_sell[d]
            held = b.w > 1e-12
            b.pend |= held & (b.x <= d)
            cv = b.pend & ok_out
            cv |= held & (env.LAST == d) & env.delist
            wn = np.where(cv, 0.0, b.w)
            g = by.get(d)
            if g is not None:
                jj = g["j"].values; xx = g["x"].values
                m = ok_in[jj] & ~held[jj] & (b.ban[jj] <= d) & (xx > d)
                if short and excl is not None and d > 0:
                    m &= ~excl[d - 1, jj]
                jj, xx = jj[m], xx[m]
                _, ui = np.unique(jj, return_index=True); ui.sort(); jj, xx = jj[ui], xx[ui]
                if len(jj):
                    cur = float(wn.sum())
                    if gross_cap is None:
                        k, per = len(jj), size
                    elif share_cap is not None:
                        room = max(gross_cap - cur, 0.0); k = len(jj); per = min(share_cap, room / k)
                    else:
                        k = int(max(min(len(jj), np.floor((gross_cap - cur) / size + 1e-9)), 0)); per = size
                    if k > 0 and per > 1e-6:
                        wn[jj[:k]] = per; b.x[jj[:k]] = xx[:k]
            if (wn != b.w).any():
                spread += b.set(d, wn, env.cost[d])
            if stop and short:
                hit = (b.w > 1e-12) & (env.AC[d] >= (1 + STOP) * b.e_px) & ~b.pend
                b.pend |= hit; b.ban[hit] = d + BAN; b.why[hit] = 2
        ps, bor, dv_s = tot["S"]; pl, _, dv_l = tot["L"]
        ret = ps + pl + ph - bor - dv_s - dv_l - spread
        g = 1 + ret
        for b in books:
            b.rescale(g)
        gs_prev = sum(b.w.sum() for b in books if b.sign < 0); gl_prev = sum(b.w.sum() for b in books if b.sign > 0)
        nS = sum(int((b.w > 1e-12).sum()) for b in books if b.sign < 0); nL = sum(int((b.w > 1e-12).sum()) for b in books if b.sign > 0)
        rec.append((d, ps, pl, ph, spread, bor, dv_s + dv_l, nS, nL, gs_prev, gl_prev, ret))
    for b in books:
        b.flush(end - 1)
    return _finish(env, rec, books, hedge)


def save(name, df, tr):
    RUNS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RUNS / f"{name}.daily.parquet"); tr.to_parquet(RUNS / f"{name}.trades.parquet")
