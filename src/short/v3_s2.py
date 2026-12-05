"""short-v3: S2 に逆日歩(品貸料)の実額と新規売り停止(売り禁)を入れる。仕様: docs/experiments.md の short-v3 節。

  python3 -m src.short.v3_s2            # 計算 → data/short/v3/runs/<モデル>_<版>_<f|fb|fb_x10>.{daily,trades,fee}.parquet
  python3 -m src.short.v3_s2 --report   # 集計 → reports/short-v3.tables.md、data/short/v3/summary.json

売買の規則は lib.run_model をそのまま呼ぶ(lib.py は書き換えない)。逆日歩は lib.Book を継承した FeeBook が
mark() の中で売り側だけに課す(貸株料と同じ扱い)。売り禁は env の写しの can_short を偽にして渡す。
日証金のデータは 2023-04-03 申込分からなので、それより前は逆日歩 0・停止なし(short-v2 と同じ売買)。
前提: python3 -m src.short.jsf --build、python3 -m src.short.panel、python3 -m src.short.exdiv。
"""
from __future__ import annotations
import copy, json, sys
import numpy as np
import pandas as pd
from . import lib
from .lib import Env, run_model
from .panel import SH, ROOT
from .exdiv import load as exd_load, future_days
from .v2_s2 import scores, START
from .report import stats, weekly, pct

JSF = SH / "jsf"
V3 = SH / "v3"; RUNS = V3 / "runs"; V2RUNS = SH / "v2" / "runs"
WIN = {"A 2023-04〜2024": ("2023-04-03", "2024-12-31"), "B 2025〜2026": ("2025-01-01", "2026-12-31"), "A+B 通し": ("2023-04-03", "2026-12-31")}
MODELS = {"B2": "B2(short-v1 のモデル)", "T": "**T(主版)**"}
VAR = {"tk": "(i) 貸借内", "all": "(ii) 買いは全銘柄"}


def jsf_mats(env):
    """日証金の日次表を J-Quants の行列(T×N)に置く。FEE=円/株(品貸日数分)、STOP=新規売り停止、CAUT=注意喚起、HAS=行がある、
    REL=最寄りの権利付最終日からの営業日数(0=当日、負=前、正=後。±30 を超えると NaN)。"""
    j = pd.read_parquet(JSF / "jsf_daily.parquet")
    j = j[j["market"] == "東証"]
    ti = env.cal.get_indexer(j["date"]); ci = pd.Index(env.codes).get_indexer(j["code"] + "0")
    ok = (ti >= 0) & (ci >= 0)
    info = dict(rows=int(len(j)), no_code=int((ci < 0).sum()), no_date=int((ti < 0).sum()),
                codes_unmatched=int(j.loc[ci < 0, "code"].nunique()), first=str(j["date"].min().date()), last=str(j["date"].max().date()))
    j = j[ok]; ti = ti[ok]; ci = ci[ok]
    T, N = env.T, env.N
    FEE = np.zeros((T, N)); STOP = np.zeros((T, N), bool); CAUT = np.zeros((T, N), bool); HAS = np.zeros((T, N), bool); UNPUB = np.zeros((T, N), bool)
    FEE[ti, ci] = j["fee"].fillna(0).values; STOP[ti, ci] = j["stop_sell"].values; CAUT[ti, ci] = j["caution"].values; HAS[ti, ci] = True
    UNPUB[ti, ci] = j["fee"].isna().values
    # 権利付最終日: 基準日以前の最後の営業日の2営業日前
    calx = env.cal.append(future_days(env.cal)[:300]).values
    rec = pd.to_datetime(j["record_date"], format="%Y%m%d", errors="coerce")
    pair = pd.DataFrame({"ci": ci, "rec": rec.values}).dropna().drop_duplicates()
    pos = np.searchsorted(calx, pair["rec"].values, side="right") - 1 - 2
    CUM = np.zeros((T, N), bool)
    m = (pos >= 0) & (pos < T)
    CUM[pos[m], pair["ci"].values[m]] = True
    idx = np.arange(T)[:, None]
    last = np.maximum.accumulate(np.where(CUM, idx, -10**6), axis=0)
    nxt = np.minimum.accumulate(np.where(CUM, idx, 10**6)[::-1], axis=0)[::-1]
    since = idx - last; until = nxt - idx
    REL = np.where(until <= since, -until, since).astype(float)
    REL[np.abs(REL) > 30] = np.nan
    return dict(FEE=FEE, STOP=STOP, CAUT=CAUT, HAS=HAS, UNPUB=UNPUB, REL=REL, info=info, t0=int(ti.min()))


class FeeBook(lib.Book):
    """売り側だけ、前営業日(申込日)の引け時点の建玉に逆日歩を課す。FEEP[d] = fee[d-1] ÷ 終値[d-1]。"""
    FEEP = None; HAS = None; T0 = 0
    log = None; daily = None; miss = None

    def mark(self, d):
        f = self.w * FeeBook.FEEP[d] if self.sign < 0 else None
        ps, bor, dv = super().mark(d)
        if f is not None:
            tot = float(f.sum())
            if tot > 0:
                nz = np.nonzero(f)[0]
                FeeBook.log.append((np.full(len(nz), d - 1), nz, f[nz]))
                self.contrib -= f; self.costs[:, 1] += f
                bor += tot
            FeeBook.daily[d] = tot
            if d - 1 >= FeeBook.T0:
                FeeBook.miss[d] = int(((f == 0) & (self.w > 0) & ~FeeBook.HAS[d - 1]).sum())   # 日証金に行が無い建玉
        return ps, bor, dv


def run_fee(env, S, **kw):
    FeeBook.log = []; FeeBook.daily = np.zeros(env.T); FeeBook.miss = np.zeros(env.T, int)
    orig = lib.Book; lib.Book = FeeBook
    try:
        df, tr = run_model(env, S, **kw)
    finally:
        lib.Book = orig
    df["fee"] = FeeBook.daily[df["d"].values]; df["borrow"] = df["borrow"] - df["fee"]
    df["miss"] = FeeBook.miss[df["d"].values]
    if FeeBook.log:
        fl = pd.DataFrame({"t": np.concatenate([x[0] for x in FeeBook.log]), "j": np.concatenate([x[1] for x in FeeBook.log]),
                           "amt": np.concatenate([x[2] for x in FeeBook.log])})
    else:
        fl = pd.DataFrame({"t": [], "j": [], "amt": []})
    return df, tr, fl


def setup():
    env = Env(); m = jsf_mats(env)
    C = pd.DataFrame(env.p["C"]).ffill().values
    feep = np.zeros((env.T, env.N)); feep[1:] = np.nan_to_num(m["FEE"][:-1] / C[:-1])
    FeeBook.FEEP = feep; FeeBook.HAS = m["HAS"]; FeeBook.T0 = m["t0"]
    env_b = copy.copy(env); env_b.can_short = env.can_short & ~m["STOP"]
    return env, env_b, m


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    env, env_b, m = setup()
    EXD, _ = exd_load(); x10 = EXD <= 10
    start = int(np.searchsorted(env.cal.values, np.datetime64(START)))
    RUNS.mkdir(parents=True, exist_ok=True)
    print("日証金の表:", m["info"], flush=True)
    for model in MODELS:
        S = scores(env, model); has = np.isfinite(S)
        tk = env.shortable("taishaku") & has
        for nm, kw in {"tk": dict(elig_s=tk, univ_l=tk), "all": dict(elig_s=tk, univ_l=has)}.items():
            for ver, e, ex in [("f", env, None), ("fb", env_b, None), ("fb_x10", env_b, x10)]:
                name = f"{model}_{nm}_{ver}"
                if only and only not in name:
                    continue
                df, tr, fl = run_fee(e, S, start=start, hedge=False, excl=ex, **kw)
                df.to_parquet(RUNS / f"{name}.daily.parquet"); tr.to_parquet(RUNS / f"{name}.trades.parquet"); fl.to_parquet(RUNS / f"{name}.fee.parquet")
                x = df[df["date"] >= "2023-04-03"]
                ann = (1 + x["ret"]).prod() ** (245 / len(x)) - 1
                print(name, f"2023-04〜 年率 {ann*100:+.2f}%  逆日歩 年 {x['fee'].sum()/len(x)*245*100:.2f}%  建玉 {len(tr)}", flush=True)
    print("V3_S2 DONE")


# ---------------------------------------------------------------- 集計

def load(name, v2=False):
    d = V2RUNS if v2 else RUNS
    return pd.read_parquet(d / f"{name}.daily.parquet"), pd.read_parquet(d / f"{name}.trades.parquet")


def side_contrib(tr, a, b):
    y = tr[(tr["e_date"] >= a) & (tr["e_date"] <= b)]
    yrs = (min(pd.Timestamp(b), tr["x_date"].max()) - pd.Timestamp(a)).days / 365.25
    return float(y.loc[y["side"] == "S", "contrib"].sum() / yrs), int((y["side"] == "S").sum())


def report():
    env, env_b, m = setup()
    cal = env.cal; out = []; summ = {}
    W = lambda s: out.append(s)
    W("# short-v3 の集計表(自動生成: `python3 -m src.short.v3_s2 --report`)\n")
    W("逆日歩・新規売り停止は日本証券金融の貸借取引情報(2023-04-03 申込分〜)。窓 A = 2023-04-03〜2024-12-30、B = 2025-01-06〜2026-12-04。"
      "base = short-v2 の同じ売買(逆日歩なし)、f = 逆日歩だけ、fb = 逆日歩+新規売り停止(主版)、fb_x10 = fb+権利落ち10営業日以内は新規売りしない、x10 = short-v2 の除外版(逆日歩なし)。\n")
    i = m["info"]
    t0 = m["t0"]; tkm = env.shortable("taishaku")[t0:] & env.TRD[t0:]
    cover = float((m["HAS"][t0:] & tkm).sum() / tkm.sum())
    W(f"日証金の表: {i['first']}〜{i['last']}、東証の行 {i['rows']:,}。J-Quants のコードに対応しない行 {i['no_code']:,}({i['codes_unmatched']}銘柄。ETF 以外も含む廃止・未収録)。"
      f"J-Quants で貸借銘柄(月初一覧)かつ売買があった銘柄・日のうち、日証金に行がある割合 {cover*100:.2f}%。"
      f"新規売り停止の銘柄・日は貸借銘柄の {float((m['STOP'][t0:] & tkm).sum() / tkm.sum())*100:.2f}%、注意喚起は {float((m['CAUT'][t0:] & tkm).sum() / tkm.sum())*100:.2f}%、"
      f"逆日歩が付いた銘柄・日は {float(((m['FEE'][t0:] > 0) & tkm).sum() / tkm.sum())*100:.2f}%。\n")
    VERS = [("base", True, ""), ("f", False, "_f"), ("fb", False, "_fb"), ("x10", True, "_x10"), ("fb_x10", False, "_fb_x10")]
    R = {}
    for model in MODELS:
        for nm in VAR:
            for ver, v2, suf in VERS:
                R[model, nm, ver] = load(f"{model}_{nm}{suf}", v2=v2)
    # 1. 版×窓
    W("## 1. コスト控除後年率(カッコは週次 t)と逆日歩の年率\n")
    W("| モデル | 版 | 売買 | " + " | ".join(WIN) + " | 逆日歩 年率(A / B) | 最大DD(A / B) | 売り建玉件数(A / B) |")
    W("|---|---|---|" + "---|" * (len(WIN) + 3))
    for model in MODELS:
        for nm in VAR:
            for ver, _, _ in VERS:
                df, tr = R[model, nm, ver]
                cells = []; fees = []; dds = []; ns = []
                for w, (a, b) in WIN.items():
                    o = stats(df, tr, a, b)
                    x = df[(df["date"] >= a) & (df["date"] <= b)]
                    fee = float(x["fee"].sum() / len(x) * 245) if "fee" in x else 0.0
                    sc, n_s = side_contrib(tr, a, b)
                    summ[f"{model}_{nm}_{ver}|{w}"] = dict(ann=o["ann"], t=o["t"], dd=o["dd"], fee=fee, spread=o["spread"], borrow=o["borrow"], div=o["div"],
                                                          pnl_s=o["pnl_s"], pnl_l=o["pnl_l"], side_s=sc, n_s=n_s)
                    cells.append(f"{pct(o['ann'])}({o['t']:.1f})")
                    if not w.startswith("A+B"):
                        fees.append(f"{fee*100:.2f}%"); dds.append(pct(o["dd"], 1)); ns.append(f"{n_s:,}")
                W(f"| {MODELS[model]} | {VAR[nm]} | {ver} | " + " | ".join(cells) + f" | {' / '.join(fees)} | {' / '.join(dds)} | {' / '.join(ns)} |")
    W("")
    W("## 2. 差(年率ポイント)\n")
    W("| モデル | 版 | 何の差か | " + " | ".join(WIN) + " |"); W("|---|---|---|" + "---|" * len(WIN))
    for model in MODELS:
        for nm in VAR:
            for lab, x, y in [("逆日歩だけ(f − base)", "f", "base"), ("新規売り停止(fb − f)", "fb", "f"), ("**逆日歩+停止(fb − base)**", "fb", "base"),
                              ("x10 の差・逆日歩なし(x10 − base)", "x10", "base"), ("**x10 の差・逆日歩込み(fb_x10 − fb)**", "fb_x10", "fb")]:
                W(f"| {model} | {VAR[nm]} | {lab} | " + " | ".join(f"{(summ[f'{model}_{nm}_{x}|{w}']['ann'] - summ[f'{model}_{nm}_{y}|{w}']['ann'])*100:+.2f}" for w in WIN) + " |")
    W("")
    W("## 3. 内訳(主版 fb。年率、自己資金比)\n")
    W("| モデル | 版 | 窓 | 売りの値動き | 買いの値動き | スプレッド | 貸株料 | 配当(純支払い) | 逆日歩 | 売り側の寄与(建玉ごと合計) |"); W("|---|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for nm in VAR:
            for w in list(WIN)[:2]:
                s = summ[f"{model}_{nm}_fb|{w}"]
                W(f"| {model} | {VAR[nm]} | {w} | {pct(s['pnl_s'])} | {pct(s['pnl_l'])} | −{s['spread']*100:.2f}% | −{s['borrow']*100:.2f}% | −{s['div']*100:.2f}% | −{s['fee']*100:.2f}% | {pct(s['side_s'])} |")
    W("")
    # 4. 逆日歩の分布と集中
    W("## 4. 逆日歩の大きさと集中(版 fb と fb_x10。A+B)\n")
    W("| モデル | 版 | 売買 | 売り建玉・日 | うち逆日歩あり | 1建玉・日の最大(建玉額比) | 上位1%の建玉・日が合計に占める割合 | 権利付最終日 | その前1〜4日 | 後1〜5日 | それ以外 | 3月 | 9月 | その他の月 | 注意喚起中 | 停止中(保有継続分) | 日証金に行が無い建玉・日 |")
    W("|---|---|---|" + "---|" * 14)
    a0 = np.datetime64("2023-04-03")
    for model in MODELS:
        for nm in VAR:
            for ver in ("fb", "fb_x10"):
                df, tr = R[model, nm, ver]
                fl = pd.read_parquet(RUNS / f"{model}_{nm}_{ver}.fee.parquet")
                fl = fl[fl["t"] >= t0]; t = fl["t"].values.astype(int); j = fl["j"].values.astype(int); amt = fl["amt"].values
                x = df[df["date"] >= "2023-04-03"]
                pd_days = int(x["n_s"].sum()); tot = amt.sum()
                rel = m["REL"][t, j]; mon = cal.month.values[t]
                sh = lambda msk: f"{amt[msk].sum()/tot*100:.1f}%"
                per_w = amt / (x["g_s"].mean() / x["n_s"].mean())        # 平均の1建玉の比率で割った概算
                srt = np.sort(amt)[::-1]; top = srt[:max(int(pd_days * 0.01), 1)].sum() / tot
                summ[f"{model}_{nm}_{ver}|conc"] = dict(cum=float(amt[rel == 0].sum() / tot), pre=float(amt[(rel < 0) & (rel >= -4)].sum() / tot),
                                                        post=float(amt[(rel > 0) & (rel <= 5)].sum() / tot), mar=float(amt[mon == 3].sum() / tot),
                                                        sep=float(amt[mon == 9].sum() / tot), top1=float(top), frac=float(len(amt) / pd_days), max_pos=float(per_w.max()))
                W(f"| {model} | {VAR[nm]} | {ver} | {pd_days:,} | {len(amt)/pd_days*100:.1f}% | {per_w.max()*100:.1f}% | {top*100:.1f}% | {sh(rel == 0)} | {sh((rel < 0) & (rel >= -4))} | {sh((rel > 0) & (rel <= 5))} | "
                  f"{sh(~((rel >= -4) & (rel <= 5)))} | {sh(mon == 3)} | {sh(mon == 9)} | {sh((mon != 3) & (mon != 9))} | {sh(m['CAUT'][t, j])} | {sh(m['STOP'][t, j])} | {int(x['miss'].sum()):,} |")
    W("")
    W("「1建玉・日の最大」は、1日の逆日歩額 ÷ 平均の1建玉の比率(概算)。権利付最終日は日証金の「基準日」から計算(基準日以前の最後の営業日の2営業日前)。\n")
    # 逆日歩そのものの水準(建玉と無関係。貸借銘柄全体)
    C = pd.DataFrame(env.p["C"]).ffill().values
    rate = np.nan_to_num(m["FEE"] / C); tkall = env.shortable("taishaku") & env.TRD
    W("## 5. 貸借銘柄全体での逆日歩(建玉と無関係。等金額で全貸借銘柄を売り持ちした場合の年率)\n")
    W("| 窓 | 全貸借銘柄 | 権利付最終日だけ | それ以外の日 | 権利落ち10営業日以内(x10)の銘柄・日 | それ以外の銘柄・日 |"); W("|---|---|---|---|---|---|")
    EXD, _ = exd_load(); x10 = EXD <= 10
    for w, (a, b) in WIN.items():
        mk = (cal >= a) & (cal <= b); mk[:t0] = False
        r_ = rate[mk]; u = tkall[mk]; rel = m["REL"][mk]; nd = mk.sum()
        f = lambda msk: f"{(r_ * (u & msk)).sum() / (u & msk).sum() * 245 * 100:.2f}%"
        g = lambda msk: f"{(r_ * (u & msk)).sum() / u.sum() * 245 * 100:.2f}%"
        W(f"| {w} | {f(np.ones_like(u))} | 寄与 {g(rel == 0)} | 寄与 {g(rel != 0)} | {f(x10[mk])} | {f(~x10[mk])} |")
    W("")
    # 6. 新規売り停止
    W("## 6. 新規売り停止の影響(判断ごと。A+B)\n")
    W("| モデル | 最下位10%の銘柄数(平均) | うち約定日に新規売り停止(平均) | 割合 | 貸借銘柄のうち停止中の割合(同じ日) |"); W("|---|---|---|---|---|")
    for model in MODELS:
        S = scores(env, model); tk = env.shortable("taishaku") & np.isfinite(S)
        nb = []; ns_ = []; fr = []
        for d in env.we + 1:
            if d < t0 or d >= env.T:
                continue
            tt = d - 1; u = tk[tt]; nu = int(u.sum())
            if nu < 20:
                continue
            thr = np.sort(S[tt][u])[int(np.ceil(0.10 * nu)) - 1]
            bot = u & (S[tt] <= thr)
            nb.append(bot.sum()); ns_.append((bot & m["STOP"][d]).sum()); fr.append((u & m["STOP"][d]).sum() / nu)
        W(f"| {model} | {np.mean(nb):.0f} | {np.mean(ns_):.1f} | {np.sum(ns_)/np.sum(nb)*100:.1f}% | {np.mean(fr)*100:.2f}% |")
        summ[f"{model}|stop"] = dict(bottom=float(np.mean(nb)), stopped=float(np.mean(ns_)), frac_all=float(np.mean(fr)))
    W("")
    # 7. 年別
    W("## 7. 年別(主版 fb と base。コスト控除後。2023年は 04-03 から)\n")
    W("| モデル | 版 | 売買 | 2023 | 2024 | 2025 | 2026 | 逆日歩 2023 / 2024 / 2025 / 2026 |"); W("|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for nm in VAR:
            for ver in ("base", "fb", "fb_x10"):
                df, tr = R[model, nm, ver]; c = []; fz = []
                for y in (2023, 2024, 2025, 2026):
                    x = df[(df["date"] >= max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp("2023-04-03"))) & (df["date"] <= f"{y}-12-31")]
                    c.append(pct((1 + x["ret"]).prod() - 1)); fz.append(f"{(x['fee'].sum() if 'fee' in x else 0)*100:.2f}%")
                W(f"| {model} | {VAR[nm]} | {ver} | " + " | ".join(c) + " | " + " / ".join(fz) + " |")
    W("\n年別は年率ではなくその年の累積(2023年は9か月、2026年は 12-04 まで)。\n")
    (ROOT / "reports" / "short-v3.tables.md").write_text("\n".join(out))
    V3.mkdir(exist_ok=True); (V3 / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print("\n".join(out))


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
