"""ml-v2 特徴量の重要度と、グループを1つ抜いたときの劣化(段階A・20日)。また任意の2つの run の IC・主戦略の差。

  python3 -m src.ml.ablate --stage tune|confirm|holdout            → reports/ml-v2.ablate.<stage>.md
  python3 -m src.ml.ablate --stage confirm --pair C0,CJ            → reports/ml-v2.pair-C0-CJ.<stage>.md(J-Quants の追加前後)
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from .common import ML, PRED, ROOT, HORIZONS
from .evaluate import Env, STAGE_END, PERIODS, ic_series, nw_t, num, pct, simulate, perf, decile_series

GROUP_JA = {"P": "P 価格", "L": "L 売買代金", "E": "E 開示イベント", "S": "S 業種×市況", "M": "M 市場環境", "J": "J J-Quants"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=list(STAGE_END)); ap.add_argument("--pair", default=None); ap.add_argument("--base", default="A2"); ap.add_argument("--main", default="B2")
    a = ap.parse_args()
    end_year = STAGE_END[a.stage]
    env = Env(end_year)
    periods = {k: v for k, v in PERIODS.items() if v[0] <= end_year}
    we = env.we[(env.we >= env.start) & (env.we < env.end)]
    out = []; W = out.append
    def psel(p, first=2016):
        y0, y1 = periods[p]; yy = env.year[we]
        return we[(yy >= max(y0, first)) & (yy <= y1)]
    if a.pair:
        r0, r1 = a.pair.split(",")
        strat = json.loads((ML / "strategy.json").read_text())
        W(f"# ml-v2 run {r0} と {r1} の比較({a.stage}: 〜{end_year}年)\n")
        W("IC は yn(業種・規模中立)との週次の順位相関、全銘柄。差の t値は同じ週どうしの差の系列(Newey-West)。\n")
        W("| ホライズン | 期間 | " + f"{r0} IC | {r1} IC | 差 {r1}−{r0} (t) | 週数 |"); W("|---|---|---|---|---|---|")
        res = {}
        for h in HORIZONS:
            S0, S1 = env.scores(r0, "lgb", h), env.scores(r1, "lgb", h)
            both = np.isfinite(S0) & np.isfinite(S1)
            first = int(env.year[np.where(both.any(axis=1))[0][0]])
            i0, i1 = ic_series(env, S0, f"yn{h}", we, both), ic_series(env, S1, f"yn{h}", we, both)
            for p in periods:
                if periods[p][1] < first:
                    continue
                dd = psel(p, first); x = (i1 - i0).reindex(dd)
                W(f"| {h}日 | {p} | {num(i0.reindex(dd).mean(), 4)} | {num(i1.reindex(dd).mean(), 4)} | {num(x.mean(), 4)} ({num(nw_t(x.values, max(1, h // 5)), 1)}) | {int(x.notna().sum())} |")
                res[f"ic|{h}|{p}"] = [float(i0.reindex(dd).mean()), float(i1.reindex(dd).mean()), float(x.mean()), float(nw_t(x.values, max(1, h // 5)))]
        W(f"\n## 主戦略(LightGBM {strat['h']}日、{strat['mode']}、週次、t+1 引け)\n")
        W("各セル: 年率超過・控除後 (週次t) / 控除前 / 回転率\n")
        W("| run | ユニバース | " + " | ".join(periods) + " |"); W("|---|---|" + "---|" * len(periods))
        start = int(np.searchsorted(env.year, first))
        dd = we[(we >= start) & (we + 1 < env.end)]
        sims = {}
        for u in ["10億円以上", "全銘柄"]:
            for r in (r0, r1):
                df = simulate(env, env.scores(r, "lgb", strat["h"]), env.universe(u), dd, mode=strat["mode"], start=start)
                sims[(r, u)] = df
                cells = []
                for p in periods:
                    pf = perf(df, max(periods[p][0], first), periods[p][1])
                    cells.append("—" if pf is None else f"{pct(pf['ann'])} ({num(pf['t'], 1)}) / {pct(pf['ann_gross'])} / {num(pf['to'], 1)}")
                    if pf: res[f"pf|{r}|{u}|{p}"] = pf
                W(f"| {r} | {u} | " + " | ".join(cells) + " |")
            dx = pd.Series((sims[(r1, u)]["net"] - sims[(r0, u)]["net"]).values, index=sims[(r0, u)]["date"])
            cells = []
            for p in periods:
                x = dx[(dx.index.year >= max(periods[p][0], first)) & (dx.index.year <= periods[p][1])]
                if len(x) < 20:
                    cells.append("—"); continue
                wk = x.groupby([x.index.isocalendar().year, x.index.isocalendar().week]).sum()
                cells.append(f"{pct(x.mean() * 245)} ({num(wk.mean() / wk.std(ddof=1) * np.sqrt(len(wk)), 1)})")
                res[f"pfdiff|{u}|{p}"] = [float(x.mean() * 245), float(wk.mean() / wk.std(ddof=1) * np.sqrt(len(wk)))]
            W(f"| 差 {r1}−{r0} | {u} | " + " | ".join(cells) + " |")
        fi = PRED / r1 / "importance.json"
        if fi.exists():
            reg = json.loads((ML / "features.json").read_text())
            imp = json.loads(fi.read_text())
            tot = pd.DataFrame({k: pd.Series(v) / sum(v.values()) for k, v in imp.items() if k.startswith(f"h{strat['h']}_")}).mean(axis=1)
            grp = tot.groupby(pd.Series(reg)).sum().sort_values(ascending=False)
            W(f"\n## {r1} の重要度(gain の構成比、{strat['h']}日、テスト年平均)\n")
            W("グループ別: " + "、".join(f"{GROUP_JA.get(g, g)} {v * 100:.1f}%" for g, v in grp.items()) + "\n")
            W("上位20: " + "、".join(f"{f} {v * 100:.1f}%" for f, v in tot.sort_values(ascending=False).head(20).items()) + "\n")
        (ROOT / "reports" / f"ml-v2.pair-{r0}-{r1}.{a.stage}.md").write_text("\n".join(out))
        (ML / f"results_pair_{r0}_{r1}_{a.stage}.json").write_text(json.dumps(res, indent=1, default=float))
        print("written pair"); return

    W(f"# ml-v2 特徴量の重要度とグループ除去({a.stage}: 〜{end_year}年)\n")
    W("## グループを1つ抜いて学習し直したときの IC(段階A = 売買代金上位1,500・週次、20日、yn)\n")
    W("| 抜いたグループ | " + " | ".join(f"{p} IC / 全部入りとの差 (t)" for p in periods) + " |"); W("|---|" + "---|" * len(periods))
    full = env.scores(a.base, "lgb", 20); U = np.isfinite(full)
    ic_full = ic_series(env, full, "yn20", we, U)
    W("| (全部入り) | " + " | ".join(f"{num(ic_full.reindex(psel(p)).mean(), 4)}" for p in periods) + " |")
    res = {}
    for g in "PLESM":
        if not (PRED / f"{a.base}_drop{g}").exists():
            continue
        s = ic_series(env, env.scores(f"{a.base}_drop{g}", "lgb", 20), "yn20", we, U)
        cells = []
        for p in periods:
            x = (s - ic_full).reindex(psel(p))
            cells.append(f"{num(s.reindex(psel(p)).mean(), 4)} / {num(x.mean(), 4)} ({num(nw_t(x.values, 4), 1)})")
            res[f"{g}|{p}"] = [float(s.reindex(psel(p)).mean()), float(x.mean()), float(nw_t(x.values, 4))]
        W(f"| {GROUP_JA[g]} | " + " | ".join(cells) + " |")
    reg = json.loads((ML / "features.json").read_text())
    for run in [a.main]:
        fi = PRED / run / "importance.json"
        if not fi.exists():
            continue
        imp = json.loads(fi.read_text())
        W(f"\n## 重要度(段階{run}、gain の構成比、〜{end_year}年のテスト年の平均)\n")
        W("| ホライズン | " + " | ".join(GROUP_JA[g] for g in "PLESM") + " |"); W("|---|" + "---|" * 5)
        tops = {}
        for h in HORIZONS:
            df = pd.DataFrame({k: pd.Series(v) / sum(v.values()) for k, v in imp.items() if k.startswith(f"h{h}_") and int(k.split("_")[1]) <= end_year})
            tot = df.mean(axis=1); grp = tot.groupby(pd.Series(reg)).sum()
            W(f"| {h}日 | " + " | ".join(f"{grp.get(g, 0) * 100:.1f}%" for g in "PLESM") + " |")
            tops[h] = tot.sort_values(ascending=False).head(25)
        for h in HORIZONS:
            W(f"\n{h}日の上位25: " + "、".join(f"{f} {v * 100:.1f}%" for f, v in tops[h].items()))
    (ROOT / "reports" / f"ml-v2.ablate.{a.stage}.md").write_text("\n".join(out))
    (ML / f"results_ablate_{a.stage}.json").write_text(json.dumps(res, indent=1))
    print("written")


if __name__ == "__main__":
    main()
