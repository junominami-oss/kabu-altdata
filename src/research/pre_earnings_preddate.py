"""「発表の前に買う」第1弾の補助: 発表日を知らない前提の版(予測日だけを使う)。

仕様(docs/experiments.md の事前仕様): 予測日 = 前年同四半期の決算の反応日 + 364日(以降で最初の営業日)。
  買い E = 予測日の10営業日前の引け。スコアの締切は E の前営業日の引け。
  見送り: E の時点で、直近30営業日以内(E−30 < R ≤ E)に同じ銘柄の決算が既に出ている場合(=予想より早く発表済み)。
  売り: E より後で最初の決算の反応日 R の引け。E+40営業日までに決算が出なければ E+40 の引けで手じまい(件数を表示)。
前年の決算1件につき予測1件を作るので、実際の発表日は「買うかどうか・どのスコアか」には一切使わない(売る日にだけ使う)。
  python3 -m src.research.pre_earnings_preddate [--holdout]
出力: reports/pre-earnings-drivers-v1.preddate.md
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.research import pre_earnings_drivers as P

OUT = P.ROOT / "reports" / "pre-earnings-drivers-v1.preddate.md"
TARGETS = ["S2a", "S3b", "C1"]     # 検証の主指標が |t|>=2 だったもの(事前仕様の条件)。参考に全スコアも出す


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    cal, AC, TV20, BAD = P.get_prices()
    n = len(cal)
    ev = P.build_events(cal, AC, TV20, BAD)
    ev = P.add_returns(ev, cal, AC, TV20, BAD)
    t = ev[ev["kind"] == "決算"].sort_values(["code", "R"])
    # 予測行を作る
    pred_date = t["R_date"].values + np.timedelta64(364, "D")
    pi = np.searchsorted(cal.values, pred_date, side="left")
    E = pi - 10
    ps = pd.DataFrame({"code": t["code"].values, "src_R": t["R"].values, "E": E, "pred_idx": pi, "fy": t["fy"].values})
    ps = ps[(ps["pred_idx"] < n) & (ps["E"] > 0)].reset_index(drop=True)
    Rs = {c: g["R"].values for c, g in t.groupby("code")}
    exitR = np.full(len(ps), -1); skip = np.zeros(len(ps), bool); timeout = np.zeros(len(ps), bool)
    for i, (c, e) in enumerate(zip(ps["code"].values, ps["E"].values)):
        r = Rs[c]
        j = np.searchsorted(r, e, side="right")          # r[j] > e が次の決算
        if j > 0 and r[j - 1] > e - 30:
            skip[i] = True
        if j < len(r) and r[j] <= e + 40:
            exitR[i] = r[j]
        else:
            exitR[i] = e + 40; timeout[i] = True
    ps["skip"], ps["timeout"], ps["R"] = skip, timeout, exitR
    n_all = len(ps)
    ps = ps[~ps["skip"] & (ps["R"] < n)].copy()
    ps["kind"] = "予測"
    ps["c"] = ps["E"] - 1
    ps["P"] = ps["E"]
    ps["R_date"] = cal[ps["E"].values]                   # 期間・四半期の区分は買う日で決める
    col = AC.columns.get_indexer(ps["code"]); bcol = AC.columns.get_loc("BENCH")
    ACv = AC.values
    CB = np.vstack([np.zeros((1, BAD.shape[1])), BAD.values.cumsum(axis=0)])
    a, b = ps["E"].values, ps["R"].values
    bad = (CB[b + 1, col] - CB[a + 1, col]) > 0
    ps["y_trade"] = np.where(bad, np.nan, ACv[b, col] / ACv[a, col] - 1 - (ACv[b, bcol] / ACv[a, bcol] - 1))
    ps["hold_days"] = b - a
    cc = ps["c"].values
    ps["C1"] = P.add_returns(ps.assign(R=ps["c"] + 1 + P.CUT_LAG, P=ps["c"] + P.CUT_LAG), cal, AC, TV20, BAD)["C1"].values
    ps["tv20"] = TV20.values[cc, col]
    ps["size"] = pd.cut(ps["tv20"], P.SIZE_BINS, labels=P.SIZE_LABELS, right=False).astype(object)
    ps["cost1"] = ps["size"].map(P.COST).astype(float)
    ps["y"] = np.nan                                       # 予測行は学習に使わない
    both = pd.concat([ev, ps], ignore_index=True)
    lam = json.loads(P.LAMBDA_FILE.read_text())
    c1_keep = both["C1"].values.copy()
    both, info, _ = P.assign_scores(both, cal, AC, BAD, "c", {k: [v] for k, v in lam.items()})
    both["C1"] = c1_keep
    for sc in P.LAMBDAS:
        both[sc] = both[f"{sc}_{lam[sc]}"]
    is_t = both["kind"] == "決算"
    is_p = both["kind"] == "予測"
    if not args.holdout:
        both.loc[both["R_date"] >= P.HOLD_START, ["y", "y_trade"]] = np.nan
    lo, hi = both.loc[is_p & (both["R_date"] <= "2019-12-31"), "y_trade"].quantile([0.005, 0.995])
    both["yw"] = both["y_trade"].clip(lo, hi)
    both["month"] = both["R_date"].dt.to_period("M").astype(str)
    L = []; A = L.append
    A("# 発表日を知らない前提の版(予測日の10営業日前の引けで買い、実際の決算の反応日の引けで売る)\n")
    A(f"生成: `python3 -m src.research.pre_earnings_preddate{' --holdout' if args.holdout else ''}`。最終期間の集計: {'あり' if args.holdout else 'なし'}\n")
    A(f"- 予測(前年の決算1件につき1件): {n_all:,} 件。うち見送り(買う日の直近30営業日に決算が出ていた): {int(skip.sum()):,} 件。"
      f"残り {len(ps):,} 件、うち40営業日以内に決算が出ず時間切れで手じまい: {int(ps['timeout'].sum()):,} 件。")
    A(f"- 保有営業日数: 中央値 {ps['hold_days'].median():.0f}、平均 {ps['hold_days'].mean():.1f}、90%点 {ps['hold_days'].quantile(0.9):.0f}。")
    A(f"- y = 買いの引け→売りの引けの超過リターン(TOPIX連動ETF合成比)。打ち切り点(学習期間の上下0.5%点) {P.pct(lo)} / {P.pct(hi)}。期間は買う日で区分。t は買う日の暦月クラスタ。\n")
    periods = {k: v for k, v in P.PERIODS.items() if args.holdout or not k.startswith("最終")}
    for k, (d0, d1) in periods.items():
        pm = is_p & (both["R_date"] >= d0) & (both["R_date"] <= d1) & both["y_trade"].notna()
        d = both[pm]
        m, tt, nn = P.mean_t(d["yw"].values, d["month"].values)
        A(f"\n**{k}**(全件を買った場合: {nn:,} 件、平均 {P.pct(m)}、t {P.num(tt)})\n")
        A("| スコア | Q1件数 | Q5件数 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5−Q1 | t(月) | Q5 コスト控除後 | Q5 10億円以上のみ(件数) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for sc in P.SCORES:
            q, _ = P.trailing_quintile(both, sc, is_t)
            dd = both[pm & q.notna()].copy(); dd["q"] = q[pm & q.notna()]
            if len(dd) < 50:
                continue
            qm = dd.groupby("q")["yw"].mean().reindex([1, 2, 3, 4, 5])
            s, ts = P.spread_t(dd, "yw", "month")
            d5 = dd[dd["q"] == 5]; big = d5[d5["size"] == "10億円以上"]
            mark = "**" if sc in TARGETS else ""
            A(f"| {mark}{P.SCORE_JA[sc]}{mark} | {(dd['q'] == 1).sum():,} | {len(d5):,} | " + " | ".join(P.pct(v) for v in qm) +
              f" | {P.pct(s)} | {P.num(ts)} | {P.pct((d5['yw'] - 2 * d5['cost1']).mean())} | {P.pct(big['yw'].mean())} / 控除後 {P.pct((big['yw'] - 2 * big['cost1']).mean())} ({len(big):,}) |")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
