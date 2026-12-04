"""進捗率→上方修正の検証 第1弾: 集計とレポート。仕様は docs/experiments.md。

  python3 -m src.research.progress_report --upto train     # 学習期間だけ(動作確認もこれで)
  python3 -m src.research.progress_report --upto confirm   # 確認期間まで
  python3 -m src.research.progress_report --upto final     # 最終期間まで(仕様固定後に1回だけ)
出力: reports/progress-revision-v1.md(冒頭に reports/progress-revision-v1.findings.md を差し込む)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JQ = ROOT / "data" / "jquants"
SIZE_LABELS = ["<0.3億円", "0.3〜1億円", "1〜10億円", "10億円以上"]
CAP_LABELS = ["100億円未満", "100〜300億円", "300〜1,000億円", "1,000億円以上"]
SIG = {"x_main": "x_main(主: 自社の過去同四半期→業種→25/50/75)", "x_ind": "x_ind(業種同四半期の中央値)", "x_flat": "x_flat(25/50/75%)",
       "mom60": "C1 60日モメンタム", "react": "C2 決算初日反応"}


def cl_ols(y, X, cl):
    """OLS とクラスタ頑健な t 値。X は定数項を含む行列。"""
    y = np.asarray(y, float); X = np.asarray(X, float)
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    y, X, cl = y[ok], X[ok], np.asarray(cl)[ok]
    if len(y) <= X.shape[1] + 1:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan), len(y)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X * e[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * (G / max(G - 1, 1))
    se = np.sqrt(np.diag(V))
    return b, b / np.where(se > 0, se, np.nan), len(y)


def mean_t(x, cl):
    x = np.asarray(x, float)
    b, t, n = cl_ols(x, np.ones((len(x), 1)), cl)
    return b[0], t[0], n


def season_t(d, col):
    """決算期(暦四半期)ごとの平均を1標本とした平均・t・期数・正の期数。"""
    ss = d.groupby("season")[col].mean().dropna()
    if len(ss) < 3:
        return np.nan, np.nan, len(ss), int((ss > 0).sum())
    return ss.mean(), ss.mean() / (ss.std(ddof=1) / np.sqrt(len(ss))), len(ss), int((ss > 0).sum())


def season_diff_t(d, col, grp):
    """期ごとの (grp=True の平均 − False の平均) を1標本とした t。"""
    g = d.assign(_g=np.asarray(grp))
    a = g[g["_g"]].groupby("season")[col].mean(); b = g[~g["_g"]].groupby("season")[col].mean()
    x = (a - b).dropna()
    if len(x) < 3:
        return np.nan, np.nan, len(x), 0
    return x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), len(x), int((x > 0).sum())


def diff_t(y, grp, cl):
    """grp(True/False) の平均の差とクラスタ t。"""
    g = np.asarray(grp, float)
    b, t, n = cl_ols(y, np.column_stack([np.ones(len(g)), g]), cl)
    return b[1], t[1]


def pct(v, nd=2):
    return "—" if v is None or pd.isna(v) else f"{v*100:+.{nd}f}%"


def rate(v):
    return "—" if pd.isna(v) else f"{v*100:.1f}%"


def tf(v):
    return "—" if pd.isna(v) else f"{v:.2f}"


def qcut_edges(x):
    return np.nanquantile(x, [0.2, 0.4, 0.6, 0.8])


def assign_q(x, edges):
    q = np.searchsorted(edges, x, side="right") + 1.0
    q[np.isnan(x)] = np.nan
    return q


def h1_table(d, qc):
    rows = ["| 五分位 | 件数 | 信号の平均 | 上方修正率 | 下方修正率 | 平均修正率 | 3Q: 着地上振れ率の中央値(件数) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in [1, 2, 3, 4, 5]:
        g = d[d[qc] == k]
        l = g["land"].dropna()
        rows.append(f"| Q{k} | {len(g):,} | {g[qc[2:]].mean():+.3f} | {rate(g['UP'].mean())} | {rate(g['DOWN'].mean())} | {pct(g['rr'].clip(-1, 1).mean())} | {pct(l.median()) if len(l) else '—'} ({len(l):,}) |")
    g = d[d[qc].notna()]
    rows.append(f"| 全体 | {len(g):,} | {g[qc[2:]].mean():+.3f} | {rate(g['UP'].mean())} | {rate(g['DOWN'].mean())} | {pct(g['rr'].clip(-1, 1).mean())} | {pct(g['land'].median())} ({g['land'].notna().sum():,}) |")
    return "\n".join(rows)


def h1_tests(d, qc, cl="DiscDate"):
    g = d[d[qc].notna()]
    if len(g) < 30:
        return "件数不足"
    a, ta = diff_t(g["UP"].astype(float), g[qc] == 5, g[cl])
    g2 = g[g[qc].isin([1, 5])]
    b, tb = diff_t(g2["UP"].astype(float), g2[qc] == 5, g2[cl])
    c, tc = diff_t(g["rr"].clip(-1, 1), g[qc] == 5, g[cl])
    gg = g.assign(UPf=g["UP"].astype(float))
    sm, st, sn, sp = season_diff_t(gg, "UPf", (gg[qc] == 5).values)
    return (f"上方修正率 Q5 − Q1〜Q4 = {a*100:+.1f}ポイント (開示日クラスタ t {tf(ta)}; 期ごとの差の平均 {sm*100:+.1f}ポイント, t {tf(st)}, {sp}/{sn}期で正)、"
            f"Q5 − Q1 = {b*100:+.1f}ポイント (t {tf(tb)})、平均修正率 Q5 − Q1〜Q4 = {pct(c)} (t {tf(tc)})")


def h2_table(d, qc, rc="r_close"):
    rows = ["| 五分位 | 件数 | 平均超過 | 中央値 | 勝率 | t値(買いの日) | コスト控除後 | 平均保有営業日 | 期ごとの平均の t | 平均が正の期数 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def line(lab, g):
        if len(g) < 5:
            return f"| {lab} | {len(g):,} | — | — | — | — | — | — | — | — |"
        m, t, n = mean_t(g[rc], g["buy_date"])
        sm, st, sn, sp = season_t(g, rc)
        return (f"| {lab} | {n:,} | {pct(m)} | {pct(g[rc].median())} | {rate((g[rc] > 0).mean())} | {tf(t)} | {pct((g[rc] - g['cost_rt']).mean())} | {g['hold_days'].mean():.0f} | {tf(st)} | {sp}/{sn} |")
    for k in [1, 2, 3, 4, 5]:
        rows.append(line(f"Q{k}", d[d[qc] == k]))
    rows.append(line("全体", d[d[qc].notna()]))
    return "\n".join(rows)


def h2_tests(d, qc, rc="r_close"):
    g = d[d[qc].notna()]
    if len(g) < 30:
        return "件数不足"
    g2 = g[g[qc].isin([1, 5])]
    a, ta = diff_t(g2[rc], g2[qc] == 5, g2["buy_date"])
    b, tb = diff_t(g[rc], g[qc] == 5, g["buy_date"])
    q5 = g[g[qc] == 5]
    q5 = q5.assign(net=q5[rc] - q5["cost_rt"])
    m, t, n = mean_t(q5["net"], q5["buy_date"])
    sm, st, sn, sp = season_t(q5, "net")
    dm, dt_, dn, dp = season_diff_t(g2, rc, (g2[qc] == 5).values)
    return (f"Q5 コスト控除後 {pct(m)} (買いの日クラスタ t {tf(t)}, {n:,}件; 期ごとの平均 {pct(sm)}, t {tf(st)}, {sp}/{sn}期で正)、"
            f"Q5 − Q1 = {pct(a)} (t {tf(ta)}; 期ごと t {tf(dt_)}, {dp}/{dn}期で正)、Q5 − Q1〜Q4 = {pct(b)} (t {tf(tb)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upto", choices=["train", "confirm", "final"], default="train")
    a = ap.parse_args()
    ev = pd.read_parquet(JQ / "progress_events.parquet")
    meta = json.loads((JQ / "progress_events_meta.json").read_text())
    bs = json.loads((JQ / "progress_build_summary.json").read_text())
    # 打ち切り(全イベントの上下0.5%点)
    for c in ["r_close", "r_open"]:
        lo, hi = ev[c].quantile([0.005, 0.995])
        ev[c + "_raw"] = ev[c]
        ev[c] = ev[c].clip(lo, hi)
    first = ev[ev["half"] == "学習"]
    edges = {}
    for s in SIG:
        edges[s] = qcut_edges(first[s].values.astype(float))
        ev["q_" + s] = assign_q(ev[s].values.astype(float), edges[s])
    # 期内の百分位(同時回帰用)
    for s in ["x_main", "mom60", "react"]:
        ev["rk_" + s] = ev.groupby("season")[s].rank(pct=True) - 0.5
    halves = {"train": ["学習"], "confirm": ["学習", "確認"], "final": ["学習", "確認", "最終"]}[a.upto]
    L = []
    A = L.append
    fp = ROOT / "reports" / "progress-revision-v1.findings.md"
    if fp.exists():
        A(fp.read_text().rstrip() + "\n")
    else:
        A("# 進捗率から上方修正を先読みする検証 第1弾(J-Quants Standard、2016-12〜2026-12)\n")
    if a.upto != "final":
        A(f"**この版は {'・'.join(halves)} 期間だけの集計(それ以降は未集計)。**\n")
    A("---\n\n以下はスクリプト(`src/research/progress_report.py`)が出した表。\n")

    A("## A. データと標本\n")
    A(f"- J-Quants 決算サマリー: {bs['fins_rows']:,} 行、{bs['fins_codes']:,} 銘柄、開示日 {bs['fins_min']}〜{bs['fins_max']}。")
    A(f"- 日足: {meta['prices']['cal_n']} 営業日({meta['prices']['cal_min']}〜{meta['prices']['cal_max']})、{meta['prices']['codes']:,} 銘柄コード。"
      f"期間の終わりより10日以上前に値が途切れる銘柄 {meta['prices']['codes_ending_early']:,}(上場廃止等)、期間の途中から始まる銘柄 {meta['prices']['codes_starting_late']:,}(新規上場等)。")
    A(f"- 超過リターンの基準は TOPIX(配当なし)。{meta['prices']['topix_first']:.2f} → {meta['prices']['topix_last']:.2f}、営業日のうち TOPIX が欠けている日 {meta['prices']['topix_missing_days']}。")
    A("\n標本の絞り込み:\n\n| 段階 | 件数 |\n|---|---:|")
    for k, v in meta["funnel"].items():
        A(f"| {k} | {v:,} |")
    A("\n株価側で落ちた理由: " + "、".join(f"{k or '(問題なし)'} {v:,}" for k, v in meta["px_note"].items()) + "。")
    A("H2 の売りの理由: " + "、".join(f"{k} {v:,}" for k, v in meta["exit_reason_h2"].items()) + "。")
    A("b_main の出どころ(半期|種類): " + "、".join(f"{k} {v:,}" for k, v in meta["b_main_src"].items()) + "。\n")
    A("年別の件数(H1対象 = 次の決算短信あり / H2対象 = リターンあり):\n\n| 期間 | 開示年 | 候補 | H1対象 | H2対象 | 1Q | 2Q | 3Q | 上方修正率 | 下方修正率 | 決算期(暦四半期)の数 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (h, s), g in ev.groupby(["half", "year"], sort=False):
        if h not in halves:
            A(f"| {h} | {s} | {len(g):,} | (未集計) | | | | | | | |"); continue
        g1 = g[g["has_next"]]
        A(f"| {h} | {s} | {len(g):,} | {len(g1):,} | {g['r_close'].notna().sum():,} | {(g['CurPerType']=='1Q').sum():,} | {(g['CurPerType']=='2Q').sum():,} | {(g['CurPerType']=='3Q').sum():,} | {rate(g1['UP'].mean())} | {rate(g1['DOWN'].mean())} | {g['season'].nunique()} |")
    A("\n五分位の境界(学習期間の分布で決定、確認・最終にそのまま適用):\n\n| 信号 | 20% | 40% | 60% | 80% |\n|---|---:|---:|---:|---:|")
    for s in SIG:
        A(f"| {SIG[s]} | " + " | ".join(f"{v:+.3f}" for v in edges[s]) + " |")
    A("")

    for sec, title, sigs in [("B", "H1: 進捗率の超過分と上方修正", ["x_main", "x_ind", "x_flat"])]:
        A(f"## {sec}. {title}\n")
        A("対象 = 次の決算短信が期間内にあるイベント。上方修正 = その短信より後、次の決算短信まで(それを含む)に同じ決算期の通期営業利益予想が引き上げられた。t値は開示日クラスタ。\n")
        for s in sigs:
            for h in halves:
                d = ev[(ev["half"] == h) & ev["has_next"]]
                A(f"### {SIG[s]} — {h}\n"); A(h1_table(d, "q_" + s)); A("\n" + h1_tests(d, "q_" + s) + "\n")
    A("## C. H2: 翌営業日引けで買い、上方修正か次の決算の後の最初の引けで売る\n")
    A("超過リターンは TOPIX(配当なし)に対して。個別株も配当抜き。上下0.5%点で打ち切り。\n")
    for s in ["x_main", "x_ind", "x_flat"]:
        for h in halves:
            d = ev[(ev["half"] == h) & ev["r_close"].notna()]
            A(f"### {SIG[s]} — {h}(主: 翌営業日引け買い)\n"); A(h2_table(d, "q_" + s)); A("\n" + h2_tests(d, "q_" + s) + "\n")
    for h in halves:
        d = ev[(ev["half"] == h) & ev["r_open"].notna()]
        A(f"### x_main — {h}(副: 翌々営業日寄り買い)\n"); A(h2_table(d, "q_x_main", "r_open")); A("\n" + h2_tests(d, "q_x_main", "r_open") + "\n")

    A("## D. x_main の内訳(後から良い区分を選ばない。全部出す)\n")
    def breakdown(by, order=None):
        rows = ["| 期間 | 区分 | 件数(H1) | 上方修正率 全体 | Q5 | Q1 | Q5−Q1〜Q4 (t) | 件数(H2) | 保有超過 全体 | Q5 平均 (t) | Q5 控除後 | Q5−Q1 (t) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for h in halves:
            dd = ev[ev["half"] == h]
            keys = order or sorted(dd[by].dropna().unique())
            for k in keys:
                g = dd[dd[by] == k]
                g1 = g[g["has_next"] & g["q_x_main"].notna()]; g2 = g[g["r_close"].notna() & g["q_x_main"].notna()]
                if len(g1) < 50 or len(g2) < 50:
                    rows.append(f"| {h} | {k} | {len(g1):,} | — | — | — | — | {len(g2):,} | — | — | — | — |"); continue
                da, ta = diff_t(g1["UP"].astype(float), g1["q_x_main"] == 5, g1["DiscDate"])
                q5 = g2[g2["q_x_main"] == 5]
                m5, t5, _ = mean_t(q5["r_close"], q5["buy_date"]) if len(q5) > 5 else (np.nan, np.nan, 0)
                g15 = g2[g2["q_x_main"].isin([1, 5])]
                d15, t15 = diff_t(g15["r_close"], g15["q_x_main"] == 5, g15["buy_date"]) if len(g15) > 10 else (np.nan, np.nan)
                rows.append(f"| {h} | {k} | {len(g1):,} | {rate(g1['UP'].mean())} | {rate(g1[g1['q_x_main']==5]['UP'].mean())} | {rate(g1[g1['q_x_main']==1]['UP'].mean())} | {da*100:+.1f}pt ({tf(ta)}) | {len(g2):,} | {pct(g2['r_close'].mean())} | {pct(m5)} ({tf(t5)}) | {pct((q5['r_close']-q5['cost_rt']).mean())} | {pct(d15)} ({tf(t15)}) |")
        return "\n".join(rows)
    for by, lab, order in [("CurPerType", "四半期種別", ["1Q", "2Q", "3Q"]), ("size", "売買代金(開示前20営業日の中央値)", SIZE_LABELS),
                           ("cap", "時価総額(開示前営業日)", CAP_LABELS), ("year", "開示年", None), ("simul", "その短信での同時修正(営業利益予想)", ["none", "up", "down"]),
                           ("b_main_src", "基準の出どころ", ["自社過去", "業種", "25/50/75"])]:
        A(f"### {lab}別\n"); A(breakdown(by, order)); A("")
    A("### ストップ高の日に買いが当たる件数(仕様外の確認)\n")
    for h in halves:
        d = ev[(ev["half"] == h) & ev["r_close"].notna()]
        u = d[d["ul_buy"] == True]
        q5 = d[d["q_x_main"] == 5]; q5n = q5[q5["ul_buy"] != True]
        A(f"- {h}: 買いの日がストップ高(UL=1)だったのは {len(u):,}/{len(d):,} 件。Q5 では {int((q5['ul_buy']==True).sum()):,}/{len(q5):,} 件、これを除いた Q5 の平均超過 {pct(q5n['r_close'].mean())}(コスト控除後 {pct((q5n['r_close']-q5n['cost_rt']).mean())})。")
    A("")

    A("## E. 対照(60日モメンタム、決算初日反応)と、進捗率が足すもの\n")
    for s in ["mom60", "react"]:
        for h in halves:
            d1 = ev[(ev["half"] == h) & ev["has_next"]]; d2 = ev[(ev["half"] == h) & ev["r_close"].notna()]
            A(f"### {SIG[s]} — {h}\n"); A(h1_table(d1, "q_" + s)); A("\n" + h1_tests(d1, "q_" + s) + "\n"); A(h2_table(d2, "q_" + s)); A("\n" + h2_tests(d2, "q_" + s) + "\n")
    A("### 同時回帰(説明変数は決算期内の百分位 −0.5。係数は「最下位→最上位」の差に相当)\n")
    A("| 期間 | 目的変数 | 件数 | x_main (t) | C1 モメンタム (t) | C2 初日反応 (t) | x_main 単独 (t) |\n|---|---|---:|---:|---:|---:|---:|")
    for h in halves:
        for yc, lab, cl, sub in [("UP", "上方修正(確率)", "DiscDate", "has_next"), ("r_close", "保有超過リターン", "buy_date", None)]:
            d = ev[ev["half"] == h]
            d = d[d["has_next"]] if sub else d[d["r_close"].notna()]
            d = d.dropna(subset=["rk_x_main", "rk_mom60", "rk_react"])
            y = d[yc].astype(float)
            X = np.column_stack([np.ones(len(d)), d["rk_x_main"], d["rk_mom60"], d["rk_react"]])
            b, t, n = cl_ols(y, X, d[cl])
            b1, t1, _ = cl_ols(y, X[:, :2], d[cl])
            f = (lambda v: f"{v*100:+.1f}pt") if yc == "UP" else pct
            A(f"| {h} | {lab} | {n:,} | {f(b[1])} ({tf(t[1])}) | {f(b[2])} ({tf(t[2])}) | {f(b[3])} ({tf(t[3])}) | {f(b1[1])} ({tf(t1[1])}) |")
    A("\n### 対照の上位半分/下位半分の中での x_main Q5 − Q1\n")
    A("| 期間 | 条件 | 上方修正率 Q5−Q1 (t) | 件数 | 保有超過 Q5−Q1 (t) | 件数 |\n|---|---|---:|---:|---:|---:|")
    for h in halves:
        for s, lab in [("rk_mom60", "モメンタム"), ("rk_react", "初日反応")]:
            for hi in [True, False]:
                d = ev[(ev["half"] == h) & ((ev[s] > 0) == hi) & ev[s].notna() & ev["q_x_main"].isin([1, 5])]
                d1 = d[d["has_next"]]; d2 = d[d["r_close"].notna()]
                a1, t1 = diff_t(d1["UP"].astype(float), d1["q_x_main"] == 5, d1["DiscDate"])
                a2, t2 = diff_t(d2["r_close"], d2["q_x_main"] == 5, d2["buy_date"])
                A(f"| {h} | {lab} {'上位半分' if hi else '下位半分'} | {a1*100:+.1f}pt ({tf(t1)}) | {len(d1):,} | {pct(a2)} ({tf(t2)}) | {len(d2):,} |")
    A("")
    out = ROOT / "reports" / "progress-revision-v1.md"
    out.write_text("\n".join(L) + "\n")
    print("wrote", out, "halves", halves)


if __name__ == "__main__":
    main()
