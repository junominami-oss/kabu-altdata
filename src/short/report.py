"""short-v1 の集計表。 python3 -m src.short.report → reports/short-v1.tables.md(自動生成)。計算済みの data/short/runs/ を読むだけ。"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .panel import SH, ROOT, JQ, Panel

RUNS = SH / "runs"
PER = {"調整 2017〜2021": ("2017-01-01", "2021-12-31"), "確認 2022〜2024": ("2022-01-01", "2024-12-31"), "最終 2025〜2026": ("2025-01-01", "2026-12-31")}
PER2 = dict(PER, **{"2022〜2026 通し": ("2022-01-01", "2026-12-31"), "全期間": ("2017-01-01", "2026-12-31")})
EPI = {"2020-02-21〜03-19 急落": ("2020-02-21", "2020-03-19"), "2020-03-23〜06-30 反発": ("2020-03-23", "2020-06-30"),
       "2020-11-02〜2021-03-31": ("2020-11-02", "2021-03-31"), "2024-08-01〜08-09": ("2024-08-01", "2024-08-09"),
       "2025-04-01〜04-30": ("2025-04-01", "2025-04-30"), "2025-01〜2026-12 上昇局面": ("2025-01-01", "2026-12-31")}
BAND = ["1億円未満", "1〜10億円", "10億円以上"]
_names = None


def pct(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.{nd}f}%"


def name_of(code):
    global _names
    if _names is None:
        m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "CoName"]).sort_values("Date").drop_duplicates("Code", keep="last")
        _names = dict(zip(m["Code"], m["CoName"]))
    return f"{str(code)[:4]} {_names.get(code, '')}"


def load(name):
    return pd.read_parquet(RUNS / f"{name}.daily.parquet"), pd.read_parquet(RUNS / f"{name}.trades.parquet")


def weekly(df):
    iso = df["date"].dt.isocalendar()
    return (1 + df["ret"]).groupby([iso["year"].values, iso["week"].values]).prod() - 1, df.groupby([iso["year"].values, iso["week"].values])["date"].last()


def stats(df, tr, a, b):
    x = df[(df["date"] >= a) & (df["date"] <= b)]
    if len(x) < 20:
        return None
    yrs = len(x) / 245
    eq = (1 + x["ret"]).cumprod()
    w, wd = weekly(x)
    t = w.mean() / w.std(ddof=1) * np.sqrt(len(w))
    dd = (eq / eq.cummax() - 1).min()
    iw = w.idxmin()
    o = dict(ann=eq.iloc[-1] ** (1 / yrs) - 1, t=t, dd=dd, nw=len(w), worst_w=w.min(), worst_w_date=wd.loc[iw].date(),
             n_s=x["n_s"].mean(), n_l=x["n_l"].mean(), g_s=x["g_s"].mean(), g_l=x["g_l"].mean(),
             pnl_s=x["pnl_s"].sum() / yrs, pnl_l=x["pnl_l"].sum() / yrs, pnl_h=x["pnl_h"].sum() / yrs,
             spread=x["spread"].sum() / yrs, borrow=x["borrow"].sum() / yrs, div=x["div"].sum() / yrs, vol=x["ret"].std() * np.sqrt(245))
    if len(tr):
        y = tr[(tr["e_date"] >= a) & (tr["e_date"] <= b)]
        o["n_tr"] = len(y); o["n_tr_s"] = int((y["side"] == "S").sum())
        ys = y[y["side"] == "S"]
        if len(ys):
            k = ys["contrib"].idxmin(); r = ys.loc[k]
            o["worst_pos"] = f"{name_of(r['code'])}({r['e_date'].date()}→{r['x_date'].date()}、建玉の損益 {pct(r['ret'], 1)}、資金への影響 {pct(r['contrib'])})"
            o["stops"] = int((ys["why"] == 2).sum())
    else:
        o["n_tr"] = 0; o["n_tr_s"] = 0
    return o


def cell(o):
    return "—" if o is None else f"{pct(o['ann'])}(t {o['t']:.1f})/ DD {pct(o['dd'], 1)}"


def table(W, title, names, per=PER2):
    W(f"\n{title}\n"); W("| 版 | " + " | ".join(per) + " |"); W("|---|" + "---|" * len(per))
    for lab, nm in names:
        try:
            df, tr = load(nm)
        except FileNotFoundError:
            continue
        W(f"| {lab} | " + " | ".join(cell(stats(df, tr, a, b)) for a, b in per.values()) + " |")


def detail(W, nm, lab):
    df, tr = load(nm)
    W(f"\n**{lab}(`{nm}`)の内訳**\n")
    W("| 期間 | 控除後年率 | 週次 t(週数) | 年率ボラ | 最大DD | 最悪の週 | 売りの損益(年率) | 買い/TOPIX の損益 | スプレッド | 貸株料 | 配当(純支払) | 平均銘柄数 売/買 | 平均建玉比率 売/買 | 建てた件数 | 損切り件数 |")
    W("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p, (a, b) in PER2.items():
        o = stats(df, tr, a, b)
        if o is None:
            continue
        W(f"| {p} | {pct(o['ann'])} | {o['t']:.2f}({o['nw']}) | {pct(o['vol'], 1)} | {pct(o['dd'], 1)} | {pct(o['worst_w'], 1)}({o['worst_w_date']}) | {pct(o['pnl_s'])} | {pct(o['pnl_l'] + o['pnl_h'])} | "
          f"{pct(-o['spread'])} | {pct(-o['borrow'])} | {pct(-o['div'])} | {o['n_s']:.0f}/{o['n_l']:.0f} | {o['g_s']:.2f}/{o['g_l']:.2f} | {o['n_tr']:,} | {o.get('stops', 0)} |")
    W("\n最悪の1建玉(期間別): " + " / ".join(f"{p}: {stats(df, tr, a, b).get('worst_pos', '—')}" for p, (a, b) in PER.items() if stats(df, tr, a, b)))
    yr = df.groupby(df["date"].dt.year)["ret"].apply(lambda r: (1 + r).prod() - 1)
    W("\n年別(控除後): " + " / ".join(f"{y} {pct(v, 1)}" for y, v in yr.items()))
    w, wd = weekly(df); k = w.nsmallest(5)
    W("\n最悪の5週: " + " / ".join(f"{wd.loc[i].date()} {pct(v, 1)}" for i, v in k.items()))
    s = tr[tr["side"] == "S"].nsmallest(5, "contrib")
    W("\n資金への影響が最悪だった売り建玉5件: " + " / ".join(f"{name_of(r.code)} {r.e_date.date()}→{r.x_date.date()} 建玉 {pct(r.ret, 1)}・資金 {pct(r.contrib)}" for r in s.itertuples()))
    s = tr[tr["side"] == "S"].nsmallest(5, "ret")
    W("\n建玉自体の損失が最大だった売り5件: " + " / ".join(f"{name_of(r.code)} {r.e_date.date()}→{r.x_date.date()} {pct(r.ret, 1)}" for r in s.itertuples()))


def epi(W, names):
    W("\n| 版 | " + " | ".join(EPI) + " |"); W("|---|" + "---|" * len(EPI))
    for lab, nm in names:
        try:
            df, _ = load(nm)
        except FileNotFoundError:
            continue
        c = []
        for a, b in EPI.values():
            x = df[(df["date"] >= a) & (df["date"] <= b)]
            eq = (1 + x["ret"]).cumprod()
            c.append(f"{pct(eq.iloc[-1] - 1, 1)}(DD {pct((eq / eq.cummax() - 1).min(), 1)})" if len(x) else "—")
        W(f"| {lab} | " + " | ".join(c) + " |")


def clus(x, g):
    x = np.asarray(x, float); ok = np.isfinite(x); x, g = x[ok], np.asarray(g)[ok]
    if len(x) < 10:
        return np.nan, np.nan, len(x)
    m = x.mean(); s = pd.Series(x - m).groupby(g).sum()
    return m, m / (np.sqrt((s ** 2).sum()) / len(x)), len(x)


def evt_prep(nm, side="S"):
    _, tr = load(nm)
    tr = tr[(tr["side"] == side) & (tr["why"] != 9)].copy()
    sg = 1 if side == "S" else -1
    tr["c_sp"] = tr["c_spread"] / tr["w"]; tr["c_bo"] = tr["c_borrow"] / tr["w"]; tr["c_dv"] = tr["c_div"] / tr["w"]
    tr["net"] = tr["ret"] - tr["c_sp"] - tr["c_bo"] - tr["c_dv"]
    tr["gross_h"] = tr["ret"] + sg * tr["tpx"]; tr["net_h"] = tr["net"] + sg * tr["tpx"]
    return tr


def evt_table(W, title, rows):
    """rows: (ラベル, DataFrame)。期間別に 件数 / 対TOPIX控除前 / 対TOPIX控除後(t) / 売りだけ控除後 / コスト内訳。"""
    W(f"\n{title}\n")
    W("| 区分 | 期間 | 件数 | 平均保有日数 | 対TOPIX 控除前 | **対TOPIX 控除後**(建てた日クラスタ t) | 売買単独 控除後(t) | スプレッド往復 | 貸株料 | 配当 | 損切り |")
    W("|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, tr in rows:
        for p, (a, b) in PER2.items():
            y = tr[(tr["e_date"] >= a) & (tr["e_date"] <= b)]
            if len(y) < 10:
                continue
            m, t, n = clus(y["net_h"], y["e_d"]); m2, t2, _ = clus(y["net"], y["e_d"])
            W(f"| {lab} | {p} | {n:,} | {y['days'].mean():.1f} | {pct(y['gross_h'].mean())} | **{pct(m)}**(t {t:.1f}) | {pct(m2)}(t {t2:.1f}) | {pct(-y['c_sp'].mean())} | {pct(-y['c_bo'].mean())} | {pct(-y['c_dv'].mean())} | {int((y['why'] == 2).sum())} |")


def main():
    out = []; W = out.append
    W("# short-v1 集計表(自動生成: `python3 -m src.short.report`)\n")
    W("各セル: コスト控除後の年率(週次リターンの t)/ 期間内の最大ドローダウン。重みは自己資金比、売り建て総額の上限は自己資金の1倍。仕様は docs/experiments.md の short-v1 節。\n")
    # ---- 0. 空売り可能銘柄
    u = pd.DataFrame(json.loads((SH / "s12_universe.json").read_text())); u["date"] = pd.to_datetime(u["date"])
    W("## 0. 空売り可能銘柄の割合(ml-v2 の有効行、週末ごとの平均)\n")
    W("| 期間 | 有効行の銘柄数 | 貸借 | 制度信用以上 | スコア最下位10%のうち貸借 | 最上位10%のうち貸借 | 貸借割合: 1億円未満 / 1〜10億円 / 10億円以上 | 全銘柄の最下位10%の構成(同) | 貸借内の最下位10%の構成(同) | 貸借のうち逆日歩フラグ |")
    W("|---|---|---|---|---|---|---|---|---|---|")
    for p, (a, b) in PER.items():
        x = u[(u["date"] >= a) & (u["date"] <= b)]
        W(f"| {p} | {x['n'].mean():.0f} | {x['tk'].mean():.0f}({(x['tk'] / x['n']).mean() * 100:.0f}%) | {x['sd'].mean():.0f}({(x['sd'] / x['n']).mean() * 100:.0f}%) | {x['d1_tk'].mean() * 100:.0f}% | {x['d10_tk'].mean() * 100:.0f}% | "
          f"{x['tk_lo'].mean() * 100:.0f}% / {x['tk_mid'].mean() * 100:.0f}% / {x['tk_hi'].mean() * 100:.0f}% | {x['d1_lo'].mean() * 100:.0f}% / {x['d1_mid'].mean() * 100:.0f}% / {x['d1_hi'].mean() * 100:.0f}% | "
          f"{x['d1tk_lo'].mean() * 100:.0f}% / {x['d1tk_mid'].mean() * 100:.0f}% / {x['d1tk_hi'].mean() * 100:.0f}% | {x['gy_in_tk'].mean() * 100:.0f}% |")
    # ---- S1 / S2
    S1 = [("**S1 主: 貸借・下位10%売り+TOPIX買い**", "S1_main"), ("制度信用以上なら売れると仮定", "S1_seido"), ("逆日歩の恐れ除外", "S1_gy"), ("損切り(+20%)あり", "S1_stop"),
          ("逆日歩除外+損切り", "S1_gy_stop"), ("10億円以上のみ", "S1_hi"), ("1〜10億円のみ", "S1_mid"), ("1億円未満のみ", "S1_lo"), ("売りだけ(TOPIX なし、参考)", "S1_nohedge"),
          ("仮想: 貸借かどうか無視して全銘柄の下位10%(売れない銘柄を含む)", "S1_allvirtual"),
          ("資金100万円・10銘柄", "S1_cap100"), ("同・損切りあり", "S1_cap100_stop"), ("資金1,000万円・20銘柄", "S1_cap1000"), ("同・損切りあり", "S1_cap1000_stop")]
    W("\n## 1. S1 モデル下位の空売り+TOPIX買い"); table(W, "", S1)
    for nm, lab in [("S1_main", "S1 主"), ("S1_hi", "S1 10億円以上"), ("S1_stop", "S1 損切りあり"), ("S1_gy", "S1 逆日歩除外"), ("S1_cap100", "S1 資金100万円"), ("S1_cap1000", "S1 資金1,000万円")]:
        detail(W, nm, lab)
    S2 = [("**S2 主(i): 貸借内の上位10%買い+下位10%売り**", "S2_tk"), ("**S2 主(ii): 全銘柄の上位10%買い+貸借の下位10%売り**", "S2_all"), ("(i) 制度信用以上", "S2_tk_seido"),
          ("(i) 逆日歩除外", "S2_tk_gy"), ("(i) 損切りあり", "S2_tk_stop"), ("(i) 10億円以上のみ", "S2_hi"), ("参考: 買いだけ(貸借内、TOPIX を引かない絶対リターン)", "S2_longonly_tk"),
          ("参考: 買いだけ(全銘柄、同)", "S2_longonly_all"),
          ("後付け: 資金100万円・売り10+買い10", "S2_cap100"), ("同・損切りあり", "S2_cap100_stop"), ("後付け: 資金1,000万円・売り20+買い20", "S2_cap1000"), ("同・損切りあり", "S2_cap1000_stop")]
    W("\n## 2. S2 モデルのロング・ショート"); table(W, "", S2)
    for nm, lab in [("S2_tk", "S2 (i)"), ("S2_all", "S2 (ii)"), ("S2_hi", "S2 10億円以上"), ("S2_tk_gy", "S2 (i) 逆日歩除外"), ("S2_cap100", "S2 資金100万円(後付け)"), ("S2_cap1000", "S2 資金1,000万円(後付け)"), ("S2_cap1000_stop", "S2 資金1,000万円・損切り(後付け)")]:
        detail(W, nm, lab)
    # ---- S3
    W("\n## 3. S3 決算またぎの空売り(予測日ベース)")
    if (SH / "s3_meta.json").exists():
        W("\n予測行の内訳: `" + json.dumps(json.loads((SH / "s3_meta.json").read_text()), ensure_ascii=False) + "`")
        S3 = [("**S3 主: 貸借の下位2割売り+TOPIX買い**", "S3_main"), ("**上位2割買い(全銘柄)との組み合わせ**", "S3_ls"), ("制度信用以上", "S3_seido"), ("逆日歩除外", "S3_gy"),
              ("損切りあり", "S3_stop"), ("10億円以上のみ", "S3_hi"), ("売りだけ(参考)", "S3_nohedge")]
        table(W, "ポートフォリオ(毎日の新規で空き枠を等分、1銘柄5%上限)", S3)
        for nm, lab in [("S3_main", "S3 主"), ("S3_ls", "S3 組み合わせ")]:
            detail(W, nm, lab)
        tin = pd.read_parquet(SH / "s3_trades_in.parquet")[["jj", "e", "stat", "band", "tanshin_kind"]].drop_duplicates(["jj", "e"])
        e = evt_prep("S3_evt").merge(tin, left_on=["j", "e_d"], right_on=["jj", "e"], how="left")
        rows = [("貸借・下位2割 売り", e)] + [(f"　{BAND[k]}", e[e["band"] == k]) for k in (2, 1, 0)] + [(f"　{s}", e[e["stat"] == s]) for s in ["予測日に発表", "遅れて発表", "時間切れ"]]
        rows += [("制度信用以上", evt_prep("S3_evt_seido")), ("逆日歩除外", evt_prep("S3_evt_gy")), ("仮想: 全銘柄の下位2割", evt_prep("S3_evt_allvirtual")),
                 ("参考: 実際の発表日を知っている場合(貸借)", evt_prep("S3_evt_actualdate")), ("買い側: 全銘柄の上位2割(対TOPIX)", evt_prep("S3_evt", "L"))]
        evt_table(W, "1件あたり(容量の上限なし、建てられた全件)", rows)
    # ---- S4
    W("\n## 4. S4 低進捗(Q1)の空売り")
    S4 = [("**S4 主: 貸借の Q1 売り+TOPIX買い**", "S4_main"), ("**Q5 買い(全銘柄)との組み合わせ**", "S4_ls"), ("制度信用以上", "S4_seido"), ("逆日歩除外", "S4_gy"), ("損切りあり", "S4_stop"),
          ("10億円以上のみ", "S4_hi"), ("売りだけ(参考)", "S4_nohedge")]
    table(W, "ポートフォリオ(1件0.5%、合計100%上限)", S4)
    for nm, lab in [("S4_main", "S4 主"), ("S4_ls", "S4 組み合わせ")]:
        detail(W, nm, lab)
    tin = pd.read_parquet(SH / "s4_in.parquet")[["jj", "e", "band", "CurPerType"]].drop_duplicates(["jj", "e"])
    e = evt_prep("S4_evt").merge(tin, left_on=["j", "e_d"], right_on=["jj", "e"], how="left")
    rows = [("貸借・Q1 売り", e)] + [(f"　{BAND[k]}", e[e["band"] == k]) for k in (2, 1, 0)] + [(f"　{q}", e[e["CurPerType"] == q]) for q in ["1Q", "2Q", "3Q"]]
    rows += [("制度信用以上", evt_prep("S4_evt_seido")), ("逆日歩除外", evt_prep("S4_evt_gy")), ("損切りあり", evt_prep("S4_evt_stop")), ("仮想: 全銘柄の Q1", evt_prep("S4_evt_allvirtual")),
             ("買い側: 全銘柄の Q5(対TOPIX)", evt_prep("S4_evt", "L"))]
    evt_table(W, "1件あたり(容量の上限なし)", rows)
    # ---- S5
    W("\n## 5. S5 下方修正後の空売り")
    for h in (5, 20, 60):
        S5 = [(f"**{h}日 主: 貸借・全下方修正 売り+TOPIX買い**", f"S5_h{h}_main"), ("制度信用以上", f"S5_h{h}_seido"), ("逆日歩除外", f"S5_h{h}_gy"), ("損切りあり", f"S5_h{h}_stop"),
              ("10億円以上のみ", f"S5_h{h}_hi"), ("売りだけ(参考)", f"S5_h{h}_nohedge")]
        table(W, f"ポートフォリオ {h}日保有(1件{'0.5' if h == 60 else '1'}%、合計100%上限)", S5)
    detail(W, "S5_h20_main", "S5 20日 主"); detail(W, "S5_h60_main", "S5 60日"); detail(W, "S5_h5_main", "S5 5日")
    tin = pd.read_parquet(SH / "s5_in.parquet")[["jj", "e", "band", "bucket", "via"]].drop_duplicates(["jj", "e"])
    for h in (5, 20, 60):
        e = evt_prep(f"S5_h{h}_evt").merge(tin, left_on=["j", "e_d"], right_on=["jj", "e"], how="left")
        rows = [(f"{h}日: 貸借・全下方修正", e)] + [(f"　{BAND[k]}", e[e["band"] == k]) for k in (2, 1, 0)] + [(f"　修正率 {q}", e[e["bucket"] == q]) for q in ["−30%以下", "−30〜−10%", "−10%超"]]
        rows += [(f"　{v}", e[e["via"] == v]) for v in ["修正開示のみ", "短信内のみ", "同時(短信+修正開示)"]]
        rows += [("制度信用以上", evt_prep(f"S5_h{h}_evt_seido")), ("逆日歩除外", evt_prep(f"S5_h{h}_evt_gy")), ("損切りあり", evt_prep(f"S5_h{h}_evt_stop")), ("仮想: 全銘柄", evt_prep(f"S5_h{h}_evt_allvirtual"))]
        evt_table(W, f"1件あたり {h}日保有(容量の上限なし)", rows)
    # ---- 局面
    W("\n## 6. 個別局面(期間内の累積リターンと期間内の最大DD、コスト控除後)")
    epi(W, [("S1 主", "S1_main"), ("S1 損切りあり", "S1_stop"), ("S1 10億円以上", "S1_hi"), ("S1 売りだけ", "S1_nohedge"), ("S1 資金100万円", "S1_cap100"), ("S1 資金1,000万円", "S1_cap1000"),
            ("S2 (i)", "S2_tk"), ("S2 (ii)", "S2_all"), ("S2 10億円以上", "S2_hi"), ("S2 資金100万円(後付け)", "S2_cap100"), ("S2 資金1,000万円(後付け)", "S2_cap1000"), ("S3 主", "S3_main"), ("S3 組み合わせ", "S3_ls"), ("S4 主", "S4_main"), ("S4 組み合わせ", "S4_ls"), ("S4 売りだけ", "S4_nohedge"),
            ("S5 20日 主", "S5_h20_main"), ("S5 60日", "S5_h60_main"), ("S5 20日 売りだけ", "S5_h20_nohedge")])
    p = Panel(); tp = pd.Series(p["TPX"], index=p.cal)
    W("\nTOPIX(配当なし): " + " / ".join(f"{k} {pct(tp[a:b].iloc[-1] / tp[a:b].iloc[0] - 1, 1)}" for k, (a, b) in EPI.items()))
    (ROOT / "reports" / "short-v1.tables.md").write_text("\n".join(out) + "\n")
    print("written", len(out))


if __name__ == "__main__":
    main()
