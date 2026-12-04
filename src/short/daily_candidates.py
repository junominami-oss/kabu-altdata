"""short-v1: 売り候補・買い候補の一覧(参考値。発注は一切しない)。

  python3 -m src.short.daily_candidates [--set base|J] [--top 40]
前提: `python3 -m src.ml.daily_scores` で data/ml/daily/<日付>_<set>.csv が出来ていること(読むだけ)。
       data/jquants(日足・銘柄一覧)と data/short/margin.parquet(週次信用残)が更新済みで、`python3 -m src.short.panel` を流してあること。
出力: reports/short-daily.md(上書き)、data/short/daily/<日付>_<set>.csv

規則は検証 S2 と同じ(週の最終営業日のスコアで判断、翌営業日の引けで約定を想定):
  売り候補 = 貸借銘柄(最新の月初一覧で Mrgn=2)の中で20日スコア最下位10%。保有中の銘柄は最下位30%から外れたら買い戻し。
  買い候補 = (i) 貸借銘柄の中で最上位10% / (ii) 全銘柄の最上位10%。上位30%から外れたら売り。
注意欄: 逆日歩の恐れ(制度信用の買い残÷売り残 < 1.5)、権利落ちが20営業日以内(予想配当)、直近の値動き(前日比 −10%以下は空売り価格規制で翌日まで新規売り不可)。
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from .panel import Panel, SH, ROOT, JQ

ML = ROOT / "data" / "ml"
BAND = ["1億円未満", "1〜10億円", "10億円以上"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="base"); ap.add_argument("--top", type=int, default=40); a = ap.parse_args()
    files = sorted((ML / "daily").glob(f"*_{a.set}.csv"))
    if not files:
        raise SystemExit("data/ml/daily に日次スコアが無い。先に python3 -m src.ml.daily_scores を流す")
    f = files[-1]; day = pd.Timestamp(f.name[:8])
    sc = pd.read_csv(f, dtype={"code": str})
    p = Panel()
    t = int(np.searchsorted(p.cal.values, np.datetime64(day), side="right")) - 1
    stale = (day - p.cal[t]).days
    ci = pd.Index(p.codes).get_indexer(sc["code"] + "0")
    sc = sc[ci >= 0].copy(); ci = ci[ci >= 0]
    sc["mrgn"] = p["MR"][t, ci]; sc["gy"] = p["GY"][t, ci]; sc["mgn_ok"] = p["MGN_OK"][t, ci]
    sc["close"] = p["C"][t, ci]; sc["ret1"] = p["R"][t, ci]; sc["tv20"] = p["TV20"][t, ci]
    sc["band"] = np.digitize(np.nan_to_num(sc["tv20"].values), [1e8, 1e9])
    # 今後20営業日以内の権利落ち(予想配当。暦が先まで無いので基準日ベースで概算)
    dv = pd.read_parquet(SH / "div_events.parquet")
    fut = dv[(dv["rec"] > day) & (dv["rec"] <= day + pd.Timedelta(days=30))].groupby("Code")["rec"].min()
    f2 = pd.read_parquet(JQ / "fins_summary.parquet", columns=["Code", "DiscDate", "CurFYEn", "FDiv2Q", "FDivFY"])
    f2["CurFYEn"] = pd.to_datetime(f2["CurFYEn"], errors="coerce"); f2 = f2.sort_values("DiscDate").drop_duplicates("Code", keep="last")
    nxt = {}
    for r in f2.itertuples():
        if pd.isna(r.CurFYEn):
            continue
        for rec, amt in [(r.CurFYEn - pd.DateOffset(months=6) + pd.offsets.MonthEnd(0), r.FDiv2Q), (r.CurFYEn, r.FDivFY)]:
            if day < rec <= day + pd.Timedelta(days=30) and pd.notna(amt) and float(amt) > 0:
                nxt[r.Code] = (rec, float(amt))
    sc["exdiv"] = [(f"{nxt[c + '0'][0]:%m/%d} 基準 {nxt[c + '0'][1]:g}円" if c + "0" in nxt else ("あり" if c + "0" in fut.index else "")) for c in sc["code"]]
    tk = sc[sc["mrgn"] == 2].copy()
    tk["pct_tk"] = tk["score20"].rank(pct=True)
    sc["pct_all"] = sc["score20"].rank(pct=True)
    sc = sc.merge(tk[["code", "pct_tk"]], on="code", how="left")
    sc["sell_new"] = sc["pct_tk"] <= 0.10; sc["sell_keep"] = sc["pct_tk"] <= 0.30
    sc["buy_tk_new"] = sc["pct_tk"] > 0.90; sc["buy_tk_keep"] = sc["pct_tk"] > 0.70
    sc["buy_all_new"] = sc["pct_all"] > 0.90; sc["buy_all_keep"] = sc["pct_all"] > 0.70
    (SH / "daily").mkdir(parents=True, exist_ok=True)
    sc.to_csv(SH / "daily" / f"{day:%Y%m%d}_{a.set}.csv", index=False)

    def note(r):
        n = []
        if r.gy:
            n.append("逆日歩の恐れ")
        if not r.mgn_ok:
            n.append("信用残データなし")
        if r.exdiv:
            n.append(f"権利落ち近い({r.exdiv})")
        if r.ret1 <= -0.10:
            n.append("前日比−10%以下(翌日まで新規売り不可の想定)")
        return "、".join(n)

    def tab(d, W, short):
        W("| コード | 銘柄 | 業種 | 20日スコア | 順位(百分位) | 終値 | 100株の金額 | 売買代金20日平均 | 注意 |"); W("|---|---|---|---|---|---|---|---|---|")
        for r in d.itertuples():
            pc = r.pct_tk if short else r.pct_all
            W(f"| {r.code} | {r.name} | {r.sector} | {r.score20:+.3f} | {pc * 100:.1f} | {r.close:,.0f} | {r.close * 100 / 1e4:,.1f}万円 | {r.tv20 / 1e8:,.1f}億円({BAND[r.band]}) | {note(r) if short else (r.exdiv and '権利落ち近い')} |")

    out = []; W = out.append
    W(f"# 売り候補・買い候補(参考値。{day:%Y-%m-%d} の引け時点のスコア、モデル {a.set})\n")
    W("**これは検証中の規則が出す参考値で、売買の推奨ではない。実際の発注は一切していない。** 規則は `reports/short-v1.md` の S2(モデルのロング・ショート)。"
      "S2 は過去検証(2017〜2026)で関門1・2を仮定どおりのコストでは通ったが、スプレッドの仮定を2倍にすると消える。逆日歩・在庫・約定は未確認(関門4=模擬取引で確かめる段階)。\n")
    if stale > 0:
        W(f"**注意: J-Quants の日足が {p.cal[t]:%Y-%m-%d} までしか無い(スコアの日付と {stale} 日ずれ)。panel を作り直すこと。**\n")
    W(f"- スコアのある銘柄 {len(sc):,}、うち貸借 {len(tk):,}({len(tk) / len(sc) * 100:.0f}%)。売り候補(貸借内の最下位10%){int(sc['sell_new'].sum())} 銘柄、うち逆日歩の恐れ {int((sc['sell_new'] & sc['gy']).sum())}、10億円以上 {int((sc['sell_new'] & (sc['band'] == 2)).sum())}。")
    W(f"- 買い候補: 貸借内の最上位10% {int(sc['buy_tk_new'].sum())} 銘柄、全銘柄の最上位10% {int(sc['buy_all_new'].sum())} 銘柄。")
    W("- 想定約定は翌営業日の引け。売りはストップ安の日・前日比−10%以下の日とその翌日は建てない。買い戻しはストップ高の日はできず翌日に持ち越す。全銘柄の一覧(保有継続の判定つき)は `data/short/daily/` の CSV。\n")
    W(f"## 売り候補(貸借銘柄、スコアの低い順、上位 {a.top})\n"); tab(sc[sc["sell_new"]].sort_values("score20").head(a.top), W, True)
    W(f"\n## 売り候補のうち売買代金10億円以上(スコアの低い順、上位 {a.top})\n"); tab(sc[sc["sell_new"] & (sc["band"] == 2)].sort_values("score20").head(a.top), W, True)
    W(f"\n## 買い候補(全銘柄、スコアの高い順、上位 {a.top})\n"); tab(sc[sc["buy_all_new"]].sort_values("score20", ascending=False).head(a.top), W, False)
    W(f"\n## 買い候補のうち貸借銘柄・売買代金10億円以上(上位 {a.top})\n"); tab(sc[sc["buy_tk_new"] & (sc["band"] == 2)].sort_values("score20", ascending=False).head(a.top), W, False)
    (ROOT / "reports" / "short-daily.md").write_text("\n".join(out) + "\n")
    print("written", day.date(), len(sc), int(sc["sell_new"].sum()))


if __name__ == "__main__":
    main()
