"""模擬取引の台帳(snapshots/paper/)に、日証金の逆日歩・新規売り停止・注意喚起を日次で付ける。発注はしない。

  python3 -m src.short.paper_jsf     # 前提: python3 -m src.short.paper と python3 -m src.short.jsf の後

paper.py と既存の台帳ファイル(ledger.csv / pnl.csv / positions.csv)は書き換えない。ledger.csv の約定済みの売りから
「申込日 d の引け時点で持っていた売り建玉」を復元し、その日の品貸料率(円/株)÷ 終値 × 建玉の比率を逆日歩として積む。
比率は約定時の weight(その後の値動きによるずれは無視した概算。cap1000 は株数×円で正確)。

日証金のデータは規約上、第三者に見える形で複製できない(docs/data-catalog.md 8節)。リポジトリは公開なので:
- 公開(snapshots/paper/): 台帳ごとの集計だけ。jsf_cost.csv(日次の逆日歩の合計・件数)、jsf_orders.csv(判断ごとの新規売りのうち停止中の件数)、
  reports/short-v3-paper.md。
- 非公開(data/short/jsf/paper/、git 管理外): 銘柄別の明細 position_days.csv、orders.csv(日証金のデータから毎回作り直せる)。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .panel import Panel, SH, ROOT

SNAP = ROOT / "snapshots" / "paper"
JSF = SH / "jsf"
LOC = JSF / "paper"


def main():
    from . import paper
    paper.main()          # 停止の表(判断日の申込分)が jsf の後で初めて揃う日があるので、台帳をここで流し直す(同じ入力なら結果は変わらない)
    led = pd.read_csv(SNAP / "ledger.csv", dtype={"code": str})
    j = pd.read_parquet(JSF / "jsf_daily.parquet")
    j = j[j["market"] == "東証"].copy(); j["code"] = j["code"] + "0"; j["date"] = j["date"].dt.strftime("%Y-%m-%d")
    j = j[j["date"] >= led["decision_date"].min()]
    jdates = sorted(j["date"].unique())
    p = Panel(); cal = p.cal.strftime("%Y-%m-%d"); C = pd.DataFrame(p["C"], index=cal, columns=p.codes).ffill()
    LOC.mkdir(parents=True, exist_ok=True)

    # 1. 新規売りの注文と停止
    o = led[led["action"] == "新規売り"].copy()
    jk = j.set_index(["date", "code"])[["stop_sell", "caution", "restr"]]
    def at(col_date, suffix):
        k = pd.MultiIndex.from_arrays([o[col_date].fillna(""), o["code"]])
        x = jk.reindex(k)
        o[f"jsf_row_{suffix}"] = x["stop_sell"].notna().values
        o[f"stop_{suffix}"] = x["stop_sell"].fillna(False).astype(bool).values; o[f"caution_{suffix}"] = x["caution"].fillna(False).astype(bool).values
        o[f"restr_{suffix}"] = x["restr"].fillna("").values
    at("decision_date", "dec"); at("planned_exec_date", "exec")
    o["exec_known"] = o["planned_exec_date"].isin(jdates)
    o.to_csv(LOC / "orders.csv", index=False)
    g = o.groupby(["decision_date", "planned_exec_date", "book"])
    od = g.agg(n_new_short=("code", "size"), n_jsf_row_dec=("jsf_row_dec", "sum"), n_stop_dec=("stop_dec", "sum"), n_caution_dec=("caution_dec", "sum"),
               w_stop_dec=("weight", lambda w: float(w[o.loc[w.index, "stop_dec"]].sum())),
               exec_known=("exec_known", "max"), n_stop_exec=("stop_exec", "sum"), n_caution_exec=("caution_exec", "sum"),
               w_stop_exec=("weight", lambda w: float(w[o.loc[w.index, "stop_exec"]].sum()))).reset_index()
    od.loc[~od["exec_known"], ["n_stop_exec", "n_caution_exec", "w_stop_exec"]] = np.nan
    od.to_csv(SNAP / "jsf_orders.csv", index=False, float_format="%.6g")

    # 2. 保有中の売り建玉 × 申込日
    ex = led[led["status"] == "約定"]
    ins = ex[ex["action"] == "新規売り"][["book", "code", "exec_date", "weight", "shares"]].rename(columns={"exec_date": "e"})
    outs = ex[ex["action"] == "買い戻し"][["book", "code", "exec_date"]].rename(columns={"exec_date": "x"})
    rows = []
    for r in ins.itertuples():
        xs = outs[(outs["book"] == r.book) & (outs["code"] == r.code) & (outs["x"] > r.e)]["x"]
        x = xs.min() if len(xs) else "9999"
        for d in jdates:
            if r.e <= d < x:
                rows.append((d, r.book, r.code, r.weight, r.shares))
    pdz = pd.DataFrame(rows, columns=["date", "book", "code", "weight", "shares"])
    cols = ["date", "book", "n_short", "n_jsf_row", "n_fee", "n_unpublished", "fee_ret", "fee_yen", "max_fee_ret_1pos", "n_stop", "n_caution", "cum_fee_ret"]
    if len(pdz):
        pdz = pdz.merge(j[["date", "code", "fee", "fee_raw", "max_fee", "restr", "stop_sell", "caution", "lend_bal", "net_bal", "rank"]], on=["date", "code"], how="left")
        pdz["close"] = [C.at[d, c] if (d in C.index and c in C.columns) else np.nan for d, c in zip(pdz["date"], pdz["code"])]
        pdz["fee_pct"] = pdz["fee"] / pdz["close"]; pdz["fee_ret"] = pdz["weight"] * pdz["fee_pct"]; pdz["fee_yen"] = pdz["shares"] * pdz["fee"]
        pdz.to_csv(LOC / "position_days.csv", index=False)
        g = pdz.groupby(["date", "book"])
        ag = g.agg(n_short=("code", "size"), n_jsf_row=("restr", lambda s: int(s.notna().sum())), n_fee=("fee", lambda s: int((s > 0).sum())),
                   n_unpublished=("fee_raw", lambda s: int((s == "").sum())), fee_ret=("fee_ret", "sum"), fee_yen=("fee_yen", "sum"),
                   max_fee_ret_1pos=("fee_ret", "max"), n_stop=("stop_sell", lambda s: int(s.fillna(False).sum())),
                   n_caution=("caution", lambda s: int(s.fillna(False).sum()))).reset_index()
        ag["cum_fee_ret"] = ag.groupby("book")["fee_ret"].cumsum()
    else:
        ag = pd.DataFrame(columns=cols)
    ag[cols].to_csv(SNAP / "jsf_cost.csv", index=False, float_format="%.8g")

    # 3. レポート(集計だけ)
    L = ["# 模擬取引の台帳: 逆日歩・新規売り停止(自動生成 `python3 -m src.short.paper_jsf`)\n",
         f"日証金のデータは申込日 {jdates[-1] if jdates else '—'} まで。発注は一切していない。銘柄別の明細は規約上公開できないので data/short/jsf/paper/(git 管理外)にある。"
         "台帳の損益(pnl.csv)には逆日歩は入っていない。下の fee_ret を引いて読む。"
         "2026-12-05 から台帳は「約定予定日の前日までに分かっている新規売り停止の銘柄は建てない」版なので、下の新規売りは停止中を除いた後の件数(除いた件数は reports/paper-daily.md の 1b)。"
         "したがって「判断日に停止中」は定義上 0 で、「約定日に停止中」が、前日までの情報では分からなかった停止(約定日に始まったもの)の件数になる。\n",
         "## 判断ごとの新規売りと停止(件数)\n",
         "| 判断日 | 想定約定日 | 台帳 | 新規売り | 判断日に停止中 | 判断日に注意喚起 | 約定日に停止中(=実際には売れない) | その比率の合計 |", "|---|---|---|---|---|---|---|---|"]
    for r in od.itertuples():
        L.append(f"| {r.decision_date} | {r.planned_exec_date} | {r.book} | {r.n_new_short} | {int(r.n_stop_dec)} | {int(r.n_caution_dec)} | "
                 f"{'未発表' if pd.isna(r.n_stop_exec) else int(r.n_stop_exec)} | {'—' if pd.isna(r.w_stop_exec) else f'{r.w_stop_exec*100:.2f}%'} |")
    L += ["", "## 台帳ごとの逆日歩(累計)\n", "| 台帳 | 日数 | 売り建玉・日 | うち逆日歩あり | 逆日歩の累計(自己資金比) | 年率換算 | 1日の最大 | 停止中の建玉・日 |", "|---|---|---|---|---|---|---|---|"]
    if len(ag):
        for b, x in ag.groupby("book"):
            L.append(f"| {b} | {len(x)} | {int(x['n_short'].sum())} | {int(x['n_fee'].sum())} | {x['fee_ret'].sum()*100:.3f}% | {x['fee_ret'].mean()*245*100:.2f}% | {x['fee_ret'].max()*100:.3f}% | {int(x['n_stop'].sum())} |")
    else:
        L.append("| (約定済みの売り建玉がまだ無い) | | | | | | | |")
    (ROOT / "reports" / "short-v3-paper.md").write_text("\n".join(L) + "\n")
    print(f"paper_jsf: 注文 {len(o)}行、建玉・日 {len(pdz)}行、日証金 {jdates[-1] if jdates else None} まで")


if __name__ == "__main__":
    main()
