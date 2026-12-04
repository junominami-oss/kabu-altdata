"""対応のある会社の「今四半期の推計売上」と会社計画のずれの一覧(毎月の統計公表後に実行)。

**参考値。** customs-scan v2 の検証(reports/frontier-customs-v2.md)は4つの関門を通っていない。売買の根拠にしない。
対象は src/frontier/customs_map_v2.csv のうち目視の確度が 高・中 の組だけ(統計だけで選んだ組は大半が偽だったため)。
使い方: python -m src.frontier.customs_nowcast  → reports/frontier-customs-nowcast.md
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .common import ROOT
from .customs_scan_lib import JQ, Series, quarters, ym_of


def main() -> None:
    m = pd.read_csv(ROOT / "src" / "frontier" / "customs_map_v2.csv", dtype={"Code": str, "custom": str, "hs": str})
    m = m[m.confidence.isin(["高", "中"])].sort_values("r_star", ascending=False)
    m["grp"] = m.custom + "|" + m.hs.str[:4]
    m = m.drop_duplicates(["Code", "grp"]).groupby("Code").head(3)
    SS = [Series(), Series(202409, 3)]
    q = quarters()
    fo = pd.read_parquet(JQ / "forecast_obs.parquet", columns=["Code", "fy_end", "consolidated", "ts", "sales"])
    last_m = SS[0].T - 1
    rows = []
    for code, mm in m.groupby("Code"):
        keys = (mm.custom + "|" + mm.hs).tolist()
        S = next((s for s in SS if all(k in s.kidx.index for k in keys)), None)
        if S is None:
            continue
        js, lags = [int(S.kidx[k]) for k in keys], mm.lag.astype(int).tolist()
        d = q[(q.Code == code) & q.q_sales.notna()].sort_values("t")
        if d.empty:
            continue
        last = d.iloc[-1]
        t_cur = int(last.t) + 3
        hist = d[d.g.notna() & (d.t >= 15)]
        hx = np.array([S.combo_x(js, lags, int(t)) for t in hist.t])
        ok = np.isfinite(hx)
        if ok.sum() < 8:
            continue
        b = float(np.clip(np.cov(hx[ok], hist.g.values[ok])[0, 1] / np.var(hx[ok], ddof=1), 0, 2))
        a = float(hist.g.values[ok].mean() - b * hx[ok].mean())
        r = float(np.corrcoef(hx[ok], hist.g.values[ok])[0, 1])
        cur, base, nm = S.combo(js, lags, t_cur, avail=last_m)
        if nm < 1 or cur <= 0 or base <= 0:
            continue
        x = float(np.clip(np.log(cur / base), -1, 1))
        gh = a + b * x
        ly = d[d.t == t_cur - 12]
        est = float(ly.q_sales.iloc[0] * np.exp(gh)) if len(ly) else np.nan
        # 会社計画: 今期の通期売上予想 ÷ 前期の通期実績
        fy = d[d.months == 12]
        g_plan = np.nan
        f = fo[(fo.Code == code) & fo.sales.notna()].sort_values("ts")
        if len(f) and len(fy):
            fl = f.iloc[-1]
            fe = pd.Timestamp(fl.fy_end)
            p = fy[fy.ymend == (fe.year - 1) * 100 + fe.month]
            if len(p) and fl.sales > 0:
                g_plan = float(np.log(fl.sales / p.sales.iloc[0]))
        rows.append({"コード": code[:4], "会社": mm.company.iloc[0], "確度": mm.confidence.iloc[0],
                     "系列": " + ".join(f"{c}×{h}(lag{l})" for c, h, l in zip(mm.custom_name.str.replace("税関", "").str.replace("支署", ""), mm.hs, lags)),
                     "今四半期(期末)": int(ym_of(t_cur)), "使えた月数": nm, "輸出の前年同期比": np.exp(x) - 1, "過去の相関": r, "係数b": b,
                     "推計売上の前年同期比": np.exp(gh) - 1, "推計売上(億円)": est / 1e8, "前四半期の前年同期比": np.exp(last.g) - 1 if np.isfinite(last.g) else np.nan,
                     "会社計画の通期前年比": np.exp(g_plan) - 1 if np.isfinite(g_plan) else np.nan, "ずれ(推計−計画)": gh - g_plan if np.isfinite(g_plan) else np.nan})
    o = pd.DataFrame(rows).sort_values("ずれ(推計−計画)", ascending=False)
    L = ["# 税関官署別の輸出からの売上推計(今四半期)と会社計画のずれ\n",
         f"作成 {dt.date.today()}。輸出統計は {int(ym_of(last_m))} まで。**参考値: この推計は検証(reports/frontier-customs-v2.md)で4つの関門を通っていない。売買の根拠にしない。**\n",
         "- 対象は対応表のうち目視の確度が 高・中 の会社だけ。推計売上の前年同期比 = a + b × 輸出の前年同期比(a, b は過去の全四半期で推定、b は 0〜2)。",
         "- 「ずれ」= 推計売上の前年同期比(対数)− 会社計画の通期売上の前年比(対数)。四半期と通期を比べているので季節の偏りがある会社では目安にしかならない。",
         "- 使えた月数が 1〜2 の行は四半期の途中までの輸出による暫定値。輸出統計は改訂されることがある。決算期変更・会計基準変更のあった会社は前年比が歪む。",
         "- 検証では、確度 高・中 の会社でも未使用期間の当たり方は安定しなかった(集合A・B: 確認期間 t 6.8 / 4.0 → 最終期間 t −0.3 / −0.5)。\n",
         "| " + " | ".join(o.columns) + " |", "|" + "---|" * len(o.columns)]
    pc = {"輸出の前年同期比", "推計売上の前年同期比", "前四半期の前年同期比", "会社計画の通期前年比", "ずれ(推計−計画)"}
    for r in o.itertuples(index=False):
        cells = []
        for c, v in zip(o.columns, r):
            if c in pc:
                cells.append("" if pd.isna(v) else f"{v*100:+.1f}%")
            elif isinstance(v, float):
                cells.append("" if pd.isna(v) else (f"{v:,.0f}" if c == "推計売上(億円)" else f"{v:.2f}"))
            else:
                cells.append(str(v))
        L.append("| " + " | ".join(cells) + " |")
    (ROOT / "reports" / "frontier-customs-nowcast.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
