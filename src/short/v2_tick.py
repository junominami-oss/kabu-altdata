"""short-v2 後付けの点検(試行に数えない): 仮定のスプレッド(片道 0.5/0.3/0.1%)と、呼値の単位から決まる最小の片道コスト(半呼値÷株価)の比較。

  python3 -m src.short.v2_tick   → 標準出力と data/short/v2/tick.json
呼値は通常銘柄の表(3,000円以下 1円、5,000円以下 5円、3万円以下 10円、5万円以下 50円…)。TOPIX500 等の細かい呼値は区別していないので、
大型株(主に10億円以上の区分)では過大。板の気配が1呼値より広い場合は過小。建てた日の調整前終値で判定し、建て・手仕舞いの2回分として年率に直す
(週次の等金額への戻しの分は入れていない)。
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .panel import Panel, SH
from .lib import COST_VALS

EDGES = np.array([3000, 5000, 30000, 50000, 300000, 500000, 3e6, 5e6, 3e7, 5e7])
TICKS = np.array([1, 5, 10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000], float)
PER = {"調整 2018〜2021": ("2018-01-01", "2021-12-31"), "確認 2022〜2024": ("2022-01-01", "2024-12-31"), "最終 2025〜2026": ("2025-01-01", "2026-12-31")}


def half_tick_pct(px):
    px = np.asarray(px, float)
    return 0.5 * TICKS[np.searchsorted(EDGES, px, side="left")] / px


def main():
    p = Panel(); C = p["C"]; band = np.digitize(np.nan_to_num(p["TV20"]), [1e8, 1e9])
    out = {}
    for nm in ["B2_tk", "B2_all", "T_tk", "T_all", "B2_cap1000", "T_cap1000"]:
        tr = pd.read_parquet(SH / "v2" / "runs" / f"{nm}.trades.parquet")
        px = C[tr["e_d"].values, tr["j"].values]; b = band[tr["e_d"].values, tr["j"].values]
        tr["ht"] = half_tick_pct(px); tr["ac"] = COST_VALS[b]; tr["band"] = b; tr["px"] = px
        tr["extra"] = np.maximum(tr["ht"] - tr["ac"], 0.0)
        for q, (a, z) in PER.items():
            y = tr[(tr["e_date"] >= a) & (tr["e_date"] <= z)]; yrs = (min(pd.Timestamp(z), tr["x_date"].max()) - pd.Timestamp(a)).days / 365.25
            o = dict(n=len(y), share_over=float((y["ht"] > y["ac"]).mean()), share_px_under100=float((y["px"] < 100).mean()), median_ht=float(y["ht"].median()),
                     assumed_per_year=float((2 * y["w"] * y["ac"]).sum() / yrs), tickfloor_per_year=float((2 * y["w"] * np.maximum(y["ht"], y["ac"])).sum() / yrs),
                     extra_per_year=float((2 * y["w"] * y["extra"]).sum() / yrs),
                     by_band={["lo", "mid", "hi"][k]: dict(share_over=float((y[y["band"] == k]["ht"] > y[y["band"] == k]["ac"]).mean()), median_ht=float(y[y["band"] == k]["ht"].median())) for k in range(3)})
            out[f"{nm}|{q}"] = o
            print(nm, q, f"建玉 {o['n']:,}  半呼値>仮定の割合 {o['share_over']*100:.1f}%  株価100円未満 {o['share_px_under100']*100:.1f}%  半呼値の中央値 {o['median_ht']*100:.3f}%  "
                  f"仮定(建て+手仕舞い)年 {o['assumed_per_year']*100:.1f}% → 半呼値を下限にすると {o['tickfloor_per_year']*100:.1f}%(+{o['extra_per_year']*100:.1f})  "
                  + " ".join(f"{k}: {v['share_over']*100:.0f}%/{v['median_ht']*100:.2f}%" for k, v in o["by_band"].items()))
    (SH / "v2" / "tick.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
