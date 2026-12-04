"""ml-v2 毎日のスコア(上位銘柄の一覧)。**参考値**: 4つの関門を通っていないので、売買の根拠にしない。

手順(株価と開示を更新した後):
  rm -rf data/ml/px && python3 -m src.ml.common      # 価格行列を作り直す
  python3 -m src.ml.features                          # 特徴量(約10分)。J-Quants を使う版は続けて python3 -m src.ml.jq_features
  python3 -m src.ml.daily_scores [--retrain] [--top 30] [--set base|J]
モデルは、その時点でラベルが確定している全期間(週次サンプル)で学習し data/ml/models/ に保存する(--retrain で作り直し)。
出力: reports/ml-daily.md(上書き)と data/ml/daily/<日付>.csv(全銘柄のスコア)。
最終営業日 t の引けまでの情報で作ったスコアで、想定する約定は t+1 の引け。
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from .common import ML, ROOT, HORIZONS, LIQ_LABELS, COST_BINS, week_ends
from .train import Data, feature_list, xs_ret_label, LGB_BASE


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--retrain", action="store_true"); ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--set", default="base", choices=["base", "J"])
    a = ap.parse_args()
    d = Data(); cfg = json.loads((ML / "config.json").read_text())
    strat = json.loads((ML / "strategy.json").read_text()) if (ML / "strategy.json").exists() else {"h": 20, "mode": "buffer"}
    feats = feature_list(None, a.set == "J")
    mdir = ML / "models"; mdir.mkdir(exist_ok=True)
    start = 250 if a.set == "base" else int(np.searchsorted(d.cal.values, np.datetime64("2017-01-01")))
    models = {}
    need = [h for h in HORIZONS if a.retrain or not (mdir / f"{a.set}_h{h}.txt").exists()]
    if need:
        we = week_ends(d.cal); we = we[we >= start]
        X, t, j, m = d.load(we, feats)
        cat = [feats.index("sector")]
        for h in need:
            lab = xs_ret_label(d.label("yn" + str(h), we, m), t)      # 主モデル B2 と同じラベル
            ok = np.isfinite(lab)
            mdl = lgb.train(dict(LGB_BASE, num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data"]),
                            lgb.Dataset(X[ok], lab[ok], categorical_feature=cat), cfg["trees"])
            mdl.save_model(str(mdir / f"{a.set}_h{h}.txt"))
            (mdir / f"{a.set}_h{h}.json").write_text(json.dumps(dict(features=feats, trained_to=str(d.cal[t[ok].max()].date()), rows=int(ok.sum()))))
        del X
    t_last = d.T - 1
    X, t, j, m = d.load(np.array([t_last]), feats)
    out = pd.DataFrame({"code": np.array(d.px.codes)[j]})
    meta = d.px.meta.set_index("code")
    out["name"] = out["code"].map(meta["name"]); out["sector"] = out["code"].map(meta["sector33"])
    out["tv20_oku"] = d.tv20[t_last, j] / 1e8
    for h in HORIZONS:
        info = json.loads((mdir / f"{a.set}_h{h}.json").read_text())
        assert info["features"] == feats, "特徴量の並びがモデルと違う。--retrain を付ける"
        out[f"score{h}"] = lgb.Booster(model_file=str(mdir / f"{a.set}_h{h}.txt")).predict(X)
        out[f"pct{h}"] = out[f"score{h}"].rank(pct=True)
    H = strat["h"]
    out = out.sort_values(f"score{H}", ascending=False)
    day = d.cal[t_last].date()
    (ML / "daily").mkdir(exist_ok=True)
    out.to_csv(ML / "daily" / f"{day:%Y%m%d}_{a.set}.csv", index=False)
    L = [f"# ml-v2 日次スコア({day} の引け時点、特徴量セット {a.set})\n",
         "**参考値。** このモデルは4つの関門(未使用期間での再現・コスト控除後プラス・試行回数の割引・模擬取引)を全部は通っていない。売買の根拠にしないこと。"
         f"検証の結果は `reports/ml-v2.md`。主スコア = LightGBM {H}日(業種・規模中立の超過リターンを日ごとに基準化した値を当てるモデル B2 の出力。高いほど上位)。想定約定は翌営業日の引け。\n",
         f"対象 {len(out)} 銘柄(上場後250営業日以上・当日出来高あり)。モデルの学習は {info['trained_to']} までの週次データ。\n"]
    for lab, sub in [("売買代金10億円以上(20日中央値)", out[out["tv20_oku"] >= 10]), ("全銘柄", out)]:
        L.append(f"## 上位 {a.top}: {lab}({len(sub)} 銘柄中)\n")
        L.append("| 順位 | コード | 銘柄 | 業種 | 売買代金(億円) | " + " | ".join(f"{h}日スコアの百分位" for h in HORIZONS) + " |")
        L.append("|---|---|---|---|---|" + "---|" * len(HORIZONS))
        for i, r in enumerate(sub.head(a.top).itertuples(), 1):
            L.append(f"| {i} | {r.code} | {r.name} | {r.sector} | {r.tv20_oku:.1f} | " + " | ".join(f"{getattr(r, f'pct{h}') * 100:.1f}" for h in HORIZONS) + " |")
        L.append("")
    (ROOT / "reports" / "ml-daily.md").write_text("\n".join(L))
    print("written", day, len(out))


if __name__ == "__main__":
    main()
