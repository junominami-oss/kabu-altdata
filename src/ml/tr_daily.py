"""short-v2 主版 T(配当込みラベル・学習開始2017)の毎日のスコア。**参考値**(模擬取引の台帳 src/short/paper.py の入力。発注はしない)。

  python3 -m src.ml.tr_daily [--retrain]
前提: data/ml の特徴量が最新(python3 -m src.ml.common / features)、python3 -m src.short.panel && python3 -m src.short.exdiv 済み。
モデル data/ml/v2tr/models/T_h20.txt が無いとき・--retrain のときは、python3 -m src.ml.tr_labels でラベルを作り直してから、
ラベルが確定している全期間(2017年〜、週次サンプル)で学習する。出力: data/ml/v2tr/daily/<日付>_T.csv(code, score20, pct20)。
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from .common import ML, week_ends
from .train import Data, feature_list, xs_ret_label, LGB_BASE

V2 = ML / "v2tr"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--retrain", action="store_true"); a = ap.parse_args()
    d = Data(); cfg = json.loads((ML / "config.json").read_text())
    feats = feature_list(None, False)
    mdir = V2 / "models"; mdir.mkdir(parents=True, exist_ok=True)
    mf, jf = mdir / "T_h20.txt", mdir / "T_h20.json"
    if a.retrain or not mf.exists():
        from .tr_labels import build
        build()
        start = int(np.searchsorted(d.cal.values, np.datetime64("2017-01-01")))
        we = week_ends(d.cal); we = we[we >= start]
        X, t, j, m = d.load(we, feats)
        lab = xs_ret_label(np.asarray(np.load(V2 / "ynT20.npy", mmap_mode="r")[we])[m], t)
        ok = np.isfinite(lab)
        mdl = lgb.train(dict(LGB_BASE, num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data"]),
                        lgb.Dataset(X[ok], lab[ok], categorical_feature=[feats.index("sector")]), cfg["trees"])
        mdl.save_model(str(mf))
        jf.write_text(json.dumps(dict(features=feats, trained_to=str(d.cal[t[ok].max()].date()), rows=int(ok.sum()))))
        del X
    info = json.loads(jf.read_text())
    assert info["features"] == feats, "特徴量の並びがモデルと違う。--retrain を付ける"
    t_last = d.T - 1
    X, t, j, m = d.load(np.array([t_last]), feats)
    out = pd.DataFrame({"code": np.array(d.px.codes)[j], "score20": lgb.Booster(model_file=str(mf)).predict(X)})
    out["pct20"] = out["score20"].rank(pct=True)
    day = d.cal[t_last].date()
    (V2 / "daily").mkdir(exist_ok=True)
    out.sort_values("score20", ascending=False).to_csv(V2 / "daily" / f"{day:%Y%m%d}_T.csv", index=False)
    print("written", day, len(out), "学習は", info["trained_to"], "まで")


if __name__ == "__main__":
    main()
