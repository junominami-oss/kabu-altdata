"""short-v2: ラベルを配当込みトータルリターンに差し替えた再学習(20日スコアだけ)。仕様: docs/experiments.md の short-v2 節。
設定は ml-v2 の B2 と同じ(data/ml/config.json を読むだけ)。既存の予測値は書き換えない。出力は data/ml/v2tr/preds/<run>/。

  python3 -m src.ml.tr_train [--years 2018-2026] [--runs Y17,T,TX]
  Y17 = 既存ラベル yn20(Yahoo)・学習開始2017(対照。ml-v2 の C02 と同じ仕様)
  T   = ラベル ynT20(J-Quants+配当込み)・学習開始2017(主版)
  TX  = T + 権利落ちまでの日数・予想利回り(exd_days, exd_yld)
出来ている年は飛ばす。LightGBM は1本ずつ(並行で流さない)。
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import lightgbm as lgb
from .common import ML, WIDE, week_ends
from .train import Data, feature_list, xs_ret_label, fold_train_mask, LGB_BASE

V2 = ML / "v2tr"
H = 20
EXTRA = ["exd_days", "exd_yld"]


def extra_cols(t_idx, m):
    return np.column_stack([np.asarray(np.load(V2 / f"{f}.npy", mmap_mode="r")[t_idx])[m] for f in EXTRA]).astype(np.float32)


def label_of(run, d, t_idx, m, t):
    if run == "Y17":
        raw = d.label(f"yn{H}", t_idx, m)
    else:
        raw = np.asarray(np.load(V2 / f"ynT{H}.npy", mmap_mode="r")[t_idx])[m]
    return xs_ret_label(raw, t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--years", default="2018-2026"); ap.add_argument("--runs", default="Y17,T,TX")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.years.split("-")]; years = list(range(lo, hi + 1)); runs = a.runs.split(",")
    d = Data(); cfg = json.loads((ML / "config.json").read_text())
    feats = feature_list(None, False); cat = [feats.index("sector")]
    start_idx = int(np.searchsorted(d.cal.values, np.datetime64("2017-01-01")))
    we = week_ends(d.cal); we_tr = we[(we >= start_idx) & (d.year[we] < max(years))]
    Xtr, ttr, jtr, mtr = d.load(we_tr, feats)
    Etr = extra_cols(we_tr, mtr)
    labs = {r: label_of(r, d, we_tr, mtr, ttr) for r in runs}
    print("train rows", Xtr.shape, {r: int(np.isfinite(v).sum()) for r, v in labs.items()}, flush=True)
    for r in runs:
        out = V2 / "preds" / r; out.mkdir(parents=True, exist_ok=True)
        (out / "features.json").write_text(json.dumps(feats + (EXTRA if r == "TX" else [])))
    for Y in years:
        if all((V2 / "preds" / r / f"lgb_h{H}_{Y}.npy").exists() for r in runs):
            continue
        days = np.where(d.year == Y)[0]
        Xte, tte, jte, mte = d.load(days, feats); Ete = extra_cols(days, mte)
        pos = np.searchsorted(days, tte)
        for r in runs:
            out = V2 / "preds" / r; f_l = out / f"lgb_h{H}_{Y}.npy"
            if f_l.exists():
                continue
            t0 = time.time()
            tr = fold_train_mask(d, ttr, H, Y, start_idx) & np.isfinite(labs[r])
            A = np.column_stack([Xtr[tr], Etr[tr]]) if r == "TX" else Xtr[tr]
            mdl = lgb.train(dict(LGB_BASE, num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data"]),
                            lgb.Dataset(A, labs[r][tr], categorical_feature=cat), cfg["trees"])
            S = np.full((len(days), d.N), np.nan, dtype=np.float32)
            S[pos, jte] = mdl.predict(np.column_stack([Xte, Ete]) if r == "TX" else Xte)
            np.save(f_l, S); np.save(out / f"days_{Y}.npy", days)
            fi = out / "importance.json"; old = json.loads(fi.read_text()) if fi.exists() else {}
            old[f"h{H}_{Y}"] = dict(zip(feats + (EXTRA if r == "TX" else []), mdl.feature_importance("gain").tolist())); fi.write_text(json.dumps(old))
            print(r, Y, "train", int(tr.sum()), "test", len(tte), f"{time.time() - t0:.0f}s", flush=True)
    print("TR_TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
