"""ml-v2 学習と予測(拡張ウィンドウのウォークフォワード)。仕様: docs/experiments.md の ml-v2 節。

  python3 -m src.ml.train tune                      # 段階A(上位1,500・週次)で設定を選ぶ → data/ml/tune.json, config.json
  python3 -m src.ml.train run --run B --years 2016-2024          # 段階B(全銘柄。学習は週次、予測は毎営業日)
  python3 -m src.ml.train run --run A --years 2016-2024          # 段階A の予測(週次)
  python3 -m src.ml.train run --run A --drop P --hs 20 ...       # グループを抜いた版(run 名は A_dropP)
  python3 -m src.ml.train run --run B --years 2025-2026 --holdout   # 最終ホールドアウト(1回だけ)
  python3 -m src.ml.train run --run C0|CJ --years 2020-2024      # 段階C(学習開始2017、J なし/あり)
予測は data/ml/preds/<run>/<model>_h<h>_<年>.npy(その年の営業日 × 銘柄)。出来ているものは飛ばす(再開可能)。
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from .common import PX, ML, WIDE, PRED, HORIZONS, TUNE_YEARS, HOLD_START, wide_load, week_ends

LGB_BASE = dict(objective="regression", learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1,
                lambda_l2=10.0, max_bin=63, seed=7, verbose=-1, num_threads=4)
GRID = [(nl, md) for nl in (15, 63) for md in (200, 1000)]
TREES = (200, 500)
RIDGE_ALPHAS = (1e2, 1e4, 1e6)


def feature_list(drop=None, with_j=False):
    reg = json.loads((ML / "features.json").read_text())
    return [f for f, g in reg.items() if g != drop and (with_j or g != "J")]


class Data:
    def __init__(self):
        self.px = PX()
        self.cal = self.px.cal
        self.valid = np.load(WIDE / "_valid.npy")
        self.tv20 = np.load(WIDE / "_tv20.npy")
        self.T, self.N = self.valid.shape
        self.year = self.cal.year.values

    def mask(self, t_idx, top=None):
        m = self.valid[t_idx].copy()
        if top:
            tv = np.where(m, self.tv20[t_idx], -1)
            rk = (-tv).argsort(axis=1).argsort(axis=1)
            m &= rk < top
        return m

    def load(self, t_idx, feats, top=None):
        t_idx = np.asarray(t_idx)
        m = self.mask(t_idx, top)
        ti, j = np.nonzero(m)
        X = np.empty((len(ti), len(feats)), dtype=np.float32)
        for k, f in enumerate(feats):
            a = wide_load(f)
            X[:, k] = a[t_idx, 0][ti] if a.shape[1] == 1 else np.asarray(a[t_idx])[m]
        return X, t_idx[ti], j, m

    def label(self, name, t_idx, m):
        return np.asarray(wide_load(name)[t_idx])[m]


def xs_rank(v, t):
    """日ごとの順位(0〜1)。欠損は欠損のまま。"""
    return pd.Series(v).groupby(t).rank(pct=True).values


def xs_ret_label(v, t):
    """日ごとに上下1%で打ち切り、日ごとの標準偏差で割ったリターン(追加候補 B2 のラベル)。"""
    s = pd.Series(v); g = s.groupby(t)
    lo, hi = g.transform(lambda x: x.quantile(0.01)), g.transform(lambda x: x.quantile(0.99))
    c = s.clip(lo, hi)
    gc = c.groupby(t)
    return ((c - gc.transform("mean")) / gc.transform("std")).values


def rank_feats(X, t):
    df = pd.DataFrame(X)
    r = df.groupby(t).rank(pct=True)
    r = r - r.groupby(t).transform("mean")
    return r.fillna(0.0).values.astype(np.float32)


def ic_by_date(score, y, t):
    df = pd.DataFrame({"s": score, "y": y, "t": t}).dropna()
    df["s"] = df.groupby("t")["s"].rank(); df["y"] = df.groupby("t")["y"].rank()
    return df.groupby("t").apply(lambda g: np.corrcoef(g["s"], g["y"])[0, 1] if len(g) > 20 else np.nan)


def fold_train_mask(d: Data, t, h, Y, start_idx):
    first = np.searchsorted(d.cal.values, np.datetime64(f"{Y}-01-01"))
    return (t + 1 + h < first) & (t >= start_idx)


def tune():
    d = Data()
    feats = feature_list()
    we = week_ends(d.cal); we = we[we >= 250]
    we = we[d.cal[we] < pd.Timestamp("2022-01-01")]           # 調整期間より後は読まない
    X, t, j, m = d.load(we, feats, top=1500)
    h = 20
    y, yn = d.label(f"y{h}", we, m), d.label(f"yn{h}", we, m)
    labs = {"y": xs_rank(y, t), "yn": xs_rank(yn, t)}
    cat = [feats.index("sector")]
    res = []
    for lab, yy in labs.items():
        for nl, md in GRID:
            ics = {n: [] for n in TREES}
            for Y in TUNE_YEARS:
                tr = fold_train_mask(d, t, h, Y, 250) & np.isfinite(yy)
                te = d.year[t] == Y
                mdl = lgb.train(dict(LGB_BASE, num_leaves=nl, min_data_in_leaf=md), lgb.Dataset(X[tr], yy[tr], categorical_feature=cat), max(TREES))
                for n in TREES:
                    p = mdl.predict(X[te], num_iteration=n)
                    ics[n].append(ic_by_date(p, yn[te], t[te]))
            for n in TREES:
                s = pd.concat(ics[n])
                res.append(dict(label=lab, num_leaves=nl, min_data=md, trees=n, ic=float(s.mean()), n_weeks=int(s.notna().sum()),
                                by_year={int(Y): float(x.mean()) for Y, x in zip(TUNE_YEARS, ics[n])}))
                print(res[-1], flush=True)
                (ML / "tune.json").write_text(json.dumps(dict(lgb=res), indent=1))
    best = max(res, key=lambda r: r["ic"])
    # リッジ
    Xr = rank_feats(X, t); yy = labs[best["label"]]
    rres = []
    for a in RIDGE_ALPHAS:
        ics = []
        for Y in TUNE_YEARS:
            tr = fold_train_mask(d, t, h, Y, 250) & np.isfinite(yy)
            te = d.year[t] == Y
            b = ridge_fit(Xr[tr], yy[tr], a)
            ics.append(ic_by_date(Xr[te] @ b, yn[te], t[te]))
        rres.append(dict(alpha=a, ic=float(pd.concat(ics).mean())))
        print(rres[-1], flush=True)
    rbest = max(rres, key=lambda r: r["ic"])
    (ML / "tune.json").write_text(json.dumps(dict(lgb=res, ridge=rres), indent=1))
    cfg = dict(label=best["label"], num_leaves=best["num_leaves"], min_data=best["min_data"], trees=best["trees"], ridge_alpha=rbest["alpha"])
    (ML / "config.json").write_text(json.dumps(cfg, indent=1))
    print("chosen", cfg)


def ridge_fit(X, y, alpha):
    yc = y - y.mean()
    A = X.T.astype(np.float64) @ X.astype(np.float64)
    return np.linalg.solve(A + alpha * np.eye(X.shape[1]), X.T.astype(np.float64) @ yc)


def run(a):
    if any(Y >= 2025 for Y in a.year_list) and not a.holdout:
        sys.exit("2025年以降は最終ホールドアウト。--holdout を付けたときだけ計算する")
    d = Data()
    cfg = json.loads((ML / "config.json").read_text())
    base_run = a.run
    stageA = base_run.startswith("A")
    with_j = base_run.startswith("CJ")
    start_idx = np.searchsorted(d.cal.values, np.datetime64("2017-01-01")) + (0 if not base_run.startswith("C") else 0) if base_run.startswith("C") else 250
    feats = feature_list(a.drop, with_j)
    name = base_run + (f"_drop{a.drop}" if a.drop else "")
    out = PRED / name; out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(feats))
    we = week_ends(d.cal); we = we[we >= 250]
    top = 1500 if stageA else None
    last_needed = max(a.year_list)
    we_tr = we[d.year[we] < last_needed]                       # 学習に使う週(テスト年より前だけ)
    Xtr, ttr, jtr, mtr = d.load(we_tr, feats, top)
    cat = [feats.index("sector")] if "sector" in feats else []
    Xr = rank_feats(Xtr, ttr) if a.ridge else None
    print(name, "train rows", Xtr.shape, flush=True)
    imp = {}
    for h in a.hs:
        raw = d.label(("yn" if cfg["label"] == "yn" else "y") + str(h), we_tr, mtr)
        lab = xs_ret_label(raw, ttr) if base_run.endswith("2") else xs_rank(raw, ttr)
        for Y in a.year_list:
            f_l = out / f"lgb_h{h}_{Y}.npy"; f_r = out / f"ridge_h{h}_{Y}.npy"
            if f_l.exists() and (not a.ridge or f_r.exists()):
                continue
            t0 = time.time()
            tr = fold_train_mask(d, ttr, h, Y, start_idx) & np.isfinite(lab)
            days = np.where(d.year == Y)[0]
            if stageA:
                days = we[d.year[we] == Y]
            Xte, tte, jte, mte = d.load(days, feats, top)
            pos = np.searchsorted(days, tte)
            mdl = lgb.train(dict(LGB_BASE, num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data"]),
                            lgb.Dataset(Xtr[tr], lab[tr], categorical_feature=cat), cfg["trees"])
            S = np.full((len(days), d.N), np.nan, dtype=np.float32)
            S[pos, jte] = mdl.predict(Xte)
            np.save(f_l, S)
            imp[f"h{h}_{Y}"] = dict(zip(feats, mdl.feature_importance("gain").tolist()))
            if a.ridge:
                b = ridge_fit(Xr[tr], lab[tr], cfg["ridge_alpha"])
                S = np.full((len(days), d.N), np.nan, dtype=np.float32)
                S[pos, jte] = rank_feats(Xte, tte) @ b
                np.save(f_r, S)
            np.save(out / f"days_{Y}.npy", days)
            print(name, h, Y, "train", int(tr.sum()), "test", len(tte), f"{time.time() - t0:.0f}s", flush=True)
            fi = out / "importance.json"
            old = json.loads(fi.read_text()) if fi.exists() else {}
            old.update(imp); fi.write_text(json.dumps(old))
    print(name, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run"])
    ap.add_argument("--run", default="B"); ap.add_argument("--years", default="2016-2024")
    ap.add_argument("--hs", default="5,20,60"); ap.add_argument("--drop", default=None)
    ap.add_argument("--ridge", action="store_true"); ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.years.split("-")]
    a.year_list = list(range(lo, hi + 1)); a.hs = [int(x) for x in a.hs.split(",")]
    tune() if a.cmd == "tune" else run(a)


if __name__ == "__main__":
    main()
