"""S2 の模擬取引の台帳(発注は一切しない。関門4 の準備)。仕様: docs/experiments.md の short-v2 節 (B)。

  python3 -m src.short.paper            # 毎営業日: 判断日なら入力を固定 → 建玉・損益を計算し直す → 台帳・レポートを更新
  python3 -m src.short.paper --ref      # バックテスト側の比較値を snapshots/paper/backtest_ref.json に書く(data/short/v2/runs が要る)
前提(この順): J-Quants 日足の差分取得と --build、python3 -m src.short.panel、python3 -m src.short.exdiv、
  週の最終営業日は加えて Yahoo 株価・特徴量の更新と python3 -m src.ml.daily_scores --set base、python3 -m src.ml.tr_daily。
J-Quants の日足は当日夕方以降に出るので、13時台に流すと前営業日分までの更新になる。

仕組み:
- 判断日(週の最終営業日)ごとに、その時点のスコア・貸借区分・売買代金・終値・権利落ちまでの日数・信用残を
  snapshots/paper/decisions/<日付>.csv.gz に固定する(後から変わるデータなので取り直せない)。
- 建玉と損益は、固定した入力と J-Quants の実際の終値から、バックテストと同じ関数(lib.run_model)で毎回計算し直す。
  約定は判断日の翌営業日の引け。売れない日・買い戻せない日の扱い、コストの仮定もバックテストと同じ。
- 台帳 12本 = モデル(v1: ml-v2 base / v2: 配当込みラベル T)× 権利落ち10営業日以内の新規売り除外(なし / x10)×
  組み方(i: 貸借内・比率のみ / ii: 買いは全銘柄・比率のみ / cap1000: 資金1,000万円・売り20+買い20・100株単位)。
- 新規売り停止(2026-12-05 追加。docs/experiments.md の short-v4 節 (1)): 既存の12本は「約定予定日の時点で新規売り停止中の銘柄は建てない」版。
  判定に使うのは約定日の前日までに分かっている情報だけ: (a) 日証金の申込日別の表の、約定日の前営業日(=判断日)の申込分、
  (b) 取得日が判断日以上・約定日未満の「制限措置等一覧」(当初実施日 ≤ 約定日)。約定日当日の申込分・当日取得の一覧は使わない。
  売れない分は short-v3 の fb と同じ扱い(売り側は残りに等配分・上限2%、買い側は減らさない。1,000万円版は次点を繰り上げ)。
  停止を無視した従来の版は `_ns` を付けて12本残す(比較用)。停止中かどうかは日証金の表の内容なので、`_ns` の銘柄別の台帳と
  判断ごとの停止リストは data/short/jsf/paper/(git 管理外)に置き、公開側は pnl.csv の日次損益と件数(stop_orders.csv・stop_freeze.csv)だけ。
  前提に `python3 -m src.short.jsf`(判断日の申込分の表)が加わる。表が無ければ台帳を更新せずに止まる(paper_jsf が jsf の後で流し直す)。
出力(snapshots/paper/): ledger.csv(注文と約定)、pnl.csv(日次の仮想損益)、positions.csv(現在の建玉)、
  exec_quality.csv(約定日の終値と VWAP 近似の差など)、unit_excluded.csv(単元株・流動性の制約で外れた銘柄)、reports/paper-daily.md
"""
from __future__ import annotations
import gzip, hashlib, io, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import lib
from .lib import Env, COST_VALS, BORROW
from .panel import Panel, SH, ROOT, JQ
from .v2_tick import half_tick_pct

SNAP = Path(os.environ["PAPER_DIR"]) if os.environ.get("PAPER_DIR") else ROOT / "snapshots" / "paper"      # PAPER_DIR は動作試験用
DEC = SNAP / "decisions"
ML = ROOT / "data" / "ml"
START = pd.Timestamp(os.environ.get("PAPER_START", "2026-12-04"))
CAP_YEN, K = 1e7, 20
MODELS = {"v1": "ml-v2 base(Yahoo ラベル、short-v1 で検証したもの)", "v2": "T(配当込みラベル、2017年〜学習)"}
KINDS = {"i": "理想版(i) 貸借内・比率のみ", "ii": "理想版(ii) 買いは全銘柄・比率のみ", "cap1000": "資金1,000万円(売り20+買い20、100株単位)"}
PUB = [dict(name=f"{m}_{k}{'_x10' if x else ''}", model=m, kind=k, excl=x, stop=True) for m in MODELS for x in (False, True) for k in KINDS]
NS = [dict(b, name=b["name"] + "_ns", stop=False) for b in PUB]          # 停止を無視した従来の版(比較用。銘柄別は非公開側)
BOOKS = PUB + NS
JSFD = SH / "jsf"
LOC = (SNAP / "_private") if os.environ.get("PAPER_DIR") else JSFD / "paper"          # 日証金の表に由来する銘柄別の情報(git 管理外)
STOPS = LOC / "stops"
BAND = ["1億円未満", "1〜10億円", "10億円以上"]
LCOL = ["decision_date", "planned_exec_date", "book", "code", "name", "action", "weight", "shares", "status", "exec_date", "exec_price", "note"]
ACT = {("S", "in"): "新規売り", ("S", "out"): "買い戻し", ("L", "in"): "新規買い", ("L", "out"): "売り"}


def pct(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.{nd}f}%"


def trading_days():
    c = json.loads((JQ / "calendar.json").read_text())
    return pd.DatetimeIndex(sorted(pd.Timestamp(r["Date"]) for r in c if str(r["HolDiv"]) in ("1", "2")))


def names():
    m = pd.read_parquet(JQ / "master.parquet", columns=["Date", "Code", "CoName"]).sort_values("Date").drop_duplicates("Code", keep="last")
    return dict(zip(m["Code"], m["CoName"]))


def margin_latest():
    mg = pd.read_parquet(SH / "margin.parquet")
    d = mg["Date"].max(); g = mg[mg["Date"] == d].set_index("Code")
    return d, g


# ---------------------------------------------------------------- 判断日の入力を固定する
def snapshot(p, tdays):
    D = p.cal[-1]
    nxt = tdays[tdays > D][0]
    week_end = (D.isocalendar()[:2] != nxt.isocalendar()[:2])
    f = DEC / f"{D:%Y%m%d}.csv.gz"
    if f.exists() or D < START:
        return None
    if not week_end:
        return f"{D.date()} は週の最終営業日ではないので判断なし"
    f1 = ML / "daily" / f"{D:%Y%m%d}_base.csv"; f2 = ML / "v2tr" / "daily" / f"{D:%Y%m%d}_T.csv"
    if not (f1.exists() and f2.exists()):
        return f"**{D.date()} は判断日だがスコアが無い**({f1.name if not f1.exists() else ''} {f2.name if not f2.exists() else ''})。Yahoo 株価・特徴量を更新して daily_scores / tr_daily を流してから再実行する。"
    from .exdiv import load as exd_load
    EXD, EXY = exd_load()
    s1 = pd.read_csv(f1, dtype={"code": str})[["code", "score20"]].rename(columns={"score20": "score_v1"})
    s2 = pd.read_csv(f2, dtype={"code": str})[["code", "score20"]].rename(columns={"score20": "score_v2"})
    sc = s1.merge(s2, on="code", how="outer"); sc["code"] = sc["code"] + "0"
    j = pd.Index(p.codes).get_indexer(sc["code"]); sc = sc[j >= 0].copy(); j = j[j >= 0]
    nm = names(); sc["name"] = sc["code"].map(nm)
    sc["mrgn"] = p["MR"][-1, j]; sc["tv20"] = p["TV20"][-1, j]; sc["band"] = np.digitize(np.nan_to_num(sc["tv20"].values), [1e8, 1e9])
    sc["close"] = p["C"][-1, j]; sc["ret1"] = p["R"][-1, j]; sc["traded"] = p["TRD"][-1, j]
    sc["exd_days"] = EXD[-1, j]; sc["exd_yld"] = EXY[-1, j]; sc["gy"] = p["GY"][-1, j]
    md, mg = margin_latest()
    for c in ["LongVol", "ShrtVol", "LongStdVol", "ShrtStdVol"]:
        sc[c] = sc["code"].map(mg[c])
    sc["margin_date"] = str(pd.Timestamp(md).date())
    DEC.mkdir(parents=True, exist_ok=True)
    sc.to_csv(f, index=False, compression="gzip")
    # 単元株・流動性の制約で、資金1,000万円版の候補から外れた銘柄(制約が無ければ売り下位20 / 買い上位20 に入っていたもの)
    per = CAP_YEN / K; rows = []
    for m in MODELS:
        s = sc[np.isfinite(sc[f"score_{m}"])]
        for side, pool, asc in [("売り", s[s["mrgn"] == 2], True), ("買い", s, False)]:
            for r in pool.sort_values(f"score_{m}", ascending=asc).head(K).itertuples():
                why = []
                if 100 * r.close > per * 1.2:
                    why.append(f"100株の金額 {100 * r.close / 1e4:.0f}万円 > 割当額×1.2({per * 1.2 / 1e4:.0f}万円)")
                if per > 0.01 * (r.tv20 if np.isfinite(r.tv20) else 0):
                    why.append(f"割当額が売買代金20日平均({(r.tv20 if np.isfinite(r.tv20) else 0) / 1e8:.2f}億円)の1%を超える")
                if why:
                    rows.append(dict(decision_date=str(D.date()), model=m, side=side, code=r.code, name=r.name, close=r.close, tv20_oku=round(r.tv20 / 1e8, 3), reason=" / ".join(why)))
    ue = pd.DataFrame(rows); fu = SNAP / "unit_excluded.csv"
    if len(ue):
        ue.to_csv(fu, mode="a", header=not fu.exists(), index=False)
    return f"{D.date()} の判断の入力を固定した({len(sc)} 銘柄、信用残は {sc['margin_date'].iloc[0]} 申込分)"


# ---------------------------------------------------------------- 計算し直し
def sub_env(env, s0, nxt):
    """s0 以降の実データ+想定約定日(翌営業日。値動きゼロ・全銘柄売買可と仮置き)1行。"""
    N = env.N
    def ext(a, row):
        return np.concatenate([a[s0:], np.asarray(row, dtype=a.dtype).reshape((1,) + a.shape[1:])], axis=0)
    e = SimpleNamespace(N=N, codes=env.codes)
    e.cal = env.cal[s0:].append(pd.DatetimeIndex([nxt])); e.T = len(e.cal); e.Treal = e.T - 1
    R = env.R.copy()
    # 日次の差分取得だと、取得後に分割があった銘柄の調整後終値が前後でつながらない。台帳の期間は 調整前終値 × AdjFactor からリターンを作り直す
    cidx = pd.Index(env.codes); nfix = 0
    for y in sorted(set(env.cal[s0:].year)):
        b = pd.read_parquet(JQ / f"bars_daily_{y}.parquet", columns=["Date", "Code", "AdjFactor"])
        b = b[(b["AdjFactor"] != 1) & b["AdjFactor"].notna()]; b["Date"] = pd.to_datetime(b["Date"]); b = b[b["Date"] > env.cal[s0]]
        for r in b.itertuples():
            d = int(np.searchsorted(env.cal.values, np.datetime64(r.Date))); j = cidx.get_indexer([r.Code])[0]
            if j >= 0 and 0 < d < env.T and env.cal[d] == r.Date and env.TRD[d, j] and np.isfinite(env.p["C"][d - 1, j]) and env.p["C"][d - 1, j] > 0:
                R[d, j] = env.p["C"][d, j] / (env.p["C"][d - 1, j] * r.AdjFactor) - 1; nfix += 1
    if nfix:
        print("分割等の調整を台帳の期間で作り直した銘柄×日:", nfix)
    env_R = R
    e.R = ext(env_R, np.zeros(N)); e.AC = ext(env.AC, env.AC[-1]); e.RB = np.r_[env.RB[s0:], 0.0]; e.TPX = np.r_[env.TPX[s0:], env.TPX[-1]]
    e.DY = ext(env.DY, np.zeros(N)); e.cost = ext(env.cost, env.cost[-1]); e.band = ext(env.band, env.band[-1])
    ssr_last = env.R[-1] <= -0.10
    e.can_short = ext(env.can_short, ~ssr_last); e.can_cover = ext(env.can_cover, np.ones(N, bool))
    e.can_buy = ext(env.can_buy, np.ones(N, bool)); e.can_sell = ext(env.can_sell, np.ones(N, bool))
    e.TRD = ext(env.TRD, np.ones(N, bool)); e.UL = ext(env.UL, np.zeros(N, bool)); e.LL = ext(env.LL, np.zeros(N, bool))
    e.C = ext(env.p["C"], env.p["C"][-1])
    e.cdays = np.r_[1, np.diff(e.cal.values).astype("timedelta64[D]").astype(int)]
    e.LAST = env.LAST - s0; e.delist = env.delist
    wk = e.cal.isocalendar().year.values * 100 + e.cal.isocalendar().week.values
    e.we = np.where(np.r_[wk[1:] != wk[:-1], False])[0]            # 想定約定日そのものは判断日にしない
    return e


def run_capture(e, **kw):
    cap = {}; orig = lib._finish
    def fin(env_, rec, books, hedge):
        cap["books"] = books; return orig(env_, rec, books, hedge)
    lib._finish = fin
    try:
        df, tr = lib.run_model(e, **kw)
    finally:
        lib._finish = orig
    return df, tr, cap["books"]


def lots_sim(e, tr):
    """資金1,000万円版: run_model が出した建て・手仕舞いの日に、100株単位の株数で実際に持った場合の円建て損益(等金額への戻しはしない)。"""
    eq = CAP_YEN; pos = []; rec = []; lots = {}
    ent = {}; ex = {}
    for i, r in enumerate(tr.itertuples()):
        if r.e_d < e.Treal:
            ent.setdefault(int(r.e_d), []).append(i)
            if r.x_d < e.Treal and r.why != 9:
                ex.setdefault(int(r.x_d), []).append(i)
    trl = list(tr.itertuples())
    for d in range(e.Treal):
        pnl = bor = dv = sp = 0.0
        for q in pos:
            v = q["val"]; sg = q["sign"]; r = float(e.R[d, q["j"]])
            pnl += sg * v * r
            if sg < 0:
                bor += v * BORROW * e.cdays[d] / 365
            dv += sg * v * float(e.DY[d, q["j"]])                      # 買い: 受け取り(+)、売り: 支払い(−)
            q["val"] = v * (1 + r)
        for i in ex.get(d, []):
            q = next(x for x in pos if x["i"] == i)
            sp += q["val"] * float(e.cost[d, q["j"]]); pos.remove(q)
        for i in ent.get(d, []):
            r = trl[i]; px = float(e.C[d, r.j])
            n = max(1, int(round(eq / K / (100 * px)))) * 100
            v = n * px; sp += v * float(e.cost[d, r.j])
            pos.append(dict(i=i, j=r.j, sign=-1 if r.side == "S" else 1, val=v)); lots[i] = n
        eq += pnl - bor + dv - sp
        rec.append(dict(d=d, equity_yen=eq, gross_s_yen=sum(q["val"] for q in pos if q["sign"] < 0), gross_l_yen=sum(q["val"] for q in pos if q["sign"] > 0)))
    return pd.DataFrame(rec), lots


# ---------------------------------------------------------------- 新規売り停止(約定日の前日までに分かっている情報だけ)
def _sha(codes):
    return hashlib.sha256(",".join(sorted(codes)).encode()).hexdigest()[:16]


def stop_list(dd, dx, D, jsf):
    """判断日 dd・約定予定日 dx の停止リスト(コードは5桁)。(a) 申込日 dd の表、(b) 取得日が dd 以上 dx 未満の制限措置等一覧。
    約定日の終値が出た後(D >= dx)は、固定済みのファイルがあればそれを使う。表が無ければ None。"""
    f = STOPS / f"{dd:%Y%m%d}.csv"
    if f.exists() and D >= dx:
        x = pd.read_csv(f, dtype=str)
        return x, "固定済み"
    a = jsf[jsf["date"] == dd]
    if not len(a):
        if f.exists():
            return pd.read_csv(f, dtype=str), "固定済み(表が手元に無い)"
        return None, "表が無い"
    src = {c + "0": "a" for c in a.loc[a["stop_sell"], "code"]}
    lf = ""
    cand = sorted(x for x in (JSFD / "current").glob("*_seigenichiran.csv.gz") if f"{dd:%Y%m%d}" <= x.name[:8] < f"{dx:%Y%m%d}")
    if cand:
        txt = gzip.open(cand[-1], "rt", encoding="utf-8").read(); k = txt.find("直近発表")
        s = pd.read_csv(io.StringIO(txt[k:]), dtype=str, keep_default_na=False)
        s = s[(s["実施措置"].isin(["申込停止", "申込制限"])) & s["実施内容"].str.contains("新規売り") & (pd.to_datetime(s["通知日・実施日"], errors="coerce") <= dx)]
        lf = cand[-1].name[:8]
        for c in s["銘柄コード"]:
            src[c + "0"] = "ab" if src.get(c + "0") in ("a", "ab") else "b"
    x = pd.DataFrame({"code": list(src), "src": list(src.values())}).sort_values("code")
    x["table_date"] = str(dd.date()); x["list_fetch"] = lf
    STOPS.mkdir(parents=True, exist_ok=True); x.to_csv(f, index=False)
    return x, "作成"


def stop_matrix(env, e, decs, tdays, D):
    """STOPK[約定日の行] = 停止リスト。公開側には件数とハッシュだけ(stop_freeze.csv)。"""
    fj = JSFD / "jsf_daily.parquet"
    jsf = pd.read_parquet(fj, columns=["date", "code", "market", "stop_sell"]) if fj.exists() else pd.DataFrame(columns=["date", "code", "market", "stop_sell"])
    jsf = jsf[(jsf["market"] == "東証") & (jsf["date"] >= min(decs))]
    cidx = pd.Index(env.codes); K = np.zeros((e.T, e.N), bool); rows = []; warn = []
    ff = SNAP / "stop_freeze.csv"; old = pd.read_csv(ff, dtype=str).set_index("decision_date") if ff.exists() else None
    for dd in sorted(decs):
        dx = tdays[tdays > dd][0]
        x, how = stop_list(dd, dx, D, jsf)
        if x is None:
            return None, f"{dd.date()} 判断分: 日証金の申込日 {dd.date()} の表が無い(`python3 -m src.short.jsf` を先に流す。過去分は `--backfill`)", None
        t = int(np.searchsorted(e.cal.values, np.datetime64(dd)))
        jj = cidx.get_indexer(x["code"]); K[t + 1, jj[jj >= 0]] = True
        h = _sha(x["code"]); lf = x["list_fetch"].iloc[0] if len(x) and isinstance(x["list_fetch"].iloc[0], str) else ""
        if old is not None and str(dd.date()) in old.index and old.loc[str(dd.date()), "final"] == "True" and old.loc[str(dd.date()), "sha"] != h:
            warn.append(f"{dd.date()} 判断分の停止リストが、約定時に固定したもの(ハッシュ {old.loc[str(dd.date()), 'sha']})と一致しない({h})。固定したファイルが失われ、表から作り直した")
        rows.append(dict(decision_date=str(dd.date()), exec_date=str(dx.date()), table_date=str(dd.date()), list_fetch=lf, n_table=int(x["src"].isin(["a", "ab"]).sum()),
                         n_list_only=int((x["src"] == "b").sum()), n_total=len(x), n_in_universe=int((jj >= 0).sum()), sha=h, final=str(bool(D >= dx)), how=how))
    pd.DataFrame(rows).to_csv(ff, index=False)
    return K, warn, pd.DataFrame(rows)


def cap_elig(e, s, el, univ_l, K_stop, decs_t):
    """資金1,000万円版: 停止中で未保有の銘柄を順位づけから外す(次点が繰り上がる)。保有中かどうかは、その判断日までを回して決める。"""
    el = el.copy()
    for t in sorted(decs_t):
        _, _, (sb, _) = run_capture(e, S=s, elig_s=el, univ_l=univ_l, hedge=False, K=K, K_l=K, end=t + 1)
        el[t] &= ~(K_stop[t + 1] & ~(sb.w > 1e-12))
    return el


def replay(p, tdays):
    files = sorted(DEC.glob("*.csv.gz"))
    if not files:
        return None
    env = Env()
    D = env.cal[-1]; nxt = tdays[tdays > D][0]
    d0 = pd.Timestamp(files[0].name[:8]); s0 = int(np.searchsorted(env.cal.values, np.datetime64(d0)))
    e = sub_env(env, s0, nxt)
    cidx = pd.Index(env.codes)
    S = {m: np.full((e.T, e.N), np.nan, np.float32) for m in MODELS}
    TK = np.zeros((e.T, e.N), bool); X10 = np.zeros((e.T, e.N), bool); AFF = np.zeros((e.T, e.N), bool)
    dec = {}
    for f in files:
        dd = pd.Timestamp(f.name[:8]); t = int(np.searchsorted(e.cal.values, np.datetime64(dd)))
        sc = pd.read_csv(f, dtype={"code": str}); j = cidx.get_indexer(sc["code"]); ok = j >= 0
        for m in MODELS:
            S[m][t, j[ok]] = sc.loc[ok, f"score_{m}"].values
        TK[t, j[ok]] = (sc["mrgn"] == 2).values[ok]; X10[t, j[ok]] = (sc["exd_days"] <= 10).values[ok]
        per = CAP_YEN / K
        AFF[t, j[ok]] = ((100 * sc["close"] <= per * 1.2) & (per <= 0.01 * sc["tv20"].fillna(0))).values[ok]
        dec[dd] = sc.set_index("code")
    STOPK, warn, frz = stop_matrix(env, e, list(dec), tdays, D)
    if STOPK is None:
        return warn
    e_stop = SimpleNamespace(**vars(e)); e_stop.can_short = e.can_short & ~STOPK
    dts = [int(np.searchsorted(e.cal.values, np.datetime64(dd))) for dd in dec]
    out = {}
    for b in BOOKS:
        s = S[b["model"]]; has = np.isfinite(s); tk = TK & has
        ee = e_stop if b["stop"] else e
        kw = dict(elig_s=tk, univ_l=tk if b["kind"] == "i" else has, hedge=False, excl=X10 if b["excl"] else None)
        if b["kind"] == "cap1000":
            kw.update(elig_s=tk & AFF, univ_l=has & AFF, K=K, K_l=K)
            if b["stop"]:
                kw["elig_s"] = cap_elig(ee, s, tk & AFF, has & AFF, STOPK, dts) if not b["excl"] else None
                if kw["elig_s"] is None:                      # x10 版は excl も効かせて保有を決める
                    el = (tk & AFF).copy()
                    for t in sorted(dts):
                        _, _, (sb_, _) = run_capture(ee, S=s, elig_s=el, univ_l=has & AFF, hedge=False, excl=X10, K=K, K_l=K, end=t + 1)
                        el[t] &= ~(STOPK[t + 1] & ~(sb_.w > 1e-12))
                    kw["elig_s"] = el
        df, tr, (sb, lb) = run_capture(ee, S=s, **kw)
        o = dict(df=df[df["d"] < e.Treal].copy(), tr=tr, w_s=sb.w.copy(), w_l=lb.w.copy())
        if b["kind"] == "cap1000":
            o["yen"], o["lots"] = lots_sim(e, tr)
        out[b["name"]] = o
    return SimpleNamespace(env=env, e=e, D=D, nxt=nxt, dec=dec, out=out, last_dec=max(dec), STOPK=STOPK, warn=warn, frz=frz)


# ---------------------------------------------------------------- 台帳
def events(rp):
    """(book, code, action, 日付の位置) → 約定済み / 未約定(想定約定日)の一覧。"""
    e = rp.e; rows = []
    for b in BOOKS:
        o = rp.out[b["name"]]; lots = o.get("lots", {})
        for i, r in enumerate(o["tr"].itertuples()):
            sh = lots.get(i, np.nan)
            if b["kind"] == "cap1000" and r.e_d == e.Treal:
                px = float(e.C[e.Treal, r.j]); eq = float(o["yen"]["equity_yen"].iloc[-1]) if len(o["yen"]) else CAP_YEN
                sh = max(1, int(round(eq / K / (100 * px)))) * 100
            rows.append(dict(book=b["name"], code=r.code, j=r.j, side=r.side, io="in", d=int(r.e_d), weight=float(r.w), shares=sh))
            if r.why != 9:
                rows.append(dict(book=b["name"], code=r.code, j=r.j, side=r.side, io="out", d=int(r.x_d), weight=0.0, shares=sh))
    ev = pd.DataFrame(rows)
    if len(ev):
        ev["action"] = [ACT[(s, io)] for s, io in zip(ev["side"], ev["io"])]
        ev["pending"] = ev["d"] == e.Treal
        ev["date"] = [str(e.cal[d].date()) for d in ev["d"]]
    return ev


def why_blocked(e, j, d, action):
    if not e.TRD[d, j]:
        return "値が付かなかった"
    if action in ("新規売り", "売り") and e.LL[d, j]:
        return "ストップ安"
    if action in ("新規買い", "買い戻し") and e.UL[d, j]:
        return "ストップ高"
    if action == "新規売り":
        return "空売り価格規制の近似(当日か前日が前日比−10%以下)"
    return "不明"


def update_ledger(rp, ev, f=None):
    e = rp.e; nm = names(); f = f or SNAP / "ledger.csv"
    led = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame(columns=LCOL)
    key = lambda book, code, action, date: f"{book}|{code}|{action}|{date}"
    done = {key(r.book, r.code, r.action, r.date): r for r in ev[~ev["pending"]].itertuples()} if len(ev) else {}
    cidx = pd.Index(rp.env.codes)
    # 既存の未約定行を、実際の終値が出ていれば確定させる
    for i, r in led[led["status"] == "未約定"].iterrows():
        k = key(r["book"], r["code"], r["action"], r["planned_exec_date"])
        if k in done:
            x = done[k]
            led.loc[i, ["status", "exec_date", "exec_price", "weight"]] = ["約定", x.date, f"{float(e.C[x.d, x.j]):g}", f"{x.weight:.6f}"]
            if np.isfinite(x.shares):
                led.loc[i, "shares"] = str(int(x.shares))
        elif pd.Timestamp(r["planned_exec_date"]) <= rp.D:
            d = int(np.searchsorted(e.cal.values, np.datetime64(pd.Timestamp(r["planned_exec_date"])))); j = cidx.get_loc(r["code"])
            led.loc[i, ["status", "note"]] = ["約定できず", why_blocked(e, j, d, r["action"]) + "(規則どおり、新規は見送り・手仕舞いは翌営業日以降に持ち越し)"]
    have = set(key(r["book"], r["code"], r["action"], r["exec_date"]) for _, r in led[led["status"] == "約定"].iterrows())
    pend_have = set(key(r["book"], r["code"], r["action"], r["planned_exec_date"]) for _, r in led[led["status"] == "未約定"].iterrows())
    add = []
    for r in ev.itertuples() if len(ev) else []:
        k = key(r.book, r.code, r.action, r.date)
        sh = "" if not np.isfinite(r.shares) else str(int(r.shares))
        if not r.pending and k not in have:
            add.append(["", r.date, r.book, r.code, nm.get(r.code, ""), r.action, f"{r.weight:.6f}", sh, "約定", r.date, f"{float(e.C[r.d, r.j]):g}", "台帳に注文が無かった約定(持ち越し後の手仕舞い・上場廃止の清算・初回の埋め戻し)"])
        elif r.pending and k not in pend_have:
            add.append([str(rp.last_dec.date()), r.date, r.book, r.code, nm.get(r.code, ""), r.action, f"{r.weight:.6f}", sh, "未約定", "", "", ""])
    if add:
        led = pd.concat([led, pd.DataFrame(add, columns=LCOL)], ignore_index=True)
    led.to_csv(f, index=False)
    return led


def update_quality(led):
    """約定日の J-Quants 日足から取れる代理指標。引けの板・実際の約定は見ていない。"""
    f = SNAP / "exec_quality.csv"
    q = pd.read_csv(f, dtype={"code": str}) if f.exists() else pd.DataFrame(columns=["exec_date", "code"])
    x = led[led["status"] == "約定"][["exec_date", "code"]].drop_duplicates()
    x = x.merge(q[["exec_date", "code"]], on=["exec_date", "code"], how="left", indicator=True); x = x[x["_merge"] == "left_only"]
    if len(x):
        add = []
        for y, g in x.groupby(x["exec_date"].str[:4]):
            b = pd.read_parquet(JQ / f"bars_daily_{y}.parquet", columns=["Date", "Code", "O", "H", "L", "C", "Vo", "Va"])
            b["Date"] = b["Date"].astype(str).str[:10]
            m = g.merge(b, left_on=["exec_date", "code"], right_on=["Date", "Code"], how="left")
            m["vwap"] = m["Va"] / m["Vo"]; m["close_vs_vwap"] = m["C"] / m["vwap"] - 1; m["range_vs_vwap"] = (m["H"] - m["L"]) / m["vwap"]
            m["close_pos"] = (m["C"] - m["L"]) / (m["H"] - m["L"]).replace(0, np.nan); m["close_vs_open"] = m["C"] / m["O"] - 1
            add.append(m[["exec_date", "code", "O", "H", "L", "C", "Vo", "Va", "vwap", "close_vs_vwap", "range_vs_vwap", "close_pos", "close_vs_open"]])
        q = pd.concat([q] + add, ignore_index=True)
        q.to_csv(f, index=False)
    return q


def write_pnl(rp):
    rows = []
    for b in BOOKS:
        o = rp.out[b["name"]]; df = o["df"].copy()
        if not len(df):
            continue
        df["book"] = b["name"]; df["date"] = df["date"].dt.strftime("%Y-%m-%d"); df["cum"] = (1 + df["ret"]).cumprod() - 1
        if "yen" in o and len(o["yen"]):
            df = df.merge(o["yen"], on="d", how="left")
        rows.append(df)
    cols = ["date", "book", "ret", "cum", "pnl_s", "pnl_l", "spread", "borrow", "div", "n_s", "n_l", "g_s", "g_l", "equity_yen", "gross_s_yen", "gross_l_yen"]
    pn = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)
    for c in cols:
        if c not in pn:
            pn[c] = np.nan
    pn = pn[cols].sort_values(["date", "book"])
    pn.to_csv(SNAP / "pnl.csv", index=False, float_format="%.8g")
    return pn


def write_positions(rp, ev, books=None, f=None):
    """想定約定後(未約定の注文が全部約定したと仮定)の建玉。status で保有中/建て予定/手仕舞い予定を区別。"""
    e = rp.e; nm = names(); sc = rp.dec[rp.last_dec]; md, mg = margin_latest(); rows = []
    for b in (books or PUB):
        o = rp.out[b["name"]]; lots = o.get("lots", {})
        pe = ev[(ev["book"] == b["name"]) & ev["pending"]] if len(ev) else ev
        pin = set(pe[pe["io"] == "in"]["code"]) if len(pe) else set(); pout = set(pe[pe["io"] == "out"]["code"]) if len(pe) else set()
        psh = dict(zip(pe["code"], pe["shares"])) if len(pe) else {}
        for i, r in enumerate(o["tr"].itertuples()):
            if r.why != 9 and not (r.x_d == e.Treal):
                continue
            st = "建て予定" if r.code in pin and r.e_d == e.Treal else ("手仕舞い予定" if r.x_d == e.Treal and r.why != 9 else "保有中")
            w = (o["w_s"] if r.side == "S" else o["w_l"])[r.j]
            rows.append(dict(book=b["name"], code=r.code, name=nm.get(r.code, ""), side="売り" if r.side == "S" else "買い", status=st, weight=round(float(w if st != "手仕舞い予定" else r.w), 6),
                             shares=lots.get(i, psh.get(r.code, np.nan)), entry_date="" if st == "建て予定" else str(e.cal[r.e_d].date()),
                             entry_price="" if st == "建て予定" else float(e.C[r.e_d, r.j]), last_close=float(e.C[e.Treal - 1, r.j]),
                             band=BAND[int(e.band[e.Treal - 1, r.j])], assumed_cost=float(COST_VALS[int(e.band[e.Treal - 1, r.j])]),
                             half_tick=float(half_tick_pct(e.C[e.Treal - 1, r.j])), score_pct=np.nan, exd_days=sc["exd_days"].get(r.code, np.nan),
                             margin_ratio=(mg["LongVol"].get(r.code, np.nan) / mg["ShrtVol"].get(r.code, np.nan)) if mg["ShrtVol"].get(r.code, 0) else np.nan))
    ps = pd.DataFrame(rows)
    if len(ps):
        for m in MODELS:
            pc = sc[f"score_{m}"].rank(pct=True)
            mk = ps["book"].str.startswith(m); ps.loc[mk, "score_pct"] = ps.loc[mk, "code"].map(pc).round(4).values
    ps.to_csv(f or SNAP / "positions.csv", index=False)
    return ps, md


def stop_orders(rp, ev_all):
    """直近の判断の未約定の注文について、停止で外れた件数を台帳ごとに数える(公開するのは件数だけ)。過去の判断の行は残す。"""
    f = SNAP / "stop_orders.csv"; e = rp.e
    cols = ["decision_date", "exec_date", "book", "n_new_short_ns", "n_stopped", "n_new_short", "n_filled_in", "w_per_short", "gross_short", "n_new_long", "n_cover", "n_sell"]
    old = pd.read_csv(f, dtype={"decision_date": str}) if f.exists() else pd.DataFrame(columns=cols)
    pe = ev_all[ev_all["pending"]] if len(ev_all) else ev_all
    if not len(pe):
        return old
    cidx = pd.Index(rp.env.codes); stopped = set(cidx[rp.STOPK[e.Treal]]); rows = []
    for b in PUB:
        x = pe[pe["book"] == b["name"]]; y = pe[pe["book"] == b["name"] + "_ns"]
        a = set(x[x["action"] == "新規売り"]["code"]); n = set(y[y["action"] == "新規売り"]["code"])
        rows.append(dict(decision_date=str(rp.last_dec.date()), exec_date=str(rp.nxt.date()), book=b["name"], n_new_short_ns=len(n), n_stopped=len(n & stopped), n_new_short=len(a),
                         n_filled_in=len(a - n), w_per_short=float(x[x["action"] == "新規売り"]["weight"].mean()) if len(a) else np.nan, gross_short=float(rp.out[b["name"]]["w_s"].sum()),
                         n_new_long=int((x["action"] == "新規買い").sum()), n_cover=int((x["action"] == "買い戻し").sum()), n_sell=int((x["action"] == "売り").sum())))
    so = pd.concat([old[old["decision_date"] != str(rp.last_dec.date())], pd.DataFrame(rows)], ignore_index=True)[cols]
    so.to_csv(f, index=False, float_format="%.6g")
    return so


# ---------------------------------------------------------------- バックテスト側の比較値
REF_RUN = {"v1_i": "B2_tk", "v1_ii": "B2_all", "v1_cap1000": "B2_cap1000", "v1_i_x10": "B2_tk_x10", "v1_ii_x10": "B2_all_x10", "v1_cap1000_x10": "B2_cap1000_x10",
           "v2_i": "T_tk", "v2_ii": "T_all", "v2_cap1000": "T_cap1000", "v2_i_x10": "T_tk_x10", "v2_ii_x10": "T_all_x10", "v2_cap1000_x10": "T_cap1000_x10"}


def write_ref():
    ref = {}
    for b, nm in REF_RUN.items():
        df = pd.read_parquet(SH / "v2" / "runs" / f"{nm}.daily.parquet"); df = df[df["date"] >= "2022-01-01"]
        iso = df["date"].dt.isocalendar(); w = (1 + df["ret"]).groupby([iso["year"].values, iso["week"].values]).prod() - 1
        ref[b] = dict(run=nm, period=f"{df['date'].min().date()}〜{df['date'].max().date()}", n_days=len(df), d_mean=float(df["ret"].mean()), d_std=float(df["ret"].std()),
                      n_weeks=len(w), w_mean=float(w.mean()), w_std=float(w.std(ddof=1)), spread_per_day=float(df["spread"].mean()),
                      ann=float((1 + df["ret"]).prod() ** (245 / len(df)) - 1), w_q05=float(w.quantile(0.05)), w_q95=float(w.quantile(0.95)))
        ref[b]["weeks_for_t2"] = float((2 * ref[b]["w_std"] / ref[b]["w_mean"]) ** 2) if ref[b]["w_mean"] > 0 else None
    (SNAP / "backtest_ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1))
    print("written backtest_ref.json")


# ---------------------------------------------------------------- レポート
def report(rp, ev, led, pn, ps, md, q, msg, so=None):
    cfg = json.loads((SNAP / "config.json").read_text()) if (SNAP / "config.json").exists() else {}
    main = cfg.get("main_model", "v2"); mx = "_x10" if cfg.get("main_excl", False) else ""
    ref = json.loads((SNAP / "backtest_ref.json").read_text()) if (SNAP / "backtest_ref.json").exists() else {}
    e = rp.e; L = []; W = L.append
    nd = e.Treal - 1                                     # 判断日の翌営業日から数えた、実データのある日数
    W(f"# S2 模擬取引の台帳({rp.D.date()} の引け時点)\n")
    W("**発注は一切していない。仮想の建玉と損益の記録。** 4つの関門のうち関門4(模擬取引)の準備で、売買の根拠にしない。"
      "規則は検証 S2 と同じ(週の最終営業日のスコアで判断、翌営業日の引けで約定を想定、スプレッド片道 0.5/0.3/0.1%・貸株料 年1.15%・配当相当額は全額)。"
      "損益は J-Quants の実際の終値で計算した仮想値で、引けの板・実際の約定・逆日歩は入っていない(逆日歩は `reports/short-v3-paper.md` に別に積む)。検証は `reports/short-v2.md`・`reports/short-v3.md`、規則は `docs/experiments.md` の short-v2 節と short-v4 節 (1)。\n")
    W("**2026-12-05 に台帳を作り直した**: 約定予定日の時点で新規売り停止(日証金の申込停止)中の銘柄は建てない版にした。初回(12-04 判断・12-07 引け約定)がまだ約定前で、損益が1日も出ていない時点の作り直しなので、過去の成績は書き換えていない(作り直す前の未約定の台帳は git の履歴 74e3c56 にある)。"
      "停止を無視した従来の版は `_ns` として損益だけ並べる(銘柄別は日証金の表の内容が分かってしまうので公開しない)。\n")
    W(f"- 台帳の開始: 最初の判断日 {min(rp.dec).date()}。直近の判断日 {rp.last_dec.date()}。J-Quants 日足の最終日 {rp.D.date()}。次の想定約定日 {rp.nxt.date()}(引け)。")
    W(f"- 主に見る台帳: **{main}{mx}**({MODELS[main]}、権利落ち10営業日以内の新規売り除外 {'あり' if mx else 'なし'})。{cfg.get('reason', '')}")
    if msg:
        W(f"- 今回の実行: {msg}")
    W("\n## 1. 台帳ごとの状態\n")
    W("| 台帳 | モデル | 除外 | 組み方 | 建玉 売/買(想定約定後) | 未約定の注文(新規売り/買い戻し/新規買い/売り) | 実データの日数 | 累積の仮想損益 | 仮想評価額(1,000万円版) |"); W("|---|---|---|---|---|---|---|---|---|")
    for b in PUB:
        o = rp.out[b["name"]]; x = ps[ps["book"] == b["name"]] if len(ps) else ps
        pe = ev[(ev["book"] == b["name"]) & ev["pending"]] if len(ev) else ev
        cnt = [int((pe["action"] == a).sum()) if len(pe) else 0 for a in ("新規売り", "買い戻し", "新規買い", "売り")]
        live = x[x["status"] != "手仕舞い予定"] if len(x) else x
        cum = (1 + o["df"]["ret"]).prod() - 1 if len(o["df"]) else np.nan
        yen = f"{o['yen']['equity_yen'].iloc[-1]:,.0f}円" if "yen" in o and len(o["yen"]) else ""
        W(f"| {b['name']} | {b['model']} | {'あり' if b['excl'] else 'なし'} | {KINDS[b['kind']]} | {int((live['side'] == '売り').sum()) if len(live) else 0} / {int((live['side'] == '買い').sum()) if len(live) else 0} | "
          f"{cnt[0]} / {cnt[1]} / {cnt[2]} / {cnt[3]} | {nd if nd > 0 else 0} | {pct(cum) if nd > 0 else '—(約定前)'} | {yen} |")
    W("\n「実データの日数」は最初の想定約定日以降で J-Quants の終値が出ている日数。0 のあいだは損益は無い。")
    # 1b. 新規売り停止
    W("\n## 1b. 新規売り停止の反映(件数だけ。銘柄別は公開しない)\n")
    fz = rp.frz.iloc[-1]
    W(f"- 停止の判定に使った情報(直近の判断 {fz['decision_date']}、約定予定日 {fz['exec_date']}): (a) 日証金の申込日 {fz['table_date']}(約定日の前営業日)の表で申込停止(新規売り)の {fz['n_table']} 銘柄"
      + (f"、(b) {fz['list_fetch'][:4]}-{fz['list_fetch'][4:6]}-{fz['list_fetch'][6:]}(UTC)に取得した制限措置等一覧で当初実施日が約定日以前の申込停止(新規売り)のうち (a) に無い {fz['n_list_only']} 銘柄" if fz["list_fetch"] else "、(b) 約定日より前に取得した制限措置等一覧は無い")
      + f"。合計 {fz['n_total']} 銘柄(うち J-Quants のコードに対応 {fz['n_in_universe']})。**約定日当日の申込分の表・当日取得の一覧は使っていない**(当日の夕方以降にしか確定しないため)。約定日に新しく始まる停止のうち (b) の取得後に通知されたものは漏れ、約定日に解除される停止は見送りになる(過去の表では、停止中の銘柄・日の 99.2% は前営業日も停止中)。")
    W("- 売れない分の扱いは short-v3 の再集計(fb)と同じ: 停止中は新規売り・売り増しをしない。売り側は残りの銘柄に等配分(1銘柄 上限2%)、買い側は減らさない。資金1,000万円版は停止中で未保有の銘柄を順位から外し、次点を繰り上げる(売り20銘柄を保つ)。保有中に停止になった建玉は買い戻さない。")
    if rp.warn:
        W("- **注意**: " + " / ".join(rp.warn))
    if so is not None and len(so):
        W("\n| 判断日 | 約定予定日 | 台帳 | 停止を無視した場合の新規売り | うち停止中(建てない) | 建てる新規売り | うち繰り上げ | 1銘柄の比率 | 売り側の合計(約定後) | 新規買い | 買い戻し / 売り |"); W("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in so.tail(len(PUB) * 2).itertuples():
            W(f"| {r.decision_date} | {r.exec_date} | {r.book} | {r.n_new_short_ns} | {r.n_stopped} | **{r.n_new_short}** | {r.n_filled_in} | {r.w_per_short * 100:.3f}% | {r.gross_short * 100:.1f}% | {r.n_new_long} | {r.n_cover} / {r.n_sell} |")
        W("\n全判断日の記録は `snapshots/paper/stop_orders.csv`。停止リストの件数とハッシュは `snapshots/paper/stop_freeze.csv`(リスト本体は data/short/jsf/paper/stops/、git 管理外)。")
    W("\n停止を無視した版(`_ns`)との損益の比較(累積。約定前は —):\n"); W("| 台帳 | 停止中は建てない(主) | 停止を無視(_ns) | 差 |"); W("|---|---|---|---|")
    for b in PUB:
        c1 = (1 + rp.out[b["name"]]["df"]["ret"]).prod() - 1 if nd > 0 else np.nan; c0 = (1 + rp.out[b["name"] + "_ns"]["df"]["ret"]).prod() - 1 if nd > 0 else np.nan
        W(f"| {b['name']} | {pct(c1)} | {pct(c0)} | {pct(c1 - c0) if nd > 0 else '—'} |")
    # 2. 主台帳(資金1,000万円版)
    bn = f"{main}_cap1000{mx}"; x = ps[ps["book"] == bn] if len(ps) else ps
    W(f"\n## 2. 今日の仮の建玉: `{bn}`(資金1,000万円、売り20+買い20、100株単位)\n")
    W("| 区分 | 状態 | コード | 銘柄 | 株数 | 金額(万円、直近終値) | 建てた日 | 建値 | 直近終値 | 含み損益 | 売買代金区分 | 仮定のスプレッド(片道) | 半呼値÷株価 | スコア百分位 | 権利落ちまで(営業日) | 信用倍率 |"); W("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in (x.sort_values(["side", "score_pct"]).itertuples() if len(x) else []):
        ep = r.entry_price if r.entry_price != "" else np.nan
        ur = ((r.last_close / float(ep) - 1) * (-1 if r.side == "売り" else 1)) if np.isfinite(pd.to_numeric(ep, errors="coerce")) else np.nan
        W(f"| {r.side} | {r.status} | {r.code[:4]} | {r.name} | {'' if not np.isfinite(r.shares) else int(r.shares)} | {'' if not np.isfinite(r.shares) else f'{r.shares * r.last_close / 1e4:.1f}'} | {r.entry_date} | {r.entry_price} | {r.last_close:g} | {pct(ur, 1) if np.isfinite(ur) else ''} | "
          f"{r.band} | {r.assumed_cost * 100:.1f}% | {'**' if r.half_tick > r.assumed_cost else ''}{r.half_tick * 100:.2f}%{'**' if r.half_tick > r.assumed_cost else ''} | {r.score_pct * 100:.1f} | {'' if not np.isfinite(r.exd_days) else int(r.exd_days)} | {'' if not np.isfinite(r.margin_ratio) else f'{r.margin_ratio:.1f}'} |")
    if len(x):
        v = x[np.isfinite(x["shares"])]; gs = (v[v["side"] == "売り"]["shares"] * v[v["side"] == "売り"]["last_close"]).sum(); gl = (v[v["side"] == "買い"]["shares"] * v[v["side"] == "買い"]["last_close"]).sum()
        W(f"\n売り建て合計 {gs / 1e4:,.0f}万円、買い合計 {gl / 1e4:,.0f}万円(目標は各1,000万円。100株単位なので1銘柄50万円の目標からずれる)。信用倍率は週次信用残({pd.Timestamp(md).date()} 申込分)の 買い残÷売り残。")
    # 3. 理想版
    for kind in ("i", "ii"):
        bn = f"{main}_{kind}{mx}"; x = ps[(ps["book"] == bn) & (ps["status"] != "手仕舞い予定")] if len(ps) else ps
        if not len(x):
            continue
        W(f"\n## 3-{kind}. 理想版 `{bn}`(比率のみ)\n")
        for sd in ("売り", "買い"):
            y = x[x["side"] == sd]
            if len(y):
                W(f"- {sd} {len(y)} 銘柄(1銘柄 {y['weight'].mean() * 100:.3f}%)。売買代金区分: " + " / ".join(f"{bl} {int((y['band'] == bl).sum())}" for bl in BAND)
                  + f"。権利落ち10営業日以内 {int((y['exd_days'] <= 10).sum())}、信用倍率1.5未満 {int((y['margin_ratio'] < 1.5).sum())}。")
        W("\n全銘柄は `snapshots/paper/positions.csv`。スコアの両端10銘柄:\n"); W("| 区分 | コード | 銘柄 | 比率 | 直近終値 | 売買代金区分 | スコア百分位 | 権利落ちまで | 信用倍率 |"); W("|---|---|---|---|---|---|---|---|---|")
        for sd, asc in (("売り", True), ("買い", False)):
            for r in x[x["side"] == sd].sort_values("score_pct", ascending=asc).head(10).itertuples():
                W(f"| {sd} | {r.code[:4]} | {r.name} | {r.weight * 100:.3f}% | {r.last_close:g} | {r.band} | {r.score_pct * 100:.1f} | {'' if not np.isfinite(r.exd_days) else int(r.exd_days)} | {'' if not np.isfinite(r.margin_ratio) else f'{r.margin_ratio:.1f}'} |")
    # 4. 入れ替え
    W(f"\n## 4. 入れ替え(未約定の注文。想定約定日 {rp.nxt.date()} の引け)\n")
    pe = led[led["status"] == "未約定"]
    W("| 台帳 | 新規売り | 買い戻し | 新規買い | 売り |"); W("|---|---|---|---|---|")
    for b in PUB:
        y = pe[pe["book"] == b["name"]]
        W(f"| {b['name']} | " + " | ".join(str(int((y["action"] == a).sum())) for a in ("新規売り", "買い戻し", "新規買い", "売り")) + " |")
    x10only = ""
    a = set(pe[(pe["book"] == f"{main}_i") & (pe["action"] == "新規売り")]["code"]); b_ = set(pe[(pe["book"] == f"{main}_i_x10") & (pe["action"] == "新規売り")]["code"])
    if a or b_:
        nm = names(); d = sorted(a - b_)
        x10only = f"\n権利落ち除外で新規売りから外れる銘柄({main}_i と {main}_i_x10 の差): {len(d)} 件" + (":" + "、".join(f"{c[:4]} {nm.get(c, '')}" for c in d[:30]) if d else "")
    W(x10only)
    nb = led[led["status"] == "約定できず"]
    W(f"\n約定できなかった注文の累計: {len(nb)} 件" + ("(直近5件: " + " / ".join(f"{r.planned_exec_date} {r.book} {r.code[:4]} {r.action} {r.note}" for r in nb.tail(5).itertuples()) + ")" if len(nb) else "") + "。")
    fu = SNAP / "unit_excluded.csv"
    if fu.exists():
        ue = pd.read_csv(fu, dtype={"code": str}); ue = ue[(ue["decision_date"] == str(rp.last_dec.date())) & (ue["model"] == main)]
        W(f"\n## 5. 単元株・流動性の制約で資金1,000万円版の候補から外れた銘柄(直近の判断日 {rp.last_dec.date()}、モデル {main}。制約が無ければ売り下位20 / 買い上位20 に入っていたもの)\n")
        W("| 区分 | コード | 銘柄 | 終値 | 売買代金20日平均(億円) | 理由 |"); W("|---|---|---|---|---|---|")
        for r in ue.itertuples():
            W(f"| {r.side} | {r.code[:4]} | {r.name} | {r.close:g} | {r.tv20_oku} | {r.reason} |")
        W(f"\n売り {int((ue['side'] == '売り').sum())} / 20、買い {int((ue['side'] == '買い').sum())} / 20 が制約で外れた(代わりに条件を満たす次点が入る)。全判断日の記録は `snapshots/paper/unit_excluded.csv`。")
    # 6. 代理指標
    W("\n## 6. 約定コストの代理指標(J-Quants 日足から取れる範囲。実際の約定ではない)\n")
    dn = led[led["status"] == "約定"]
    if len(dn) and len(q):
        m = dn.merge(q, on=["exec_date", "code"], how="left")
        m["adv"] = np.where(m["action"].isin(["新規売り", "売り"]), -m["close_vs_vwap"], m["close_vs_vwap"])      # 売る側は終値が VWAP より安いと不利、買う側は高いと不利
        mm = m[m["book"].str.startswith(main)]
        W("| 台帳 | 約定件数 | 終値が当日 VWAP 近似より不利だった幅(平均 / 中央値) | 不利だった割合 | 日中値幅÷VWAP(中央値) | 注文額÷当日売買代金(1,000万円版、中央値 / 最大) |"); W("|---|---|---|---|---|---|")
        for bn, g in mm.groupby("book"):
            sh = pd.to_numeric(g["shares"], errors="coerce"); part = sh * g["C"] / g["Va"]
            W(f"| {bn} | {len(g)} | {pct(g['adv'].mean(), 3)} / {pct(g['adv'].median(), 3)} | {(g['adv'] > 0).mean() * 100:.0f}% | {pct(g['range_vs_vwap'].median(), 2)} | " + (f"{pct(part.median(), 2)} / {pct(part.max(), 2)}" if part.notna().any() else "—") + " |")
        W("\n読み方: 引け約定を想定しているので、終値と VWAP の差は「引けで売買すること自体の有利不利」の目安で、スプレッドや自分の注文のインパクトではない。仮定のスプレッド(片道 0.5/0.3/0.1%)が妥当かは、引けの板(最良気配の幅と数量)か実際の少額発注でしか確かめられない。")
    else:
        W("まだ約定が無い(最初の想定約定日の終値が出たら埋まる)。記録する項目: 終値と当日 VWAP 近似(売買代金÷出来高)の差、日中値幅、終値の日中位置、注文額÷当日売買代金(`snapshots/paper/exec_quality.csv`)。")
    if len(ps):
        W("\n呼値から見た下限(半呼値÷株価。通常銘柄の呼値表で計算。気配が1呼値の幅しか無い場合の片道コストで、これより良くはならない)が仮定のスプレッドを超える建玉: "
          + " / ".join(f"{bn} {int((g['half_tick'] > g['assumed_cost']).sum())}/{len(g)}(半呼値の中央値 {g['half_tick'].median() * 100:.2f}%)" for bn, g in ps[ps["book"].str.startswith(main) & ~ps["book"].str.contains("x10")].groupby("book"))
          + "。太字の銘柄(低位株)は仮定のコストでは約定できない。バックテスト全体では建玉の2〜3%(1,000万円版は5〜9%)が該当し、年 0.3〜0.5 ポイント(同 1〜2 ポイント)の追加コストに当たる(`python3 -m src.short.v2_tick`)。")
    W("\n**入っているもの・いないもの**: 日証金の新規売り停止は建てる・建てないの判断に入れた(1b)。逆日歩(品貸料)は損益に入れず、`python3 -m src.short.paper_jsf` が `reports/short-v3-paper.md` に別に積む。証券会社ごとの在庫による売り禁、増担保・日々公表などの取引所の規制、一般信用は入っていない(売り方に不利な方向の漏れ)。週次信用残(J-Quants)から信用倍率だけ付けている。")
    # 7. バックテストとの比較
    W("\n## 7. バックテストの同じ長さの期間との比較\n")
    W("| 台帳 | 模擬: 実データの日数 | 模擬: 累積 | 模擬: スプレッド累計 | バックテスト(2022〜2026)の同じ日数の平均 | 同 90%の範囲(正規近似) | バックテストの版 | 週次の平均÷標準偏差から、t=2 に要る週数 |"); W("|---|---|---|---|---|---|---|---|")
    for b in PUB:
        o = rp.out[b["name"]]; r = ref.get(b["name"]); n = len(o["df"]) - 1 if len(o["df"]) else 0
        x = o["df"].iloc[1:] if len(o["df"]) > 1 else o["df"].iloc[:0]
        cum = (1 + x["ret"]).prod() - 1 if n > 0 else np.nan
        if r:
            mu, sd = r["d_mean"] * max(n, 0), r["d_std"] * np.sqrt(max(n, 0))
            W(f"| {b['name']} | {max(n, 0)} | {pct(cum) if n > 0 else '—'} | {pct(-x['spread'].sum()) if n > 0 else '—'} | {pct(mu) if n > 0 else '—'} | " + (f"{pct(mu - 1.645 * sd)} 〜 {pct(mu + 1.645 * sd)}" if n > 0 else "—")
              + f" | {r['run']}(年率 {pct(r['ann'], 1)}、週次 平均 {pct(r['w_mean'], 2)}・標準偏差 {pct(r['w_std'], 2)}) | {'—' if not r.get('weeks_for_t2') else f'{r["weeks_for_t2"]:.0f}'} |")
    W("\n- バックテストの版は停止・逆日歩なし(short-v2)の数字。逆日歩と新規売り停止を入れると (i)(ii) の年率は 1.3〜4.5 ポイント下がる(`reports/short-v3.md`)。")
    W("- 最初の約定日は建てるだけでスプレッドを払うので、初日はスプレッド分のマイナスから始まる(バックテストの平均には定常状態の回転しか入っていない)。")
    W("- 何週間で何が言えるか: 右端の列のとおり、バックテストどおりの成績でも、損益が偶然でないと言えるまでに 60〜180週かかる。1決算期(13週)では (ii) で期待 +4% に対し 90%の範囲が ±8% で、符号も確定しない。"
      "4〜8週で分かるのは、約定できない注文の頻度、回転とスプレッド支払いがバックテストの水準(週 0.25〜0.3%)と合うか、単元株の制約、信用倍率の分布。")
    W("- この比較で分かるのは「未使用期間でも同じ規則が同じような損益になるか」で、約定コストの仮定が正しいかは分からない(どちらも同じ仮定で計算している)。")
    (SNAP / "paper-daily.md" if os.environ.get("PAPER_DIR") else ROOT / "reports" / "paper-daily.md").write_text("\n".join(L) + "\n")


def main():
    if "--ref" in sys.argv:
        return write_ref()
    SNAP.mkdir(parents=True, exist_ok=True)
    p = Panel(); tdays = trading_days()
    msg = snapshot(p, tdays)
    print(msg or "判断の入力は固定済み")
    rp = replay(p, tdays)
    if rp is None:
        print("判断日の入力がまだ無い。台帳は空"); return
    if isinstance(rp, str):
        print("**台帳は更新していない**: " + rp); return
    ev_all = events(rp)
    pubn = [b["name"] for b in PUB]
    ev = ev_all[ev_all["book"].isin(pubn)] if len(ev_all) else ev_all
    ev_ns = ev_all[~ev_all["book"].isin(pubn)] if len(ev_all) else ev_all
    led = update_ledger(rp, ev); q = update_quality(led); pn = write_pnl(rp); ps, md = write_positions(rp, ev)
    LOC.mkdir(parents=True, exist_ok=True)
    update_ledger(rp, ev_ns, LOC / "ledger_ns.csv"); write_positions(rp, ev_ns, NS, LOC / "positions_ns.csv")       # 停止を無視した版の銘柄別は非公開側
    so = stop_orders(rp, ev_all)
    report(rp, ev, led, pn, ps, md, q, msg, so)
    print("ledger", len(led), led["status"].value_counts().to_dict(), "pnl rows", len(pn), "positions", len(ps))


if __name__ == "__main__":
    main()
