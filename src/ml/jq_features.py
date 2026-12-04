"""ml-v2 段階C: J-Quants(決算サマリー)から作る特徴量グループ J。

入力: data/jquants/fins_summary/YYYYMMDD.json.gz(別担当が取得。読むだけ)。出力: data/ml/wide/j_*.npy、features.json に J を追加。
  python3 -m src.ml.jq_features
開示日時は TDnet と同じ規則で反応日にする(場中まで=当日、引け後=翌営業日)。t の特徴量は反応日 ≤ t の開示だけから作る。
"""
from __future__ import annotations
import gzip, json
import numpy as np
import pandas as pd
from .common import PX, DATA, ML, WIDE, wide_save
from .features import place_ffill, last_idx_matrix, shift

NUM = ["Sales", "OP", "NP", "EPS", "BPS", "Eq", "EqAR", "TA", "CFO", "FSales", "FOP", "FNP", "FEPS", "NxFSales", "NxFOP", "NxFNp",
       "NxFEPS", "FDivAnn", "NxFDivAnn", "DivAnn", "ShOutFY", "TrShFY",
       "NCSales", "NCOP", "NCNP", "NCEq", "NCEqAR", "NCTA", "FNCSales", "FNCOP", "FNCNP", "NxFNCSales", "NxFNCOP", "NxFNCNP"]


def load_fins():
    rows = []
    for f in sorted((DATA / "jquants" / "fins_summary").glob("*.json.gz")):
        b = json.load(gzip.open(f))
        rows.extend(b["data"] if isinstance(b, dict) else b)
    d = pd.DataFrame(rows)
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    d = d[d["Code"].astype(str).str.len() == 5]
    d = d[d["Code"].astype(str).str.endswith("0")].copy()
    d["code"] = d["Code"].astype(str).str[:4]
    d["ts"] = pd.to_datetime(d["DiscDate"].str[:10] + " " + d["DiscTime"].fillna("15:00:00").replace("", "15:00:00").str[:5], format="%Y-%m-%d %H:%M", errors="coerce")
    return d.dropna(subset=["ts"])


def split_factor(px):
    """F[t, j] = t より後の分割比の積(実際の株価 = 分割調整済み株価 × F)。"""
    F = np.ones((px.T, px.N))
    calv = px.cal.values.astype("datetime64[ns]")
    for j, code in enumerate(px.codes):
        ca = DATA / "prices" / "corp_actions" / f"{code}.json"
        if not ca.exists():
            continue
        for s in json.loads(ca.read_text()).get("splits", []):
            r = s["numerator"] / s["denominator"]
            if r > 0:
                i = np.searchsorted(calv, np.datetime64(pd.Timestamp(s["date"], unit="s").normalize()), side="left")
                F[:i, j] *= r
    return F


def main():
    px = PX(); T, N = px.T, px.N
    d = load_fins()
    d["j"] = pd.Index(px.codes).get_indexer(d["code"])
    d = d[d["j"] >= 0].copy()
    calv = px.cal.values.astype("datetime64[ns]")
    day = d["ts"].dt.normalize().values.astype("datetime64[ns]")
    hm = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    close = np.where(d["ts"] >= pd.Timestamp("2024-11-05"), 15 * 60 + 30, 15 * 60)
    i_ge, i_gt = np.searchsorted(calv, day, "left"), np.searchsorted(calv, day, "right")
    d["R"] = np.where(hm.values < close, i_ge, i_gt)
    d = d[d["R"] < T].sort_values(["j", "ts"]).reset_index(drop=True)
    # 連結が無ければ非連結
    for a, b in [("Sales", "NCSales"), ("OP", "NCOP"), ("NP", "NCNP"), ("Eq", "NCEq"), ("EqAR", "NCEqAR"), ("TA", "NCTA"),
                 ("FSales", "FNCSales"), ("FOP", "FNCOP"), ("FNP", "FNCNP"), ("NxFSales", "NxFNCSales"), ("NxFOP", "NxFNCOP"), ("NxFNp", "NxFNCNP")]:
        d[a] = d[a].fillna(d[b])
    is_stmt = d["DocType"].str.contains("FinancialStatements") & ~d["DocType"].str.contains("REIT")
    is_rev = d["DocType"].eq("EarnForecastRevision")
    d = d[is_stmt | is_rev].copy()
    d["is_stmt"] = d["DocType"].str.contains("FinancialStatements")
    fy = d["is_stmt"] & (d["CurPerType"] == "FY")
    # その開示の後に有効な「今期(進行期)の通期予想」
    for k, (f, nx) in {"f_sales": ("FSales", "NxFSales"), "f_op": ("FOP", "NxFOP"), "f_np": ("FNP", "NxFNp"), "f_div": ("FDivAnn", "NxFDivAnn")}.items():
        d[k] = np.where(fy, d[nx], d[f])
    d["f_fy"] = np.where(fy, d["NxtFYEn"], d["CurFYEn"])           # 予想の対象期
    g = d.groupby("j")
    # 予想の修正(同じ対象期の直前の予想との差)
    key = d["j"].astype(str) + "|" + d["f_fy"].astype(str)
    prev_op = d.groupby(key)["f_op"].transform(lambda s: s.ffill().shift())
    first_op = d.groupby(key)["f_op"].transform(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    d["rev_op"] = ((d["f_op"] - prev_op) / prev_op.abs()).clip(-1, 1)
    d.loc[prev_op.isna() | d["f_op"].isna() | (prev_op == 0), "rev_op"] = np.nan
    d["rev_cum"] = ((d["f_op"] - first_op) / first_op.abs()).clip(-1, 1)
    changed = d["rev_op"].abs() > 1e-9
    # 進捗率・増減益率(短信のみ)
    s = d[d["is_stmt"]].copy()
    q = s["CurPerType"].isin(["1Q", "2Q", "3Q"])
    s["prog"] = np.where(q & (s["FOP"] > 0), (s["OP"] / s["FOP"]).clip(-1, 2), np.nan)
    s["prog_ex"] = s["prog"] - s["CurPerType"].map({"1Q": 0.25, "2Q": 0.5, "3Q": 0.75})
    s["fy_year"] = pd.to_datetime(s["CurFYEn"], errors="coerce").dt.year
    s = s.dropna(subset=["fy_year"]).drop_duplicates(["j", "fy_year", "CurPerType"], keep="last")
    prev = s[["j", "fy_year", "CurPerType", "Sales", "OP", "NP"]].copy(); prev["fy_year"] += 1
    s = s.merge(prev, on=["j", "fy_year", "CurPerType"], how="left", suffixes=("", "_py"))
    fyv = s[s["CurPerType"] == "FY"][["j", "fy_year", "Sales", "OP", "NP", "CFO"]].rename(columns=lambda c: c if c in ("j", "fy_year") else c + "_lfy")
    fyv["fy_year"] += 1
    s = s.merge(fyv, on=["j", "fy_year"], how="left")                # 前期の通期実績(進行期の短信に付ける)
    for c in ["Sales", "OP", "NP"]:
        den = s[f"{c}_py"].abs()
        s[f"g_{c}"] = ((s[c] - s[f"{c}_py"]) / den).clip(-2, 2).where(den > 0)
    q = s["CurPerType"].isin(["1Q", "2Q", "3Q"])
    py_prog = (s["OP_py"] / s["OP_lfy"]).where((s["OP_lfy"] > 0))
    s["prog_yoy"] = np.where(q, s["prog"] - py_prog.clip(-1, 2), np.nan)
    # 通期短信では「前期実績」= 今回の実績
    isfy = s["CurPerType"] == "FY"
    for c in ["Sales", "OP", "NP", "CFO"]:
        s[f"{c}_last"] = np.where(isfy, s[c], s[f"{c}_lfy"])
    s["f_op_now"] = np.where(isfy, s["NxFOP"], s["FOP"]); s["f_sales_now"] = np.where(isfy, s["NxFSales"], s["FSales"])
    s["fg_op"] = ((s["f_op_now"] - s["OP_last"]) / s["OP_last"].abs()).clip(-2, 2).where(s["OP_last"].abs() > 0)
    s["fg_sales"] = ((s["f_sales_now"] - s["Sales_last"]) / s["Sales_last"].abs()).clip(-2, 2).where(s["Sales_last"].abs() > 0)
    s["shares"] = s["ShOutFY"] - s["TrShFY"].fillna(0)
    s.loc[s["shares"] <= 0, "shares"] = np.nan

    REG = json.loads((ML / "features.json").read_text())
    def put(name, R, j, v, maxage=None):
        M = place_ffill(T, N, R, j, np.asarray(v, dtype=np.float32))
        if maxage:
            L = last_idx_matrix(T, N, R, j)
            M[(np.arange(T)[:, None] - L) > maxage] = np.nan
        wide_save(name, M); REG[name] = "J"
        return M
    R, j = s["R"].values, s["j"].values
    for c in ["prog", "prog_ex", "prog_yoy", "g_Sales", "g_OP", "g_NP", "fg_op", "fg_sales", "EqAR"]:
        put("j_" + c.lower(), R, j, s[c].values, maxage=130)
    # 修正
    e = d[changed]
    Mrev = place_ffill(T, N, e["R"].values, e["j"].values, e["rev_op"].values.astype(np.float32))
    L = last_idx_matrix(T, N, e["R"].values, e["j"].values)
    age = np.where(L >= 0, np.minimum(np.arange(T)[:, None] - L, 500), np.nan)
    wide_save("j_rev_dsl", age); REG["j_rev_dsl"] = "J"
    wide_save("j_rev_op", np.where(age <= 60, Mrev, np.where(np.isfinite(age), 0.0, np.nan))); REG["j_rev_op"] = "J"
    put("j_rev_cum", d["R"].values, d["j"].values, d["rev_cum"].values, maxage=130)
    # 株価との比
    F = split_factor(px)
    RAW = px["RAW"]
    def state(col, src=s):
        return place_ffill(T, N, src["R"].values, src["j"].values, src[col].values.astype(np.float32))
    sh = s.dropna(subset=["shares"])
    Rs, js = sh["R"].values, sh["j"].values
    sh_adj = place_ffill(T, N, Rs, js, (sh["shares"].values * F[Rs, js]).astype(np.float64))       # 現在の株数ベース
    mcap = sh_adj / F * RAW                                                                      # t 時点の時価総額(円)
    mcap[~np.isfinite(mcap) | (mcap <= 0)] = np.nan
    np.save(WIDE / "_mcap.npy", mcap.astype(np.float32))
    wide_save("j_lmcap", np.log(mcap)); REG["j_lmcap"] = "J"
    wide_save("j_bp", state("Eq") / mcap); REG["j_bp"] = "J"
    dd = d.dropna(subset=["f_np"]); wide_save("j_ep_f", place_ffill(T, N, dd["R"].values, dd["j"].values, dd["f_np"].values.astype(np.float32)) / mcap); REG["j_ep_f"] = "J"
    dd = d.dropna(subset=["f_sales"]); wide_save("j_sp_f", place_ffill(T, N, dd["R"].values, dd["j"].values, dd["f_sales"].values.astype(np.float32)) / mcap); REG["j_sp_f"] = "J"
    sl = s.dropna(subset=["NP_last"]); wide_save("j_ep_a", place_ffill(T, N, sl["R"].values, sl["j"].values, sl["NP_last"].values.astype(np.float32)) / mcap); REG["j_ep_a"] = "J"
    sl = s.dropna(subset=["CFO_last"]); wide_save("j_cfo_p", place_ffill(T, N, sl["R"].values, sl["j"].values, sl["CFO_last"].values.astype(np.float32)) / mcap); REG["j_cfo_p"] = "J"
    # 予想配当(1株)× 開示時点の株数 ÷ 時価総額
    dv = d.dropna(subset=["f_div"]).merge(s[["j", "R", "shares"]].dropna().drop_duplicates(["j", "R"]), on=["j", "R"], how="left")
    dps = place_ffill(T, N, dv["R"].values, dv["j"].values, dv["f_div"].values.astype(np.float32))
    Fd = place_ffill(T, N, dv["R"].values, dv["j"].values, F[dv["R"].values, dv["j"].values].astype(np.float32))   # 開示時点の F
    wide_save("j_dy", dps / (RAW * Fd / F)); REG["j_dy"] = "J"          # 1株配当 ÷ 開示時点の株数ベースに直した株価
    dd = d.dropna(subset=["f_np"])
    wide_save("j_roe_f", (place_ffill(T, N, dd["R"].values, dd["j"].values, dd["f_np"].values.astype(np.float32)) / state("Eq")).clip(-1, 1)); REG["j_roe_f"] = "J"
    tv20 = np.load(WIDE / "_tv20.npy")
    wide_save("j_turn", np.log(tv20 * 245 / mcap + 1e-6)); REG["j_turn"] = "J"
    (ML / "features.json").write_text(json.dumps(REG, ensure_ascii=False, indent=1))
    cov = {"fins_rows": int(len(d)), "first": str(d["ts"].min()), "last": str(d["ts"].max()), "n_J": sum(1 for v in REG.values() if v == "J")}
    (ML / "jq_coverage.json").write_text(json.dumps(cov, indent=1))
    print(cov)


if __name__ == "__main__":
    main()
