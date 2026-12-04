"""J-Quants の決算サマリーから、会社予想の時系列と修正イベントを作り、TDnet の開示一覧と突き合わせる。

入力: data/jquants/fins_summary.parquet(src.collect.jquants --build)、data/events.parquet、data/revisions.parquet
出力: data/jquants/forecast_obs.parquet      通期会社予想の観測値(銘柄×決算期×開示日時)
      data/jquants/forecast_revisions.parquet 修正イベント(直前の観測値と違うもの)
      data/jquants/progress_build_summary.json 件数と突き合わせ結果(レポートが読む)
仕様は docs/experiments.md「進捗率から上方修正を先読みする 第1弾」。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JQ = ROOT / "data" / "jquants"
ITEMS = ["sales", "op", "odp", "np"]


def load_fins() -> pd.DataFrame:
    f = pd.read_parquet(JQ / "fins_summary.parquet")
    t = f["DiscTime"].replace("", None).fillna("23:59:00")
    f["DiscTime"] = np.where(t.str.len() == 5, t + ":00", t)       # 古い年は HH:MM
    f["ts"] = pd.to_datetime(f["DiscDate"] + " " + f["DiscTime"], errors="coerce")
    f["is_reit"] = f["DocType"].str.contains("REIT")
    f["is_stmt"] = f["DocType"].str.contains("FinancialStatements")
    f["is_rev"] = f["DocType"].eq("EarnForecastRevision")
    f["is_divrev"] = f["DocType"].eq("DividendForecastRevision")
    return f


def forecast_obs(f: pd.DataFrame) -> pd.DataFrame:
    """通期会社予想の観測値。四半期短信・修正開示は F系(当期)、通期短信は NxF系(来期=期初予想)。"""
    g = f[~f["is_reit"] & (f["is_stmt"] | f["is_rev"])].copy()
    fy_stmt = g["is_stmt"] & g["CurPerType"].eq("FY")
    cur = pd.DataFrame({"sales": g["FSales"], "op": g["FOP"], "odp": g["FOdP"], "np": g["FNP"]})
    cur_nc = pd.DataFrame({"sales": g["FNCSales"], "op": g["FNCOP"], "odp": g["FNCOdP"], "np": g["FNCNP"]})
    nx = pd.DataFrame({"sales": g["NxFSales"], "op": g["NxFOP"], "odp": g["NxFOdP"], "np": g["NxFNp"]})
    nx_nc = pd.DataFrame({"sales": g["NxFNCSales"], "op": g["NxFNCOP"], "odp": g["NxFNCOdP"], "np": g["NxFNCNP"]})
    con = cur.where(~fy_stmt, nx)
    nc = cur_nc.where(~fy_stmt, nx_nc)
    use_con = con.notna().any(axis=1)
    val = con.where(use_con, nc)
    o = pd.DataFrame({
        "Code": g["Code"], "ts": g["ts"], "DiscDate": g["DiscDate"], "DiscTime": g["DiscTime"], "DiscNo": g["DiscNo"],
        "fy_end": np.where(fy_stmt, g["NxtFYEn"], g["CurFYEn"]),
        "consolidated": use_con, "is_stmt": g["is_stmt"], "is_rev": g["is_rev"],
        "src_per": g["CurPerType"], "DocType": g["DocType"],
    })
    for c in ITEMS:
        o[c] = val[c].values
    o = o[o[ITEMS].notna().any(axis=1) & o["fy_end"].astype(str).str.len().eq(10)]
    o = o.sort_values(["Code", "fy_end", "ts", "is_stmt", "DiscNo"])       # 同時刻なら短信を後(短信の値を採る)
    agg = {c: "last" for c in ITEMS}
    agg.update({"DiscDate": "last", "DiscTime": "last", "DiscNo": "last", "consolidated": "last",
                "is_stmt": "max", "is_rev": "max", "src_per": "last", "DocType": "last"})
    o = o.groupby(["Code", "fy_end", "ts"], as_index=False).agg(agg)
    return o.sort_values(["Code", "fy_end", "ts"]).reset_index(drop=True)


def revisions(o: pd.DataFrame) -> pd.DataFrame:
    o = o.copy()
    grp = o.groupby(["Code", "fy_end"])
    for c in ITEMS:
        prev = grp[c].transform(lambda s: s.ffill().shift(1))            # 直前の(欠損でない)観測値
        o[f"{c}_prev"] = prev
        o[f"{c}_pct"] = (o[c] - prev) / prev.abs().where(prev.abs() > 0)
        o[f"{c}_chg"] = o[c].notna() & prev.notna() & (o[c] != prev)
    o["n_obs_before"] = grp.cumcount()
    o["con_prev"] = grp["consolidated"].shift(1)
    r = o[o[[f"{c}_chg" for c in ITEMS]].any(axis=1)].copy()
    r["con_switch"] = r["con_prev"].notna() & (r["con_prev"] != r["consolidated"])
    # 方向の決め手: 営業利益 → 経常利益 → 純利益(前回・今回とも値があるもの)
    key = np.full(len(r), None, dtype=object)
    for c in ["np", "odp", "op"]:
        ok = (r[c].notna() & r[f"{c}_prev"].notna()).values
        key[ok] = c
    r["key_item"] = key
    kp = np.array([r[f"{k}_prev"].iloc[i] if k else np.nan for i, k in enumerate(key)], dtype=float)
    kc = np.array([r[k].iloc[i] if k else np.nan for i, k in enumerate(key)], dtype=float)
    r["key_prev"], r["key_cur"] = kp, kc
    r["rev_pct"] = (kc - kp) / np.where(np.abs(kp) > 0, np.abs(kp), np.nan)
    r["direction"] = np.where(kc > kp, "up", np.where(kc < kp, "down", "flat"))
    r.loc[r["key_item"].isna(), "direction"] = "na"
    r["op_dir"] = np.where(r["op_chg"], np.where(r["op"] > r["op_prev"], "up", "down"), "none")
    r["via"] = np.where(r["is_stmt"] & r["is_rev"], "同時(短信+修正開示)", np.where(r["is_rev"], "修正開示のみ", "短信内のみ"))
    return r.drop(columns=["con_prev"]).reset_index(drop=True)


def match_tdnet(f: pd.DataFrame, r: pd.DataFrame) -> dict:
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    lo, hi = f["DiscDate"].min(), f["DiscDate"].max()
    ev = ev[(ev["date"] >= lo) & (ev["date"] <= hi) & ~ev["is_fund"]].copy()
    ev["Code"] = ev["company_code"].astype(str)
    ev["d"] = ev["date"].dt.strftime("%Y-%m-%d")
    ev["hm"] = ev["time_hm"]
    j = f[~f["is_reit"]].copy()
    j["hm"] = j["DiscTime"].str[:5]
    j["d"] = j["DiscDate"]
    out = {"period": [lo, hi]}
    # 普通株(プライム・スタンダード・グロース。期間中のどこかの銘柄一覧に載っていたもの)に揃える
    m = pd.read_parquet(JQ / "master.parquet", columns=["Code", "Mkt"])
    common = set(m[m["Mkt"].isin(["0101", "0102", "0104", "0106", "0107", "0111", "0112", "0113"])]["Code"])
    out["jq_rows_not_common"] = int((~j["Code"].isin(common)).sum())
    j = j[j["Code"].isin(common)]
    ev = ev[ev["Code"].isin(common)]
    pairs = [("決算短信", j[j["is_stmt"]], ev[ev["is_tanshin"] & ~ev["is_correction"]]),
             ("業績予想修正", j[j["is_rev"]], ev[ev["is_revision"] & ~ev["is_correction"]])]
    for name, a, b in pairs:
        ka = set(zip(a["Code"], a["d"], a["hm"])); kb = set(zip(b["Code"], b["d"], b["hm"]))
        da = set(zip(a["Code"], a["d"])); db = set(zip(b["Code"], b["d"]))
        out[name] = {
            "jq_n": len(ka), "td_n": len(kb),
            "jq_in_td_time": len(ka & kb), "td_in_jq_time": len(ka & kb),
            "jq_days": len(da), "td_days": len(db), "both_days": len(da & db),
            "jq_only_examples": sorted(da - db)[:8], "td_only_examples": sorted(db - da)[:8],
        }
        # 時刻のずれ(同じ銘柄・同じ日で1件ずつのもの)
        ta = a.drop_duplicates(["Code", "d"], keep=False)[["Code", "d", "hm"]]
        tb = b.drop_duplicates(["Code", "d"], keep=False)[["Code", "d", "hm"]]
        mm = ta.merge(tb, on=["Code", "d"], suffixes=("_jq", "_td"))
        out[name]["one_to_one_days"] = len(mm)
        out[name]["one_to_one_same_time"] = int((mm["hm_jq"] == mm["hm_td"]).sum())
        out[name]["time_diff_examples"] = mm[mm["hm_jq"] != mm["hm_td"]].head(8).values.tolist()
        if name == "業績予想修正":
            # TDnet 側の「修正」には配当予想修正・子会社の修正・タイトルだけの開示も入る。J-Quants の修正+配当修正+短信の日と比べる
            dall = set(zip(j["Code"], j["d"]))
            out[name]["td_days_in_any_jq"] = len(db & dall)
    # 年別の一致率(日単位)
    out["by_year"] = {}
    for name, a, b in pairs:
        a = a[a["Code"].isin(common)]; b = b[b["Code"].isin(common)]
        ya = a.drop_duplicates(["Code", "d"]).assign(y=lambda x: x["d"].str[:4]); yb = b.drop_duplicates(["Code", "d"]).assign(y=lambda x: x["d"].str[:4])
        mm = ya[["Code", "d", "y"]].merge(yb[["Code", "d"]], on=["Code", "d"], how="outer", indicator=True)
        mm["y"] = mm["d"].str[:4]
        out["by_year"][name] = {y: {"both": int((g["_merge"] == "both").sum()), "jq_only": int((g["_merge"] == "left_only").sum()),
                                    "td_only": int((g["_merge"] == "right_only").sum())} for y, g in mm.groupby("y")}
    # data/revisions.parquet(直近40日の PDF/XBRL 抽出)との照合
    rv = pd.read_parquet(ROOT / "data" / "revisions.parquet")
    allev = pd.read_parquet(ROOT / "data" / "events.parquet", columns=["id", "date", "time_hm", "company_code"])
    rv = rv.merge(allev, on="id", how="left")
    rv["Code"] = rv["company_code"].astype(str); rv["d"] = rv["date"].dt.strftime("%Y-%m-%d")
    res = {"n": len(rv), "min": rv["d"].min(), "max": rv["d"].max(), "in_period": int(((rv["d"] >= lo) & (rv["d"] <= hi)).sum())}
    fy = rv[(rv["period"] == "FY") & (rv["d"] >= lo) & (rv["d"] <= hi)]
    res["fy_n"] = len(fy)
    jr = r.assign(d=r["DiscDate"])
    jo = pd.read_parquet(JQ / "forecast_obs.parquet").assign(d=lambda x: x["DiscDate"])
    res["fy_in_jq_obs"] = int(fy.merge(jo[["Code", "d"]].drop_duplicates(), on=["Code", "d"]).shape[0])
    mm = fy.merge(jr.drop_duplicates(["Code", "d"], keep=False), on=["Code", "d"], suffixes=("_td", "_jq"))
    res["fy_matched_to_jq_revision"] = len(mm)
    both_op = mm[mm["op_prev_td"].notna() & mm["op_cur"].notna() & mm["op_prev_jq"].notna() & mm["op"].notna()]
    res["op_both"] = len(both_op)
    res["op_cur_equal"] = int((np.isclose(both_op["op_cur"] * 1e6, both_op["op"], rtol=1e-3, atol=6e5)).sum())
    res["op_prev_equal"] = int((np.isclose(both_op["op_prev_td"] * 1e6, both_op["op_prev_jq"], rtol=1e-3, atol=6e5)).sum())
    sg = lambda a_, b_: np.sign(np.round(a_ - b_, 6))
    res["op_dir_equal"] = int((sg(both_op["op_cur"], both_op["op_prev_td"]) == sg(both_op["op"], both_op["op_prev_jq"])).sum())
    res["dir_both"] = int(mm["direction_td"].isin(["up", "down", "flat"]).sum())
    res["dir_equal"] = int((mm["direction_td"] == mm["direction_jq"]).sum())
    res["dir_cross"] = {f"{a_}|{b_}": int(n) for (a_, b_), n in mm.groupby(["direction_td", "direction_jq"]).size().items()}
    bad = both_op[~np.isclose(both_op["op_prev_td"] * 1e6, both_op["op_prev_jq"], rtol=1e-3, atol=6e5)]
    res["op_prev_mismatch_examples"] = bad[["Code", "d", "source", "op_prev_td", "op_cur", "op_prev_jq", "op"]].head(10).values.tolist()
    out["revisions_parquet"] = res
    return out


def main():
    f = load_fins()
    o = forecast_obs(f)
    r = revisions(o)
    o.to_parquet(JQ / "forecast_obs.parquet", index=False)
    r.to_parquet(JQ / "forecast_revisions.parquet", index=False)
    s = {
        "fins_rows": len(f), "fins_codes": int(f["Code"].nunique()), "fins_min": f["DiscDate"].min(), "fins_max": f["DiscDate"].max(),
        "doctype": f["DocType"].value_counts().to_dict(),
        "pertype_stmt": f[f["is_stmt"] & ~f["is_reit"]]["CurPerType"].value_counts().to_dict(),
        "dup_discno": int(f["DiscNo"].duplicated().sum()),
        "obs": len(o), "rev": len(r),
        "rev_direction": r["direction"].value_counts().to_dict(),
        "rev_op_dir": r["op_dir"].value_counts().to_dict(),
        "rev_via": r["via"].value_counts().to_dict(),
        "rev_by_year": {f"{a}|{b}": int(n) for (a, b), n in r.assign(y=r["DiscDate"].str[:4]).groupby(["y", "direction"]).size().items()},
        "rev_pct_abs_median": float(r["rev_pct"].abs().median()),
        "rev_pct_quantiles": {d: [float(x) for x in g["rev_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])] for d, g in r[r["direction"].isin(["up", "down"])].groupby("direction")},
        "rev_item_changed": {c: int(r[f"{c}_chg"].sum()) for c in ITEMS},
        "rev_via_dir": {f"{a}|{b}": int(n) for (a, b), n in r.groupby(["via", "direction"]).size().items()},
        "rev_key": r["key_item"].fillna("na").value_counts().to_dict(),
        "rev_con_switch": int(r["con_switch"].sum()),
        "rev_pct_q": {k: (None if pd.isna(v) else float(v)) for k, v in r.groupby("direction")["rev_pct"].median().items()},
        "rev_doc_n": int((f["is_rev"] & ~f["is_reit"]).sum()),
        "rev_doc_with_fy_forecast": int((f["is_rev"] & ~f["is_reit"] & (f[["FSales", "FOP", "FOdP", "FNP", "FNCSales", "FNCOP", "FNCOdP", "FNCNP"]].notna().any(axis=1))).sum()),
        "rev_doc_first_obs": int((o["is_rev"] & ~o["is_stmt"] & o.groupby(["Code", "fy_end"]).cumcount().eq(0)).sum()),
        # 短信の中身: 実績・予想がどれだけ埋まっているか
        "stmt_fill": {},
    }
    st = f[f["is_stmt"] & ~f["is_reit"]]
    for per, g in st.groupby("CurPerType"):
        s["stmt_fill"][per] = {"n": len(g), "OP": float(g["OP"].notna().mean()), "NCOP": float(g["NCOP"].notna().mean()),
                               "FOP": float(g["FOP"].notna().mean()), "FNCOP": float(g["FNCOP"].notna().mean()),
                               "NxFOP": float(g["NxFOP"].notna().mean()), "NxFNCOP": float(g["NxFNCOP"].notna().mean()),
                               "Sales": float(g["Sales"].notna().mean()), "NP": float(g["NP"].notna().mean())}
    s["tdnet"] = match_tdnet(f, r)
    (JQ / "progress_build_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(s, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
