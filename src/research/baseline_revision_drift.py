"""基準検証: 業績予想修正・決算短信の開示後ドリフト(TOPIX連動ETFに対する超過リターン)。

時系列の扱い(先読みをしない):
  - 開示時刻が 9:00 より前 (pre)       → その日の寄りで買う(その日が営業日でなければ次の営業日の寄り)
  - 場中 (intraday: 9:00〜大引け)      → 翌営業日の寄りで買う。開示当日の値動き(前日終値→当日終値)は別に記録
  - 大引け以降 (after)                 → 翌営業日の寄りで買う
  - 大引けは 2024-11-05 以降 15:30、それ以前 15:00
  - 規模の区分は「開示日より前の20営業日の売買代金(終値×出来高)の中央値」。開示日以降の情報は使わない。
  - リターン: エントリー日の寄り(配当・分割調整後)→ h営業日後の終値。h=0 はエントリー当日の引け。
    超過リターン = 個別 − ベンチマーク(TOPIX連動ETF5本の合成、同じ寄り→同じ終値)。
  - 寄りが付かなかった(始値なし/出来高0)イベントは除外し、件数を記録する。

コスト(片道、保守的な仮定。実測スプレッドではない):
  売買代金中央値 10億円以上 0.05% / 1〜10億円 0.10% / 0.3〜1億円 0.30% / 0.3億円未満 0.50%。往復で2倍を引く。

出力: reports/baseline-revision-drift.md, data/research/baseline_events.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PX = ROOT / "data" / "prices" / "daily"
REPORT = ROOT / "reports" / "baseline-revision-drift.md"
FINDINGS = ROOT / "reports" / "baseline-revision-drift.findings.md"
BENCH = "1306"   # 営業日カレンダーの基準。超過リターンの基準は合成系列 "BENCH"
HORIZONS = [0, 1, 5, 20, 60]
SIZE_BINS = [0, 3e7, 1e8, 1e9, np.inf]
SIZE_LABELS = ["<0.3億円", "0.3〜1億円", "1〜10億円", "10億円以上"]
COST_ONEWAY = {"<0.3億円": 0.005, "0.3〜1億円": 0.003, "1〜10億円": 0.001, "10億円以上": 0.0005}


# ---------------------------------------------------------------- 価格行列
BENCH_ETFS = ["1306", "1305", "1308", "1348", "1475"]   # いずれも TOPIX 連動ETF


def load_prices():
    """戻り値: cal(営業日), AO(調整後始値), AC(調整後終値, 取引なし日は前日値), TV20, BAD(データ異常日), bench_info

    ベンチマークは TOPIX連動ETF 5本の日次リターン(前日終値→寄り、前日終値→終値)の中央値をつないだ合成系列。
    理由: Yahoo の 1306 は 2015-01-05 より前が1/10に調整されておらず、2026-03-30/31 は二重に調整されていて
    単独では使えない(終値が1日で -90% / +948% になる)。中央値なら1本の異常は消える。
    個別株も、終値が前日比 +100%超 または -50%未満 の日はデータ異常とみなし、その日を含む区間のリターンは欠損にする。
    """
    files = sorted(PX.glob("*.parquet"))
    bench = pd.read_parquet(PX / f"{BENCH}.parquet").set_index("date")
    # Yahoo は祝日に出来高0のダミー行を返すことがある(2017-08〜2018-12 で確認)。1306 に出来高がある日だけを営業日とする
    cal = bench.index[bench["open"].notna() & (bench["volume"].fillna(0) > 0)]
    ao, ac, tv, bad = {}, {}, {}, {}
    for f in files:
        d = pd.read_parquet(f).set_index("date")
        d = d[~d.index.duplicated()].reindex(cal)
        f_adj = d["adjclose"] / d["close"]
        traded = d["open"].notna() & (d["volume"].fillna(0) > 0)
        ao[f.stem] = (d["open"] * f_adj).where(traded)
        last = d["adjclose"].last_valid_index()
        first = d["adjclose"].first_valid_index()
        c = d["adjclose"].ffill()
        t = (d["close"] * d["volume"]).fillna(0.0)
        if first is not None:
            c[(c.index > last)] = np.nan
            t[(t.index < first) | (t.index > last)] = np.nan
        ac[f.stem] = c
        tv[f.stem] = t
        r = c / c.shift() - 1
        bad[f.stem] = (r > 1.0) | (r < -0.5)
    AO, AC, TV, BAD = pd.DataFrame(ao), pd.DataFrame(ac), pd.DataFrame(tv), pd.DataFrame(bad)
    etfs = [e for e in BENCH_ETFS if e in AC.columns]
    cc = AC[etfs] / AC[etfs].shift() - 1
    on = AO[etfs] / AC[etfs].shift() - 1
    ok = (cc.abs() < 0.2) & (on.abs() < 0.2)          # ETF の異常日は中央値の計算から外す
    cc_m, on_m = cc.where(ok).median(axis=1).fillna(0.0), on.where(ok).median(axis=1).fillna(0.0)
    bc = (1 + cc_m).cumprod()
    bo = bc.shift().fillna(1.0) * (1 + on_m)
    AC["BENCH"], AO["BENCH"], TV["BENCH"], BAD["BENCH"] = bc, bo, np.nan, False
    info = dict(etfs=etfs, n_etf_min=int(ok.sum(axis=1).iloc[1:].min()),
                n_bad_days=int(BAD.values.sum()), n_bad_codes=int((BAD.sum() > 0).sum()),
                corr={e: float(cc[e].where(ok[e]).corr(cc_m)) for e in etfs})
    TV20 = TV.rolling(20, min_periods=10).median()
    return cal, AO, AC, TV20, BAD, info


# ---------------------------------------------------------------- イベント
def build_events(cal, AO, AC, TV20, BAD):
    ev = pd.read_parquet(ROOT / "data" / "events.parquet")
    ev = ev[~ev["is_fund"] & ev["company_code"].str.endswith("0")]
    ev = ev[ev["is_revision"] | ev["is_tanshin"] | ev["is_div_revision"]].copy()
    ev = ev[ev["date"] >= cal[0]]
    rv = ROOT / "data" / "revisions.parquet"
    if rv.exists():
        r = pd.read_parquet(rv)[["id", "source", "key_item", "rev_pct", "direction"]]
        ev = ev.merge(r.rename(columns={"source": "rev_source", "direction": "rev_dir"}), on="id", how="left")
    else:
        ev["rev_source"] = None; ev["rev_dir"] = None; ev["rev_pct"] = np.nan

    # 同じ銘柄・同じ日に決算短信があるか
    tan = ev[ev["is_tanshin"]][["code", "date"]].drop_duplicates().assign(with_tanshin=True)
    ev = ev.merge(tan, on=["code", "date"], how="left")
    ev["with_tanshin"] = ev["with_tanshin"].fillna(False).astype(bool)

    calv = cal.values
    d0 = ev["date"].values
    i_ge = np.searchsorted(calv, d0, side="left")      # d0 以降で最初の営業日
    i_gt = np.searchsorted(calv, d0, side="right")     # d0 より後で最初の営業日
    is_td = (i_ge < len(calv)) & (calv[np.minimum(i_ge, len(calv) - 1)] == d0)
    pre = (ev["session"] == "pre").values
    e_idx = np.where(pre & is_td, i_ge, i_gt)
    ev["e_idx"] = e_idx
    ev["d0_idx"] = np.where(is_td, i_ge, -1)            # 開示日が営業日ならその位置
    ev["prev_idx"] = i_ge - 1                           # 開示日より前の最後の営業日
    ev["has_price"] = ev["code"].isin(AO.columns)
    n_all = len(ev)
    listed = set(pd.read_parquet(ROOT / "data" / "universe" / "listed.parquet")["code"])
    ev["listed_now"] = ev["code"].isin(listed)
    surv = ev.groupby(ev["date"].dt.year)["has_price"].agg(["size", "sum"])
    surv_codes = ev.groupby(ev["date"].dt.year).apply(lambda g: pd.Series({
        "codes": g["code"].nunique(), "codes_px": g.loc[g["has_price"], "code"].nunique(),
        "codes_oos": g.loc[~g["has_price"] & g["listed_now"], "code"].nunique(),
        "codes_delisted": g.loc[~g["has_price"] & ~g["listed_now"], "code"].nunique()}))
    ev = ev[ev["has_price"] & (ev["e_idx"] < len(cal)) & (ev["prev_idx"] >= 0)].copy()

    col = AO.columns.get_indexer(ev["code"])
    n = len(cal)
    AOv, ACv, TVv = AO.values, AC.values, TV20.values
    bcol = AO.columns.get_loc("BENCH")
    CB = np.vstack([np.zeros((1, BAD.shape[1])), BAD.values.cumsum(axis=0)])   # CB[i+1]-CB[j] = j..i の異常日数

    def has_bad(i0, i1):
        """営業日位置 i0..i1(両端含む)にデータ異常日があるか"""
        i0c, i1c = np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1)
        return (CB[i1c + 1, col] - CB[i0c, col]) > 0
    e = ev["e_idx"].values
    ent = AOv[e, col]
    bent = AOv[e, bcol]
    ev["entry_date"] = cal[e]
    ev["entry_open_ok"] = ~np.isnan(ent)
    ev["tv20"] = TVv[ev["prev_idx"].values, col]
    for h in HORIZONS:
        x = e + h
        valid = x < n
        xi = np.minimum(x, n - 1)
        valid = valid & ~has_bad(e, xi)
        r = np.where(valid, ACv[xi, col] / ent - 1, np.nan)
        b = np.where(valid, ACv[xi, bcol] / bent - 1, np.nan)
        ev[f"ret{h}"] = r
        ev[f"ex{h}"] = r - b
    # 反応日の超過リターン(終値→終値): 場中開示は開示当日、それ以外はエントリー日
    react_idx = np.where((ev["session"] == "intraday").values & (ev["d0_idx"].values >= 0), ev["d0_idx"].values, e)
    p = np.maximum(react_idx - 1, 0)
    ev["react_idx"] = react_idx
    ev["react_ex"] = np.where(has_bad(react_idx, react_idx), np.nan,
                              (ACv[react_idx, col] / ACv[p, col] - 1) - (ACv[react_idx, bcol] / ACv[p, bcol] - 1))
    # 寄り前後の分解(場中・引け後開示のみ意味がある): 前日終値→エントリー寄り のギャップ
    pe = np.maximum(e - 1, 0)
    ev["gap_ex"] = np.where(has_bad(e, e), np.nan, (ent / ACv[pe, col] - 1) - (bent / ACv[pe, bcol] - 1))
    # 反応日の翌営業日寄りで入る場合(PEAD型)
    e2 = react_idx + 1
    ok2 = e2 < n
    e2c = np.minimum(e2, n - 1)
    ent2, bent2 = AOv[e2c, col], AOv[e2c, bcol]
    ev["entry2_ok"] = ok2 & ~np.isnan(ent2)
    for h in HORIZONS:
        x = e2 + h
        xi = np.minimum(x, n - 1)
        valid = ok2 & (x < n) & ~has_bad(e2c, xi)
        ev[f"pex{h}"] = np.where(valid, (ACv[xi, col] / ent2 - 1) - (ACv[xi, bcol] / bent2 - 1), np.nan)
    ev["size"] = pd.cut(ev["tv20"], SIZE_BINS, labels=SIZE_LABELS, right=False).astype(object)
    ev["cost_rt"] = ev["size"].map(COST_ONEWAY).astype(float) * 2
    ev["year"] = ev["entry_date"].dt.year
    return ev, surv, surv_codes, n_all


def placebo(cal, AO, AC, TV20, BAD, bounds, n_sample=600_000, seed=0):
    """無作為に選んだ(銘柄, 営業日)で同じ計算をする。イベントと無関係に、
    「その銘柄をその日の寄りで買って持つ」と対ベンチマークでどうなるか(小型株とTOPIXの差、寄り→引けの癖)を測る。"""
    rng = np.random.default_rng(seed)
    codes = [c for c in AO.columns if c != "BENCH" and c not in BENCH_ETFS]
    cols = AO.columns.get_indexer(codes)
    n = len(cal)
    e = rng.integers(21, n, n_sample)
    col = rng.choice(cols, n_sample)
    AOv, ACv, TVv = AO.values, AC.values, TV20.values
    bcol = AO.columns.get_loc("BENCH")
    CB = np.vstack([np.zeros((1, BAD.shape[1])), BAD.values.cumsum(axis=0)])
    ent, bent, tv = AOv[e, col], AOv[e, bcol], TVv[e - 1, col]
    keep = ~np.isnan(ent) & ~np.isnan(tv)
    e, col, ent, bent, tv = e[keep], col[keep], ent[keep], bent[keep], tv[keep]
    out = pd.DataFrame({"entry_date": cal[e], "year": cal[e].year,
                        "size": pd.cut(tv, SIZE_BINS, labels=SIZE_LABELS, right=False).astype(object)})
    out["cost_rt"] = out["size"].map(COST_ONEWAY).astype(float) * 2
    for h in HORIZONS:
        x = e + h
        xi = np.minimum(x, n - 1)
        valid = (x < n) & ~((CB[xi + 1, col] - CB[e, col]) > 0)
        v = np.where(valid, (ACv[xi, col] / ent - 1) - (ACv[xi, bcol] / bent - 1), np.nan)
        lo, hi = bounds[h]
        out[f"ex{h}"] = np.clip(v, lo, hi)
    return out


# ---------------------------------------------------------------- 集計
def wins(s: pd.Series, lo=0.005, hi=0.995) -> pd.Series:
    if len(s) < 50:
        return s
    a, b = s.quantile([lo, hi])
    return s.clip(a, b)


def stat(df: pd.DataFrame, col: str, cost: bool = True, side: int = 1) -> dict:
    """side=+1 買い / -1 売り側として見た場合。値は main で打ち切り済み。"""
    d = df[[col, "entry_date", "cost_rt"]].dropna(subset=[col])
    if d.empty:
        return dict(n=0)
    x = d[col] * side
    # 日付クラスタ頑健な標準誤差: 同じエントリー日のイベントは1つの塊として扱う
    dev = (x - x.mean()).groupby(d["entry_date"]).sum()
    se = np.sqrt((dev ** 2).sum()) / len(x)
    t = x.mean() / se if len(dev) > 2 and se > 0 else np.nan
    daily = dev
    out = dict(n=len(x), mean=x.mean(), median=x.median(), win=(x > 0).mean(), t=t, days=len(daily))
    if cost:
        out["net"] = (x - d["cost_rt"].fillna(0.01)).mean()
    return out


def fmt_pct(v, nd=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:+.{nd}f}%"


def table_h(df: pd.DataFrame, prefix="ex", side=1) -> str:
    rows = ["| 保有 | 件数 | 平均超過 | 中央値 | 勝率 | t値(日付単位) | コスト控除後平均 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for h in HORIZONS:
        s = stat(df, f"{prefix}{h}", side=side)
        if s["n"] == 0:
            rows.append(f"| {h_label(h)} | 0 | | | | | |")
            continue
        rows.append(f"| {h_label(h)} | {s['n']:,} | {fmt_pct(s['mean'])} | {fmt_pct(s['median'])} | {s['win']*100:.1f}% | "
                    f"{s['t']:.2f} | {fmt_pct(s['net'])} |")
    return "\n".join(rows)


def h_label(h):
    return "エントリー当日引け" if h == 0 else f"{h}営業日後"


def table_by(df: pd.DataFrame, by: str, hs=(1, 5, 20, 60), prefix="ex", order=None, side=1) -> str:
    head = f"| {by_label(by)} | 件数 |" + "".join(f" {h}日 平均 | {h}日 控除後 | {h}日 t |" for h in hs)
    rows = [head, "|---|---:|" + "---:|---:|---:|" * len(hs)]
    keys = order or sorted(df[by].dropna().unique())
    for k in keys:
        g = df[df[by] == k]
        if g.empty:
            continue
        cells = ""
        for h in hs:
            s = stat(g, f"{prefix}{h}", side=side)
            cells += " | | |" if s["n"] == 0 else f" {fmt_pct(s['mean'])} | {fmt_pct(s['net'])} | {s['t']:.2f} |"
        rows.append(f"| {k} | {len(g):,} |{cells}")
    return "\n".join(rows)


def by_label(by):
    return {"size": "売買代金(20日中央値)", "year": "年", "session": "開示時刻", "react_bin": "反応日の超過リターン",
            "size_class": "TOPIX規模区分(現在)", "rev_bin": "修正率", "with_tanshin": "同日に決算短信"}.get(by, by)


def hyp_row(name, df, prefix="ex"):
    adj = "adj" if prefix == "ex" else "padj"
    r = dict(name=name, n=len(df))
    for h in (5, 20, 60):
        s1, s2 = stat(df, f"{prefix}{h}"), stat(df, f"{adj}{h}")
        r[h] = (s1.get("mean", np.nan), s2.get("mean", np.nan), s2.get("t", np.nan))
    return r


def dedup(df):
    return df.sort_values("pubdate").drop_duplicates(["code", "entry_date"])


def main() -> int:
    cal, AO, AC, TV20, BAD, binfo = load_prices()
    ev, surv, surv_codes, n_all = build_events(cal, AO, AC, TV20, BAD)
    (ROOT / "data" / "research").mkdir(parents=True, exist_ok=True)
    ev.to_parquet(ROOT / "data" / "research" / "baseline_events.parquet", index=False)
    uni = pd.read_parquet(ROOT / "data" / "universe" / "listed.parquet")[["code", "market", "size_class"]]
    ev = ev.merge(uni, on="code", how="left")
    n_noopen = int((~ev["entry_open_ok"]).sum())
    base = ev[ev["entry_open_ok"]].copy()
    # 外れ値の丸め: 全イベントの分布で保有期間ごとに上下0.5%点を求め、その値で打ち切る(小さい区分でも同じ基準)
    clip_note, bounds = [], {}
    for h in HORIZONS:
        for pre_ in ("ex", "pex"):
            c = f"{pre_}{h}"
            lo, hi = base[c].quantile([0.005, 0.995])
            base[c] = base[c].clip(lo, hi)
            if pre_ == "ex":
                bounds[h] = (lo, hi)
                clip_note.append(f"{h_label(h)} {lo * 100:+.1f}%〜{hi * 100:+.1f}%")

    plc = placebo(cal, AO, AC, TV20, BAD, bounds)
    pm = plc.groupby(["year", "size"])[[f"ex{h}" for h in HORIZONS]].mean()
    pm.columns = [f"plc{h}" for h in HORIZONS]
    base = base.merge(pm.reset_index(), on=["year", "size"], how="left")
    for h in HORIZONS:
        base[f"adj{h}"] = base[f"ex{h}"] - base[f"plc{h}"]      # 同じ年・同じ売買代金区分の無作為日の平均を引いた値
        base[f"padj{h}"] = base[f"pex{h}"] - base[f"plc{h}"]

    L: list[str] = []
    A = L.append
    A("# 基準検証: 業績予想修正・決算短信の開示後ドリフト\n")
    A(f"- 生成: `python -m src.research.baseline_revision_drift`(表は自動生成。数字を手で書き換えていない)")
    A(f"- 開示データ: {ev['date'].min():%Y-%m-%d}〜{ev['date'].max():%Y-%m-%d}(TDnet一覧, webapi.yanoshin.jp)")
    A(f"- 株価: Yahoo Finance chart API の日足 {len(AO.columns) - 1 - len(binfo['etfs']):,} 銘柄(現在上場している銘柄のみ)、"
      f"{cal[0]:%Y-%m-%d}〜{cal[-1]:%Y-%m-%d}({len(cal):,} 営業日)。")
    A(f"- ベンチマーク: TOPIX連動ETF {len(binfo['etfs'])} 本({', '.join(binfo['etfs'])})の日次リターン(配当込み調整後)の中央値をつないだ合成系列。"
      "1306 単独は Yahoo のデータが壊れていて使えなかった(2015-01-05 より前が1/10に調整されておらず、2026-03-30/31 は二重調整)。"
      f"合成系列と各ETFの日次リターンの相関: " + "、".join(f"{k} {v:.3f}" for k, v in binfo["corr"].items()) + "。TOPIX指数そのものとの照合はできていない。")
    A(f"- 個別株のデータ異常(終値が前日比 +100%超 / -50%未満): {binfo['n_bad_days']} 日・{binfo['n_bad_codes']} 銘柄。その日をまたぐリターンは欠損扱い。"
      "これより小さい調整ミスが残っている可能性はある。")
    A("- 超過リターン = 個別銘柄(寄り→h営業日後終値、配当・分割調整後) − ベンチマークの同区間。"
      "平均は外れ値を丸めた値(全イベントの上下0.5%点で打ち切り)。t値はエントリー日でクラスタした標準誤差で計算(同じ日のイベントは独立とみなさない)。")
    A("- コスト控除後 = 平均超過 − 往復コスト(片道: 売買代金10億円以上0.05% / 1〜10億円0.10% / 0.3〜1億円0.30% / 0.3億円未満0.50%。仮定値であり実測ではない)。")
    A("- **時価総額別は出せていない**(発行済株式数の時系列を無料で取れていない)。代わりに開示前20営業日の売買代金中央値で分けた。")
    A("- 打ち切りの範囲: " + "、".join(clip_note) + "\n")
    if FINDINGS.exists():
        A(FINDINGS.read_text(encoding="utf-8").rstrip() + "\n")

    # ---- データの欠け
    A("## 0. データの欠け(生存バイアス)\n")
    A("株価は現在上場している銘柄しか取れていない(Yahooは上場廃止銘柄を返さない: 6502, 9437, 8028 で 404 を確認)。"
      "対象イベント(業績予想修正・決算短信・配当予想修正、普通株)のうち株価が無くて落ちた割合:\n")
    A("| 年 | イベント件数 | 株価あり | 欠落率 | 開示した銘柄数 | 株価あり | 現在も上場だが対象外/未取得 | 上場廃止等で株価なし | 上場廃止等の割合 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for y in surv.index:
        s, c = surv.loc[y], surv_codes.loc[y]
        A(f"| {y} | {int(s['size']):,} | {int(s['sum']):,} | {(1 - s['sum'] / s['size']) * 100:.1f}% | "
          f"{int(c['codes']):,} | {int(c['codes_px']):,} | {int(c['codes_oos']):,} | {int(c['codes_delisted']):,} | "
          f"{c['codes_delisted'] / c['codes'] * 100:.1f}% |")
    A("\n「現在も上場だが対象外/未取得」は TOKYO PRO Market など株価取得の対象にしていない銘柄と、Yahooが返さなかった銘柄。")
    A(f"\n- 株価のあるイベントのうち、エントリー日に寄りが付かず除外: {n_noopen:,} 件 / {len(ev):,} 件")
    A("- 欠落しているのは上場廃止(TOB・MBO・合併・破綻)銘柄。TOBで消えた銘柄は上振れ側、破綻は下振れ側で、"
      "結果への影響の向きは一概に言えない。古い年ほど欠落が大きいので、古い年の数字ほど信用度は下がる。\n")

    A("## 0b. 比較の物差し: 無作為に選んだ銘柄・日(イベントと無関係)\n")
    A(f"無作為の(銘柄, 営業日){len(plc):,} 組について、その日の寄りで買った場合の同じ超過リターン。"
      "ここがゼロでない分は、開示とは関係のない「小型株と TOPIX の差」や「寄り→引けの癖」。"
      "以下の各節の数字は、この表と比べて読む必要がある。\n")
    A(table_h(plc)); A("")
    A("売買代金別:\n"); A(table_by(plc, "size", order=SIZE_LABELS)); A("")
    A("年別:\n"); A(table_by(plc, "year")); A("")

    hyp = []  # (名前, 件数, 20日平均, t)

    def section(title, df, note="", side=1, prefix="ex", by_year=True, by_size=True):
        df = dedup(df)
        A(f"## {title}\n")
        if note:
            A(note + "\n")
        A(f"対象 {len(df):,} 件({df['entry_date'].min():%Y-%m-%d}〜{df['entry_date'].max():%Y-%m-%d})" if len(df) else "対象 0 件")
        if len(df) == 0:
            A(""); return
        A("")
        A(table_h(df, prefix=prefix, side=side))
        A("")
        if by_size:
            A("売買代金別:\n")
            A(table_by(df, "size", order=SIZE_LABELS, prefix=prefix, side=side))
            A("")
        if by_year:
            A("年別:\n")
            A(table_by(df, "year", prefix=prefix, side=side))
            A("")
        hyp.append(hyp_row(title, df, prefix))

    rev = base[base["is_revision"]]
    section("1. 業績予想修正: タイトルに「上方修正」等を含むもの(買い)", rev[rev["title_dir"] == "up"],
            "方向はタイトルの語だけで判定(「上方修正」「増額」)。2012年から取れる唯一の方向データ。"
            "会社が自分で「上方」と書く開示に偏る(下方をタイトルに書く会社は少ない)点に注意。")
    A("同日に決算短信があるかどうか別:\n")
    d = dedup(rev[rev["title_dir"] == "up"])
    A(table_by(d.assign(with_tanshin=d["with_tanshin"].map({True: "あり", False: "なし"})), "with_tanshin")); A("")
    A("開示時刻別:\n"); A(table_by(d, "session", order=["pre", "intraday", "after"])); A("")
    di = d[(d["session"] == "intraday") & (d["d0_idx"] >= 0)]
    if len(di):
        A(f"場中開示 {len(di):,} 件の開示当日(前日終値→当日終値)の超過リターン: 平均 {fmt_pct(wins(di['react_ex'].dropna()).mean())}、"
          f"中央値 {fmt_pct(di['react_ex'].median())}。これは開示前の値動きも含み、翌日寄りで買う人には取れない部分。\n")
    da = d[d["session"] == "after"]
    if len(da):
        A(f"引け後開示 {len(da):,} 件の翌営業日の寄りギャップ(前日終値→寄り、対ベンチマーク): 平均 {fmt_pct(wins(da['gap_ex'].dropna()).mean())}、"
          f"中央値 {fmt_pct(da['gap_ex'].median())}。これも翌日寄りで買う人には取れない部分。\n")

    section("2. 業績予想修正: タイトルに「下方修正」等を含むもの(超過リターンそのまま。マイナスなら下がっている)",
            rev[rev["title_dir"] == "down"], "コスト控除後の列は買った場合の値で、空売りの損益ではない。", by_year=True)
    section("3. 業績予想修正: 方向不明も含む全件(符号なしの参考値)", rev,
            "方向を見ずに全部買った場合。上方と下方が混ざるので、これ自体は戦略ではなく基準値。")

    # XBRL/PDF で方向が分かるもの
    if "rev_dir" in base and base["rev_dir"].notna().any():
        rx = base[base["is_revision"] & base["rev_dir"].notna()]
        note = ("修正開示の XBRL / PDF 本文から「前回予想→今回予想」を抽出できた分。TDnet のファイルは約1か月で消えるため、"
                "**直近約1か月(1シーズン)だけ**。60営業日後はまだ経過しておらず、20営業日後も一部のみ。")
        section("4a. 業績予想修正: 数値で上方(XBRL/PDF、買い)", rx[rx["rev_dir"] == "up"], note, by_year=False)
        section("4b. 業績予想修正: 数値で下方(XBRL/PDF、超過リターンそのまま)", rx[rx["rev_dir"] == "down"], by_year=False)
        rx = dedup(rx).copy()
        rx["rev_bin"] = pd.cut(rx["rev_pct"], [-np.inf, -0.3, -0.1, -1e-9, 1e-9, 0.1, 0.3, np.inf],
                               labels=["-30%以下", "-30〜-10%", "-10〜0%", "据え置き(0%)", "0〜+10%", "+10〜+30%", "+30%超"]).astype(object)
        A("修正率(営業利益優先、(今回−前回)/|前回|)の大きさ別。前回予想が赤字や0に近いと率は大きく振れる。「据え置き」は営業利益(無ければ経常利益)が変わらず純利益などだけ変わった修正:\n")
        A(table_by(rx, "rev_bin", hs=(0, 1, 5, 20), order=["-30%以下", "-30〜-10%", "-10〜0%", "据え置き(0%)", "0〜+10%", "+10〜+30%", "+30%超"])); A("")
        A("寄りギャップ(前日終値→エントリー寄り、対ベンチマーク)の平均。修正の情報がどれだけ寄りで織り込まれるか:\n")
        A("| 修正率 | 件数 | 寄りギャップ平均 | 中央値 |"); A("|---|---:|---:|---:|")
        for k in ["-30%以下", "-30〜-10%", "-10〜0%", "据え置き(0%)", "0〜+10%", "+10〜+30%", "+30%超"]:
            g = rx[(rx["rev_bin"] == k) & (rx["session"] != "pre")]["gap_ex"].dropna()
            if len(g):
                A(f"| {k} | {len(g):,} | {fmt_pct(g.mean())} | {fmt_pct(g.median())} |")
        A("")

    tan = base[base["is_tanshin"]]
    section("5. 決算短信(通期)発表: 全件(符号なしの参考値)", tan[tan["tanshin_kind"] == "fy"], by_size=True)
    section("6. 決算短信(四半期)発表: 全件(符号なしの参考値)", tan[tan["tanshin_kind"] != "fy"], by_size=True)

    # 反応日の符号で分ける(PEAD型)。エントリーは反応日の翌営業日寄り
    bins = [-np.inf, -0.05, -0.02, 0.02, 0.05, np.inf]
    labels = ["-5%以下", "-5〜-2%", "-2〜+2%", "+2〜+5%", "+5%以上"]
    for name, df in [("7. 決算短信(通期+四半期): 発表への初日の反応で分け、その翌営業日寄りで買う", tan),
                     ("8. 業績予想修正(全件): 開示への初日の反応で分け、その翌営業日寄りで買う", rev)]:
        d = df[df["entry2_ok"] & df["react_ex"].notna()].copy()
        d["react_bin"] = pd.cut(d["react_ex"], bins, labels=labels).astype(object)
        d = d.sort_values("pubdate").drop_duplicates(["code", "react_idx"])
        d["entry_date"] = cal[np.minimum(d["react_idx"].values + 1, len(cal) - 1)]
        A(f"## {name}\n")
        A("方向データの代わりに「市場の初日の反応(終値→終値、対ベンチマーク)」を符号に使う。反応日の終値を見てから翌営業日の寄りで入るので先読みはない。"
          "場中開示は開示当日を反応日とする。超過リターンはその寄りから数える。\n")
        A(f"対象 {len(d):,} 件\n")
        A(table_by(d, "react_bin", order=labels, prefix="pex")); A("")
        for lab in ("+5%以上", "-5%以下"):
            g = d[d["react_bin"] == lab]
            A(f"反応 {lab} の売買代金別({len(g):,} 件):\n"); A(table_by(g, "size", order=SIZE_LABELS, prefix="pex")); A("")
            hyp.append(hyp_row(f"{name.split(":")[0]}: 初日の反応{lab} → 翌営業日寄りで買い", g, "pex"))
        g = d[d["react_bin"] == "+5%以上"]
        A("反応 +5%以上 の年別:\n"); A(table_by(g, "year", prefix="pex")); A("")

    dv = base[base["is_div_revision"]]
    section("9. 配当予想の修正: タイトルに「増配」「復配」(買い)", dv[dv["div_dir"] == "up"], by_year=True)
    section("10. 配当予想の修正: タイトルに「減配」「無配」(超過リターンそのまま)", dv[dv["div_dir"] == "down"], by_year=False)

    A("## 試した切り口の一覧\n")
    A("「調整後」= 同じ年・同じ売買代金区分の無作為日(0b)の平均を引いた値。t値は調整後の値について(日付クラスタ)。コスト控除前。\n")
    A("| 切り口 | 件数 | 5日 平均超過 | 5日 調整後 | t | 20日 平均超過 | 20日 調整後 | t | 60日 平均超過 | 60日 調整後 | t |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in hyp:
        cells = "".join(f" {fmt_pct(r[h][0])} | {fmt_pct(r[h][1])} | {'' if np.isnan(r[h][2]) else f'{r[h][2]:.2f}'} |" for h in (5, 20, 60))
        A(f"| {r['name']} | {r['n']:,} |{cells}")
    A(f"\n切り口の数: {len(hyp)}(保有期間5種 × 規模4区分 × 年別も見ているので、実質の比較回数はこれよりずっと多い。"
      "t値2前後のものは偶然でも出る水準)。\n")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"書き出し: {REPORT} / イベント {len(base):,} 件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
