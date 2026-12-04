"""data/drivers/ の中身を実測して reports/drivers-summary.md を作り直す(数字はすべて実ファイルから計算)。

  python -m src.collect.drivers.summary
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .common import DATA, ROOT, now_iso


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(なし)\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines) + "\n"


def sec_market() -> str:
    p = DATA / "market" / "symbols_status.csv"
    if not p.exists():
        return "未取得\n"
    st = pd.read_csv(p, keep_default_na=False)
    rows = []
    for _, s in st.iterrows():
        f = DATA / "market" / "daily" / f"{s.symbol}.csv"
        if not f.exists():
            rows.append([s.symbol, s.kind, s.desc, s.status, "", "", 0, "", ""])
            continue
        d = pd.read_csv(f)
        bd = len(pd.bdate_range(d.date.iloc[0], d.date.iloc[-1]))
        dd = pd.to_datetime(d.date)
        gap = int(dd.diff().dt.days.max()) if len(d) > 1 else 0
        rows.append([s.symbol, s.kind, s.desc, s.status, d.date.iloc[0], d.date.iloc[-1], len(d),
                     f"{(1 - len(d) / bd) * 100:.1f}%" if bd else "", gap])
    df = pd.DataFrame(rows, columns=["記号", "区分", "内容", "状況", "開始", "最終", "行数", "平日に対する欠落率", "最長の空白(日)"])
    return (f"銘柄数 {len(df)}、取得済み {(df['状況'] == '済').sum()}。欠落率は「開始〜最終の平日数」に対する行のない割合で、"
            "現地の祝日も含む(祝日だけなら概ね3〜4%)。大きい銘柄は実際に歯抜けがある。\n\n" + md_table(df))


def sec_jepx() -> str:
    p = DATA / "jepx" / "spot_daily.csv"
    if not p.exists():
        return "未取得\n"
    d = pd.read_csv(p)
    alld = pd.date_range(d.date.min(), d.date.max()).strftime("%Y-%m-%d")
    miss = sorted(set(alld) - set(d.date))
    bad = d[d.n_slots != 48]
    areas = [c[:-4] for c in d.columns if c.endswith("_all")]
    rows = []
    for a in areas:
        v = d[f"{a}_all"]
        rows.append([a, d.date[v.notna()].min(), d.date[v.notna()].max(), int(v.notna().sum()), int(v.isna().sum())])
    out = (f"- 期間 {d.date.min()}〜{d.date.max()}、{len(d)} 日。暦日の欠落 {len(miss)} 日"
           f"{'(' + ', '.join(miss[:10]) + ')' if miss else ''}。48コマでない日 {len(bad)} 日"
           f"{'(' + ', '.join(bad.date.astype(str).tolist()[:10]) + ')' if len(bad) else ''}。\n"
           f"- 列: 各エリア × all/day/night/peak/max、volume_kwh。raw は年度別 {len(list((DATA / 'jepx' / 'raw').glob('*.csv')))} ファイル。\n\n")
    return out + md_table(pd.DataFrame(rows, columns=["エリア", "開始", "最終", "値のある日数", "値のない日数"]))


def sec_trade() -> str:
    base = DATA / "trade"
    if not (base / "manifest.csv").exists():
        return "未取得\n"
    man = pd.read_csv(base / "manifest.csv", dtype=str)
    rows = []
    for table in sorted(man.table.unique()):
        for flow in ("exp", "imp"):
            fs = sorted((base / "long" / table).glob(f"{flow}_*.parquet"))
            if not fs:
                rows.append([table, flow, "", "", 0, 0, 0, "", "", ""])
                continue
            years = [int(f.stem.split("_")[1]) for f in fs]
            n = 0
            yms = set()
            codes = 0
            for f in fs:
                d = pd.read_parquet(f, columns=["ym", "code"])
                n += len(d)
                yms |= set(d.ym.unique().tolist())
                codes = max(codes, d.code.nunique())
            miss_y = sorted(set(range(min(years), max(years) + 1)) - set(years))
            exp_yms = {y * 100 + m for y in years for m in range(1, 13) if y * 100 + m <= max(yms)}
            miss_m = sorted(exp_yms - yms)
            m = man[(man.table == table) & (man.flow == flow)]
            rows.append([table, flow, min(yms), max(yms), len(years), n, codes,
                         ",".join(map(str, miss_y)) or "なし", ",".join(map(str, miss_m[:12])) or "なし", m.estat_updated.max()])
    df = pd.DataFrame(rows, columns=["表", "輸出入", "開始月", "最終月", "年数", "行数(非ゼロの月×品目×国)", "年あたり最大コード数",
                                     "抜けている年", "抜けている月", "e-Stat最終更新日"])
    out = md_table(df)
    out += f"\n- raw ファイル {len(man)} 件(manifest.csv)、合計 {man.bytes.astype(int).sum() / 1e9:.2f} GB(解凍時)。\n"
    cal = base / "release_calendar.csv"
    if cal.exists():
        c = pd.read_csv(cal)
        out += f"- 公表予定 release_calendar.csv: 統計月 {c.stat_ym.min()}〜{c.stat_ym.max()} の {len(c)} か月分(速報日・9桁データ公表日)。\n"
    for flow in ("exp", "imp"):
        w = base / f"hs9_world_monthly_{flow}.parquet"
        if w.exists():
            d = pd.read_parquet(w, columns=["ym", "code"])
            out += f"- hs9_world_monthly_{flow}.parquet: {len(d)} 行, HS9 {d.code.nunique()} 種, {d.ym.min()}〜{d.ym.max()}。\n"
    return out


def sec_appstore() -> str:
    p = DATA / "appstore" / "rank_snapshots.csv"
    if not p.exists():
        return "未取得\n"
    d = pd.read_csv(p)
    g = d.groupby("feed").agg(スナップショット数=("snapshot_jst", "nunique"), 初回=("snapshot_jst", "min"), 最新=("snapshot_jst", "max"),
                              行数=("rank", "size"), 最大順位=("rank", "max")).reset_index()
    return f"スナップショット {d.snapshot_jst.nunique()} 回(履歴は遡れないので、今日から貯まる)。\n\n" + md_table(g)


def sec_boj() -> str:
    out = ""
    rows = []
    for db in ("PR01", "PR02"):
        vp, mp = DATA / "boj" / f"{db}_values.parquet", DATA / "boj" / f"{db}_meta.csv"
        if not vp.exists():
            rows.append([db, "未取得", "", "", "", "", ""])
            continue
        v, m = pd.read_parquet(vp), pd.read_csv(mp, dtype=str)
        rows.append([db, m.CATEGORY_J.str.split("/").str[0].iloc[0], len(m), v.series_code.nunique(), len(v), f"{v.ym.min()}〜{v.ym.max()}",
                     m.LAST_UPDATE.max()])
    out += md_table(pd.DataFrame(rows, columns=["DB", "内容", "系列数(メタ)", "値のある系列数", "データ点", "期間", "最終更新日"]))
    out += "\n値のない系列は API が空を返したもの(廃止・未収録の系列)。\n"
    return out


def sec_jma() -> str:
    p = DATA / "jma" / "monthly.csv"
    if not p.exists():
        return "未取得\n"
    d = pd.read_csv(p, keep_default_na=False)
    rows = []
    for (st, el), g in d.groupby(["station", "element"]):
        a, b = int(g.ym.min()), int(g.ym.max())
        exp = (b // 100 - a // 100) * 12 + (b % 100 - a % 100) + 1
        rows.append([st, el, a, b, len(g), exp - len(g), int((g.flag == "]").sum()), int((g.flag == ")").sum())])
    df = pd.DataFrame(rows, columns=["地点", "要素", "開始", "最終", "月数", "欠測月数", "資料不足](月)", "準正常)(月)"])
    return (f"{d.station.nunique()} 地点 × {d.element.nunique()} 要素 = {len(df)} 系列、{len(d)} 行。"
            "snow は雪の降らない月・地点で値がなく欠測月数が大きく出る。\n\n" + md_table(df))


def sec_estat() -> str:
    mp = DATA / "estat_files" / "manifest.csv"
    if not mp.exists():
        return "未取得\n"
    m = pd.read_csv(mp, dtype=str)
    g = m.groupby("set").agg(ファイル数=("stat_inf_id", "nunique"), 最終更新日=("estat_updated", "max")).reset_index()
    rows = []
    for f in sorted((DATA / "estat_files" / "tidy").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["code", "ym", "table", "measure"])
        rows.append([f.stem, len(d), d.code.nunique(), d.ym.min(), d.ym.max(), d.groupby(["table", "measure"]).ngroups])
    t = pd.DataFrame(rows, columns=["set", "行数", "品目/業種コード数", "開始", "最終", "表×指標の数"])
    return "取得した原ファイル:\n\n" + md_table(g) + "\n縦持ちに変換できたもの(月次):\n\n" + md_table(t)


def main(argv=None) -> None:
    secs = [("市況(Yahoo chart API)", sec_market), ("電力(JEPX スポット日次)", sec_jepx), ("貿易統計(e-Stat 経由)", sec_trade),
            ("アプリランキング(App Store 日本)", sec_appstore), ("日銀 物価指数", sec_boj), ("気象庁 月別値", sec_jma),
            ("経産省統計(e-Stat 掲載ファイル)", sec_estat)]
    out = [f"# ドライバー系データ 取得状況の実測\n\n作成: {now_iso()}(`python -m src.collect.drivers.summary` で再生成。数字はすべて data/drivers/ の実ファイルから計算)\n"]
    for title, fn in secs:
        try:
            body = fn()
        except Exception as e:  # noqa: BLE001
            body = f"集計失敗: {e}\n"
        out.append(f"\n## {title}\n\n{body}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "drivers-summary.md").write_text("".join(out), encoding="utf-8")
    print("reports/drivers-summary.md を更新")


if __name__ == "__main__":
    main()
