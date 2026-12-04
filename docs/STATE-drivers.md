# STATE: 実体経済データ(ドライバー)

最終更新: 2026-12-04。全体の状態は `docs/STATE.md`(別担当)。ここは `src/collect/drivers/` の分だけ。
データ源の一覧と候補は `docs/data-catalog.md`、取得済み系列の実測は `reports/drivers-summary.md`。

## 再開コマンド(コンテナを作り直したとき)

```bash
pip install pyarrow xlrd openpyxl beautifulsoup4 lxml     # pandas/numpy/requests は前提
python -m src.collect.drivers.update_all                   # 日次運用。全部の差分更新+summary 再生成(数分〜十数分)
python -m src.collect.drivers.trade_estat --from-year 1988 # 貿易統計の過去分の埋め戻し(済みは飛ばす。2〜3本並行で約75分かかった。ディスク約1.1GB)
python -m src.collect.drivers.trade_codes                  # 国名符号・概況品・HS9品名(年1回でよい)
```

- 貿易統計の埋め戻しは `--tables hs9_country --flows exp` と `--flows imp` に分けて2本並行にしてよい(それ以上は並行にしない)。
- App Store の順位は履歴が取れない。**毎日 `update_all`(少なくとも `--only appstore`)を回すこと**。圧縮コピーが `snapshots/appstore/` に出るので commit する。

## できたこと

| 収集 | スクリプト | 出力 | 状態 |
|---|---|---|---|
| 市況(為替・商品先物・代理指標 88銘柄) | `market_yahoo.py` | `data/drivers/market/daily/<SYM>.csv` | 87銘柄取得。LBS=F は廃止(404) |
| 電力(JEPX スポット) | `jepx.py` | `data/drivers/jepx/spot_daily.csv`、raw 年度別 | 2005年度〜当年度、暦日の欠落なし |
| 貿易統計(HS9桁×国、概況品×国、月次) | `trade_estat.py` | `data/drivers/trade/long/<表>/<exp|imp>_<年>.parquet`、`hs9_world_monthly_<flow>.parquet`、`manifest.csv`、`release_calendar.csv` | e-Stat から鍵なしで取得。**1988年1月〜2026年10月、輸出入とも欠けなし**(raw 3,201ファイル、解凍時 1.62GB、data/drivers/trade は 1.1GB) |
| 貿易統計のコード表 | `trade_codes.py` | `data/drivers/trade/codes/` | 国名符号、概況品(HS対応つき)、HS9品名(2026年1月版の輸出・輸入) |
| App Store ランキング | `appstore.py` | `data/drivers/appstore/rank_snapshots.csv`、`snapshots/appstore/*.csv.gz` | 29フィード×上位100件。2026-12-04 から蓄積 |
| 日銀 企業物価・企業向けサービス価格 | `boj.py` | `data/drivers/boj/PR0x_values.parquet`、`vintages/` | 2020年基準の月次系列すべて |
| 気象庁 月別値(12都市×6要素) | `jma.py` | `data/drivers/jma/monthly.csv` | 取得済み |
| 経産省 IIP・第3次産業活動指数・商業動態 | `estat_files.py`、`estat_tidy.py` | `data/drivers/estat_files/` | IIP と3次産業は縦持ちまで。商業動態は Excel 原本のみ |
| 全部更新・実測レポート | `update_all.py`、`summary.py` | `reports/drivers-summary.md` | — |

確認したこと
- 貿易統計の内部整合: 輸出・輸入×1988〜2026年の全月で、HS9桁の合計と概況品1桁の合計が千円単位まで一致(例: 輸出 2026年10月 11.7655兆円、2020年計 68.399兆円)。
- HS9品名(2026年版)と 2026年データのコードの一致率: 輸出 99.6%、輸入 99.2%。
- 貿易統計の公表: 月分の9桁データは翌月末ごろ 9:30(2026年10月分は 11月27日)。e-Stat のファイル更新日も 2026-11-27 で一致。

## 未解決・注意

1. **www.meti.go.jp が 403**(トップを含む全ページ)。再試行していない。IIP 等は e-Stat で代替できたが、METI にしかない資料(生産動態の速報PDF、特定サービス産業動態の後継など)は取れない。
2. **fred.stlouisfed.org は不通**(応答が返らない)。**api.eia.gov は無料APIキーが必要**。
3. **過去の「当時の版」が無い**。貿易統計・IIP・物価指数は改訂後の値。今後の分は版を残す仕組みにしたが、過去検証には改訂由来の先読みが混ざり得る。貿易統計の過去の公表実績日も未入手(当年度の予定表しか無い)。
4. **App Store は各フィード100件まで**。`limit=200` は効かず、旧 charts エンドポイントは 404。ゲームは下位ジャンル16種の和集合で 1,200 タイトル前後を拾えているが、ゲーム総合の 101〜200位そのものは取れていない。過去履歴は公開元が無く、`web.archive.org` 等の接続許可が要る(catalog 5章)。
5. **HS9桁コードの年次変更**への対応表が無い。長期系列は当面 HS6桁か概況品で束ねる。HS9品名は 2026年版だけ。
6. 商業動態統計の Excel は未変換。経産省生産動態統計(品目別の数量・金額、月次)は未着手。
7. Yahoo: `GOGL` は 2026-06-26 からしか返らない(銘柄の付け替えと思われる。未確認)。`MTF=F` は 2025-12-26 で止まっている。`PL=F`/`PA=F` は歯抜けが多い。
8. JEPX: 東京エリア 78日・北海道 20日は値が無い(原データが空欄。理由は未確認)。
9. 気象は月別のみ。猛暑日・真冬日の日数など日別由来の指標は未取得。

## 次の作業(優先順)

1. **HS→上場会社の対応表の試作**: まず半導体製造装置(HS8486)、工作機械、建機、二輪、化粧品、酒類など「輸出比率が高く品目が絞れる」ものから。会社の四半期売上と輸出額の相関を、公表日を守って検証(検証は `src/research/` 側、仮説数は `docs/experiments.md` に記録)。
2. 輸入通関単価(原油・LNG・石炭・ナフサ・鉄鉱石・小麦・木材)の月次系列を `hs9_world_monthly_imp` から作り、国産ナフサ価格など既知の指標と突き合わせて算式を検証。
3. e-Stat の追加セット(宿泊旅行統計、出入国管理統計、住宅着工、畜産物流通、生産動態)を `estat_files.py` の `SETS` に足し、縦持ち変換を書く。
4. IIP の 2010/2015/2020 年基準の接続(品目コードの対応)と、商業動態の縦持ち変換。
5. 接続許可が出たら: web.archive.org で App Store 順位の過去履歴の有無を調査、SEAJ・工作機械受注・台湾月次売上・JNTO・USS の収集を追加。
6. 気象の日別値(主要6都市、2010年〜)の取得。
