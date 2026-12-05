# STATE: 現在の状態と次の作業

最終更新: 2026-12-05(short-v2・short-v3・short-v4 と台帳の節を追加。それ以外は 2026-12-04 JST 18時ごろ)。実体経済データ(ドライバー)側は `docs/STATE-drivers.md`。ここは開示イベント・株価・検証の分。

## できたこと

| 項目 | スクリプト | 出力 | 実測 |
|---|---|---|---|
| TDnet 開示一覧 | `src/collect/tdnet.py` | `data/tdnet/daily/YYYY/YYYYMMDD.jsonl.gz` | 2012-01-04〜2026-12-04、5,452日分、1,081,917件。完了 |
| タイトルによる分類 | `src/research/classify_events.py` | `data/events.parquet` | 修正 60,632 / 決算短信(通期)60,668 /(四半期)170,379 / 配当予想修正 12,539 / 月次 23,228 / 自己株取得の決定 16,893 ほか(event_type の件数。ETF・REIT等は fund として別) |
| 上場銘柄一覧 | `src/collect/universe.py` | `data/universe/listed.parquet` | 2026-11-30 現在 4,450銘柄(現時点の区分のみ) |
| 日足株価 | `src/collect/prices.py` | `data/prices/daily/<code>.parquet`、`corp_actions/`、`status.csv` | プライム・スタンダード・グロース 3,701銘柄 + TOPIX連動ETF 5本、2012-01-04〜2026-12-03。全銘柄 ok。上場廃止銘柄は取れない |
| 修正開示の PDF / XBRL 本体 | `src/collect/tdnet_docs.py --kind revision` | `data/tdnet/docs/YYYYMMDD/`、`status.csv` | 2026-10-26〜12-04 公表分の 1,525 ファイル(それより前は 404=保存期限切れ) |
| 修正の方向・大きさの抽出 | `src/research/parse_revisions.py` | `data/revisions.parquet`(1開示1行)、`revisions_raw.parquet` | 対象期間の修正 975件中 856件(88%)で前回→今回を抽出(XBRL 325、PDF 531)。XBRLとPDFの両方がある 264件で方向一致 254件(96.2%)、数値まで一致 83% |
| 基準検証 | `src/research/baseline_revision_drift.py` | `reports/baseline-revision-drift.md`、`data/research/baseline_events.parquet` | イベント 240,278件。要約はレポート冒頭(`reports/baseline-revision-drift.findings.md` が手書き部分) |

### 修正方向データがどこまで取れたか
- **数値(前回予想→今回予想)**: 2026-10-26 以降の約40日分だけ。release.tdnet.info が古いファイルを消すため、過去には遡れない。今後は定期取得で貯まる。
- **2012年〜の長期**: タイトルに「上方」「下方」等と書かれた修正だけ(上方 1,014件、下方 384件 = 修正開示 60,632件の 2.3%)。大きさは分からない。上方に偏っており修正全体の代表ではない。
- 代わりの符号として「開示への初日の株価反応」を使った検証は全期間でできている(レポート7・8節)。
- PDF 抽出が失敗する主な型: 画像だけのPDF、レンジ予想(XBRLなら中点で取れる)、列構成が標準(売上・営業・経常・純利益・EPS)と違う表。PDFのマイナス記号の取りこぼしで符号を誤った例が1件ある(XBRLと照合して判明)。

## J-Quants(V2、Standard プラン)のデータ: `data/jquants/`(2026-12-04 取得完了。`src/ml/` など他の担当も読んでよい。書き込みは `src/collect/jquants.py` だけ)

- 認証はこの環境のプロキシが付ける。コードは鍵を送らない・読まない。
- 取得可能期間: **2016-12-04〜当日**(それより前は 400 `Your subscription covers the following dates: 2016-12-04 ~ `)。当日分は未確定なので取らない。
- 流量(実測): 1分間に約70回を超えたところで 429 が出た(70秒待って再試行で復帰)。全プロセス合計で毎分60回未満に抑えている。ページング(pagination_key)は日付指定の1日分では一度も出ていない(日足 約4,400行、決算 最大 約1,000行でも1ページ)。

| ファイル | 中身 | 状態 |
|---|---|---|
| `fins_summary/YYYYMMDD.json.gz` → `fins_summary.parquet` | `/fins/summary?date=`。その日に開示された決算短信・業績予想修正・配当予想修正のサマリー(1開示1行、全銘柄) | **完了** 2016-12-05〜2026-12-03 |
| `bars_daily/YYYYMMDD.json.gz` → `bars_daily_YYYY.parquet`(年ごと) | `/equities/bars/daily?date=`。全銘柄の日足(1日 約3,800〜4,450行)。**その日に上場していた銘柄が入る=後に上場廃止になった銘柄も含む** | **完了** 2016-12-05〜2026-12-03 |
| `master/YYYYMMDD.json.gz` → `master.parquet` | `/equities/master?date=`。各月の最初の営業日と期間の両端の銘柄一覧(その時点の市場区分・業種) | **完了** 121時点 |
| `topix.json` → `topix.parquet` | `/indices/bars/daily/topix`。TOPIX 四本値(配当なし)、2016-12-05〜 | 取得済み |
| `calendar.json` | `/markets/calendar`。HolDiv 0=休日、1=営業日、2=半日立会、3=祝日取引のある休日 | 取得済み |
| `status.csv` | 取得ログ(時刻, 種類, 日付, HTTP, 件数, ページ数, 秒) | |
| `forecast_obs.parquet`、`forecast_revisions.parquet` | 通期会社予想の観測値の時系列と、その差分で作った修正イベント(`src/research/progress_build.py`) | 済(全期間) |

parquet は `python3 -m src.collect.jquants --build` で作り直す(json.gz から。取得の途中でも流せる)。

**列の意味(実物で確認したもの)**
- 共通: `Code` は5桁(普通株は4桁+`0`。例 7203 → `72030`)。
- `fins_summary`: `DiscDate`/`DiscTime`(開示日・時刻。古い年は `HH:MM`、新しい年は `HH:MM:SS`)、`DiscNo`、`DocType`(例 `2QFinancialStatements_Consolidated_JP`、`FYFinancialStatements_Consolidated_IFRS`、`EarnForecastRevision`、`DividendForecastRevision`、REIT は `..._REIT` / `REITEarnForecastRevision`)、`CurPerType`(1Q/2Q/3Q/FY。**累計**期間の種別)、`CurPerSt`/`CurPerEn`(累計期間)、`CurFYSt`/`CurFYEn`(当期)、`NxtFYSt`/`NxtFYEn`(来期。通期短信のみ)。
  - 実績(累計): `Sales` 売上、`OP` 営業利益、`OdP` 経常利益、`NP` 純利益、`EPS`、`DEPS`(希薄化後)、`TA` 総資産、`Eq` 純資産、`EqAR` 自己資本比率、`BPS`、`CFO`/`CFI`/`CFF`、`CashEq`、`ShOutFY` 期末発行済株式数(自己株含む)、`TrShFY` 期末自己株式数、`AvgSh` 期中平均株式数。
  - 会社予想: `FSales`/`FOP`/`FOdP`/`FNP`/`FEPS` = **当期の通期予想**、`FSales2Q` 等 = 当期の第2四半期累計予想、`NxFSales`/`NxFOP`/`NxFOdP`/`NxFNp`/`NxFEPS` = **来期の通期予想**(通期短信に載る期初予想。`NxFNp` だけ小文字の p)。
  - 配当: `Div1Q`〜`DivAnn` 実績、`FDiv*` 当期予想、`NxFDiv*` 来期予想。
  - `NC` が付く列(`NCSales`、`FNCOP`、`NxFNCOP` など)は非連結(単体)の値。連結の会社は連結側に、単体だけの会社は NC 側に入る。
  - **修正開示(`EarnForecastRevision`)には「今回の予想」だけが入り、「前回の予想」は無い。** 修正の方向・大きさは同じ決算期(`CurFYEn`)の予想値を時系列で並べて差分を取る必要がある(`forecast_revisions.parquet` がそれ)。
  - 値は円単位の数値(parquet では float)。空欄は欠損。前年同期の値は入っていない。
- `bars_daily`: `O`/`H`/`L`/`C` 調整前、`UL`/`LL` ストップ高・安フラグ("1"=その日ストップ高/安)、`Vo` 出来高(株)、`Va` 売買代金(円)、`AdjFactor`(分割等の調整係数。その日に権利落ちがあると 1 以外)、`AdjO`/`AdjH`/`AdjL`/`AdjC`/`AdjVo` 調整後(**分割調整のみ。配当は調整されない**)、`MktCap` 時価総額(**百万円**。極洋 2025-05-09 で 52,239)、`ExRT`(意味未確認。見た範囲では null)。値が付かなかった日は O〜C が null。
- `master`: `Date`、`CoName`、`S17`/`S33`(業種コードと `...Nm` 名称)、`ScaleCat`(TOPIX Core30 等)、`Mkt`/`MktNm`(0111 プライム、0112 スタンダード、0113 グロース。2022-04 より前は 0101 東証一部 など旧区分)、`Mrgn`(貸借区分)、`ProdCat`。

**J-Quants の取得: すべて完了(2026-12-04 17:52 JST)。動いているプロセスは無い。**
- 決算サマリー 2,609平日・190,257件、日足 2,494日分のファイル(うち値のある営業日 2,441、延べ約1,015万行、5,399銘柄コード。上場廃止 1,123銘柄を含む)、銘柄一覧 121時点、TOPIX 2,442日。
- 日次の差分取得(前日分まで。取得済みの日は飛ばす。1分以内)と parquet の作り直し(約3分):
  ```bash
  python3 -m src.collect.jquants --what topix,fins,master,bars --interval 1.6
  python3 -m src.collect.jquants --build
  python3 -m src.research.progress_build      # forecast_obs / forecast_revisions と TDnet 照合
  ```
- コンテナを作り直したときの全期間の取り直し(約1時間40分。合計で毎分60回未満に):
  ```bash
  nohup python3 -m src.collect.jquants --what topix,fins,master --interval 1.6 >> logs/jquants.log 2>&1 &
  nohup python3 -m src.collect.jquants --what bars >> logs/jquants_bars.log 2>&1 &
  # 上の1本目が終わってから(並行は合計毎分60回未満):
  nohup python3 -m src.collect.jquants --what bars --reverse --part 0/2 >> logs/jquants_bars2.log 2>&1 &
  nohup python3 -m src.collect.jquants --what bars --reverse --part 1/2 >> logs/jquants_bars3.log 2>&1 &
  ```
- 429 は70秒待って1回だけ再試行し、続けば止まる。403 等は再試行せず止まる。
- 注意: 調整後株価(Adj*)は取得時点の調整。後から分割があると過去の値が変わるので、分割をまたいで日次差分だけを足すと年ファイル間で不連続になる。検証の前に全期間を取り直すか、AdjFactor で直す(未対応)。
- 派生ファイル: `forecast_obs.parquet`(通期会社予想の観測値 162,052行: Code, fy_end, consolidated, ts, sales/op/odp/np)、`forecast_revisions.parquet`(修正 35,724件: 各項目の `_prev`・`_pct`、`direction`、`rev_pct`、`via`)、`progress_events.parquet`(四半期短信 89,514件: 進捗率 p、基準 b_*、超過分 x_*、UP/DOWN、rr、保有リターン、売買代金・時価総額区分)。

## 動いているバックグラウンド処理(2026-12-04 12:51 JST 時点)

| 処理 | PID | ログ | 状態 | 再開コマンド |
|---|---|---|---|---|
| 決算短信 XBRL の取得(保存期限内の約40日分、3,102ファイル) | 3193 | `logs/tdnet_docs_tanshin.log` | 1,000/3,102 まで進行。残り約50分の見込み | `nohup python3 -m src.collect.tdnet_docs --kind tanshin --days 45 >> logs/tdnet_docs_tanshin.log 2>&1 &` |
| J-Quants 取得(決算サマリー→銘柄一覧→日足、2024-09-11〜2026-09-11) | 975(再起動で変わる) | `logs/jquants.log` | 2026-12-04 15:58 JST 開始。約2.5秒/リクエスト、429 なし | `nohup python3 -m src.collect.jquants --what fins,master,bars >> logs/jquants.log 2>&1 &`(取得済みの日は飛ばす) |

- 完了済み(もう動いていない): `tdnet.py`(一覧の全期間)、`prices.py`(全銘柄)、`tdnet_docs.py --kind revision`。
- どの収集も取得済みを飛ばすので、同じコマンドをもう一度流せば続きから再開する。403/429 が出たら自分で止まる(再試行しない)。
- 決算短信XBRLはまだ何にも使っていない(将来、会社予想の時系列と発行済株式数を作るための蓄積)。

## 定期起動でやること(順番どおり)

```bash
pip install pyarrow openpyxl pdfplumber lxml             # コンテナを作り直したとき
python3 -m src.collect.tdnet                              # 開示一覧の差分(直近3日は毎回取り直す)。1分以内
python3 -m src.research.classify_events                   # data/events.parquet を作り直す。約1分
python3 -m src.collect.tdnet_docs --kind revision --days 45   # 修正・配当修正の PDF/XBRL。消える前に取る(最低でも週1回)
python3 -m src.collect.tdnet_docs --kind tanshin --days 45    # 決算短信 XBRL。同上
python3 -m src.research.parse_revisions                   # data/revisions.parquet。約1分
python3 -m src.collect.universe && python3 -m src.collect.prices --refresh   # 株価の全取り直し。約70分(週1回でよい)
python3 -m src.research.baseline_revision_drift           # レポート再生成。約1分
```

- `prices.py` は差分更新に対応していない(`--refresh` で全銘柄・全期間を取り直す。調整後株価は分割・配当のたびに過去が変わるので、全取り直しが安全)。
- `data/` は git 管理外。`data/tdnet/docs/` は**取り直せない**ので、別の保存先への退避を決める必要がある(未対応)。

## 未解決

1. **過去の修正の数値が無い**。本来の目的(ずれ→上方修正→株価)の検証には、過去の「修正の方向と大きさ」が要る。候補: J-Quants の鍵、または `www2.jpx.co.jp`(許可リスト外で 403、中身未確認)。
2. **生存バイアス**。上場廃止銘柄の株価が無い。2012年のイベントの 29.8%、2026年でも 8.9% が落ちている。
3. **時価総額別が出せていない**(発行済株式数の時系列が無い)。売買代金で代用中。
4. **Yahoo 株価の品質**。1306 で調整ミスを確認。個別株は前日比 +100%超/−50%未満の53日だけ除外しており、小さい調整ミスは未検査。TOPIX 指数そのものとの照合もしていない。
5. **開示翌日の寄り→引けが平均マイナス**(−0.2%前後、無作為日は −0.01%)の原因が未確認。寄りの板の偏りなのか、始値データの癖なのか。
6. コストは仮定値。ストップ高で買えないケースを区別していない。
7. タイトル分類の精度は目視の抜き取りだけで、数えていない。「子会社の業績予想修正」のような開示も修正に入っている。
8. `www.release.tdnet.info` の保存期間は「約40日」と実測しただけで、正式な仕様は未確認。

## 「発表の前に買う」検証 第1弾の結果(2026-12-04、`reports/pre-earnings-drivers-v1.md`)

- スクリプト: `python3 -m src.research.pre_earnings_drivers --holdout`(約3分。株価行列は `data/research/pre_cache.pkl` にキャッシュ、株価を取り直したら消す)、`python3 -m src.research.pre_earnings_preddate --holdout`。λ は `data/research/pre_lambda.json` に固定。
- 決算を持ち越すだけだと平均 −0.4〜−0.5%(TOPIX超過、t −6.5〜−8.9)。修正単独は +0.9〜+1.7% だが発表日が分からない。
- ドライバー16系列×(銘柄別/業種別)×(反応回帰/株価感応度)+貿易統計(業種レベル)+対照2本の計8本を事前仕様で検証。最終期間まで同じ向きだったのは S2a(業種別・反応回帰、Q5−Q1 検証 +0.41% t 2.98、最終 +0.48% t 3.06)と対照のモメンタム(最終 +0.51% t 3.28)。
- ただしどのスコアも上位2割の買いは平均マイナス、コスト控除後 −1%前後。**関門2で不通過。買いの戦略は残っていない。** 銘柄別の感応度と貿易統計(業種レベル)は効かなかった。
- 2024〜2026年は今回の最終ホールドアウトとして使用済み。今後の未使用期間は2027年以降の新しいデータ。

## 進捗率→上方修正の検証 第1弾の結果(2026-12-04、`reports/progress-revision-v1.md`)

- 実行: `python3 -m src.research.progress_build && python3 -m src.research.progress_events && python3 -m src.research.progress_report --upto final`(約5分)。仕様と結果は `docs/experiments.md` の最後の節。
- **H1 通過**: 進捗率の超過分(自社の過去同四半期比)の上位2割は、次の決算までの上方修正率が 31〜32%(全体16%)。Q5 − Q1〜Q4 は 学習 +18.6pt(t 30.4)/ 確認 +20.3pt(t 27.2)/ 最終 +19.0pt(t 18.7)。モメンタム・初日反応を入れても残る。
- **H2 不通過(関門2)**: その上位2割を決算翌営業日引けで買い、上方修正か次の決算まで持つと、TOPIX 超過はコスト控除後 −0.34% / −0.27% / −2.41%。Q5 − Q1 は +1.0% / +2.1% / +2.7% で順位づけの力はあるが、買いだけでは取れない。
- 過去の修正の数値(未解決1)、上場廃止銘柄の株価(未解決2)、時価総額(未解決3)は J-Quants Standard で 2016-12 以降について解決。2012〜2016-11 は従来どおり無い。
- 2025〜2026-08 の開示はこの仮説の最終期間として使用済み。
- 次の候補(どれも仕様を先に書く): (a) 規模を揃えた基準(同じ時価総額区分の平均)と配当込みでの測り直し、(b) 1Q・2Q だけ持ち 3Q の高進捗は通期決算の前に外す版(後付けで見えた差。未使用期間は 2026-08 以降だけ)、(c) 買いではなく「低進捗(Q1)を避ける/外す」規則としての利用、(d) 実体経済データのずれ → 進捗率 → 上方修正 の2段階(目的変数を株価でなく上方修正にできるようになった)、(e) 既存の基準検証・発表前検証を J-Quants の株価(廃止銘柄込み・TOPIX 指数)でやり直して生存バイアスの大きさを測る。

## 空売り側を含めた再検証 第1弾の結果(2026-12-04、`reports/short-v1.md`、表は `reports/short-v1.tables.md`)

- 実行(約45分。うち週次信用残の全期間取得が約25分): `python3 -m src.short.collect_margin && python3 -m src.short.panel && python3 -m src.short.s12 && python3 -m src.short.s45 && python3 -m src.short.s3 && python3 -m src.short.report`。仕様と結果は `docs/experiments.md` の short-v1 節。`src/ml/`・`data/ml/` は読むだけ。動いているバックグラウンド処理は無い。
- データ(`data/short/`、git 管理外・作り直せる): `margin/YYYYMMDD.json.gz` → `margin.parquet`(J-Quants `/markets/margin-interest?date=`、週次信用残 508週・2,077,388行。列 ShrtVol/LongVol と一般(Neg)・制度(Std)の内訳、IssType 1=信用 2=貸借)、`px/`(J-Quants 日足の行列 2,440日×5,399銘柄、貸借区分 MR、逆日歩フラグ GY、権利落ち日の配当利回り DY)、`div_events.parquet`(予想配当から作った権利落ち 48,748件)、`runs/`(各戦略の日次損益と建玉)、`daily/`(候補一覧の CSV)。
- 制約: 貸借銘柄(月初一覧の Mrgn=2)だけ空売り可、翌営業日引け約定、ストップ安・前日比−10%以下の日と翌日は新規売り不可、ストップ高の日は買い戻せず持ち越し、スプレッド片道 0.5/0.3/0.1%、貸株料 年1.15%、配当相当額は全額支払い、レバレッジ1倍。逆日歩の金額は見積もっていない(信用倍率1.5未満を外す版を併記)。
- 結果(コスト控除後年率、調整 2017〜2021 / 確認 2022〜2024 / 最終 2025〜2026):
  - S1 モデル下位10%売り+TOPIX買い: −1.1% / +10.2% / +13.1%(t −0.2 / 1.7 / 1.8)。不通過。
  - **S2 ロング・ショート: (i) 貸借内 +8.8% / +11.4% / +22.2%(t 2.0 / 2.2 / 2.5)、(ii) 買いは全銘柄 +17.3% / +16.3% / +23.2%(t 3.5 / 3.0 / 2.8)。** 仮定どおりのコストでは関門1・2を通過((ii) は関門3も)。ただしスプレッド2倍で (i) −6.2% / −2.8% / +7.8%、10億円以上のみは t 1.1〜1.4、約300銘柄ずつの分散が前提、3期間とも未使用期間ではない。
  - S3 決算またぎ(予測日): 1件 +0.16% / +0.07% / +0.10%(t 1.0 以下)。S4 低進捗: 1件 −1.32% / −1.03% / +1.41%。S5 下方修正20日: 1件 −0.70% / −0.69% / −0.75%(控除前でもほぼゼロ)。どれも不通過。
- 分かったこと: モデル最下位10%のうち貸借は 36〜37% だけ。モデルは権利落ち直前の高配当銘柄を下位に置きやすく(配当負担 年2.9〜3.8%)、ml-v2 の「最下位十分位の悪さ」の一部は権利落ち。損切り(+20%)は連続ストップ高で効かず成績も下げる。少数銘柄(10〜20銘柄)では1銘柄で資金の1〜3割を失う。
- **実弾に進める戦略は無い。S2 を関門4(発注なしの模擬取引)の候補とする。** `python3 -m src.short.daily_candidates`(前提: `src.ml.daily_scores` と `src.short.panel` を流してあること)が `reports/short-daily.md` に売り候補・買い候補を出す(参考値)。週1回(週の最終営業日のスコア)でよい。
- 次の候補: (a) S2 の模擬取引の記録(引けの約定コスト、逆日歩の実績、売り禁)、(b) 日証金の品貸料(逆日歩)の実績データの入手先を調べて data-catalog に追記、(c) 学習ラベルを J-Quants 株価+配当込みに作り直して権利落ちの影響を除く(廃止銘柄込みにもなる)、(d) 回転を落とした S2(新しい試行。未使用期間は今日以降)。
- 試行の累計は 187(今回 28)。2022〜2026 は ml-v2・進捗率・今回で使用済み。

## S2 第4弾(short-v4: 権利付最終日の前に買い戻す)と台帳の作り直し(2026-12-05、`reports/short-v4.md`、表は `reports/short-v4.tables.md`)

- **台帳を「約定予定日の時点で新規売り停止中の銘柄は建てない」版に作り直した**(初回 12-04 判断・12-07 引け約定の前。損益ゼロの時点なので過去の書き換えではない。仕様と記録は docs/experiments.md の short-v4 節 (1))。停止の判定は約定日の前日までの情報だけ: (a) 判断日(=約定日の前営業日)の申込分の表、(b) 取得日が判断日以上・約定日未満の制限措置等一覧(当初実施日 ≤ 約定日)。約定日当日の表は使わない。売れない分は short-v3 の fb と同じ(売り側は残りに等配分・上限2%、買いは減らさない。1,000万円版は次点を繰り上げ)。
- 既存の12本の名前が停止を入れた版。停止を無視した版は `_ns`(12本)で、損益は `snapshots/paper/pnl.csv` に並ぶが、銘柄別の台帳は `data/short/jsf/paper/ledger_ns.csv`・`positions_ns.csv`(git 管理外。停止中の銘柄が分かってしまうため)。停止リスト本体は `data/short/jsf/paper/stops/<判断日>.csv`、公開側は件数とハッシュ(`stop_freeze.csv`)と台帳別の件数(`stop_orders.csv`)。
- 初回(12-04 判断): 新規売り v1 (i)/(ii) 221 → **180**(41 除外)、v2 221 → 177(44 除外)、1,000万円版 v1 売り **20**(9 除外・繰り上げ)/ v2 19(8 除外)。買い (i) 225、(ii) 361、1,000万円版 20。主に見るのは v1・x10(config.json)。
- **実行順が変わった**: 停止の表が要るので `python3 -m src.short.jsf` → `python3 -m src.short.paper` → `python3 -m src.short.paper_jsf`。CLAUDE.md の手順 7→8 のままでも、paper.py は判断日の表が無ければ台帳を更新せずに止まり、`paper_jsf` が最初に paper を流し直すので結果は同じになる(CLAUDE.md の記述は未修正。7 の commit 対象に `snapshots/paper/stop_*.csv` が増えた)。コンテナを作り直したら、paper の前に `python3 -m src.short.jsf --backfill`(停止リストが固定時のハッシュと違うと paper-daily.md の 1b に注意が出る)。
- **short-v4(不採用)**: 権利付最終日(日証金の基準日。予想配当の有無によらず全部)の1営業日前の引けで売り建玉を買い戻す規則。逆日歩は年 1.65% → 0.66%、配当相当額 3.3% → 0 だが、コスト控除後年率は B2 (i) +17.21% → +12.93%、(ii) +19.55% → +15.18%、T (i) +16.27% → +11.57%、(ii) +20.12% → +15.27%(A+B。A −2.1、B −6.3〜−7.3 ポイント)。内訳(B2): 逆日歩 +0.99、追加のスプレッド −2.56、配当込みの値動きの取り逃し −2.08。買い戻した建玉はその後10営業日で貸借平均より −1.5% 下がっている(short-v2 の権利落ち前後の下落を売り側が取っていた)。2022〜2026 通しの t は B2 (ii) 3.66 → 2.95、T (ii) 3.43 → 2.63。試行の累計 **219**。再計算: `python3 -m src.short.v4_s2 && python3 -m src.short.v4_s2 --report`(約3分)。
- 点検: short-v3 の fb は約定日当日の申込分の表で停止を判定していたが、前営業日の表に替えても通し +0.13〜+0.17 ポイントで結論は変わらない。
- 次: (a) 12-07 引けの初回約定を確認(13時台の実行では 12-08 に反映)、(b) 逆日歩対策を続けるなら「注意喚起中・貸株超過は新規売りしない」を別仕様で(優先度低)、(c) 本筋は未使用期間の模擬取引の蓄積。

## S2 の再検証 第3弾(short-v3: 逆日歩・売り禁)(2026-12-05、`reports/short-v3.md`、表は `reports/short-v3.tables.md`)

- データ: 日本証券金融 www.taisyaku.jp の申込日別・全銘柄 CSV(`src/short/jsf.py`)。**2023-04-03〜**(それより前はサイトに無い)。`data/short/jsf/daily/YYYYMMDD.csv.gz` → `jsf_daily.parquet`。**規約で第三者への複製が禁じられ、リポジトリは公開なので git に入れない**(docs/data-catalog.md 8節)。コンテナを作り直したら `nohup python3 -m src.short.jsf --backfill > logs/jsf_backfill.log 2>&1 &`(約70分・約1,800リクエスト)。
- 再計算: `python3 -m src.short.v3_s2 && python3 -m src.short.v3_s2 --report`(約3分。前提: data/short/v2/runs と data/ml の予測値、panel、exdiv)。
- 結果: S2 の売り建玉の逆日歩は年 1.2%(2023-04〜2024)/ 2.0〜2.1%(2025〜2026)。逆日歩+新規売り停止でコスト控除後年率は T −1.3 / −3.7、B2 −2.0 / −4.4 ポイント。T (i) +14.55% / +17.87%、T (ii) +19.61% / +20.59%、B2 (i) +17.39% / +17.04%、B2 (ii) +21.14% / +18.10%。2022〜2026 通しの t は T (ii) 3.78 → 3.43、B2 (ii) 4.13 → 3.66 で関門3 の水準(3.7)を割る。逆日歩の 57% は権利付最終日。x10(権利落ち10営業日以内は新規売りしない)では逆日歩は減らない(払うのは持ち越した建玉)。最下位10%の 16.5% は約定日に新規売り停止中。**実弾に進める戦略は無い。** 試行の累計 215。
- 台帳: `python3 -m src.short.paper_jsf` が `snapshots/paper/jsf_orders.csv`(判断ごとの新規売りのうち停止中の件数)、`jsf_cost.csv`(台帳別・日次の逆日歩合計)、`reports/short-v3-paper.md` を作る(毎日の実行 8)。銘柄別の明細は `data/short/jsf/paper/`(git 管理外)。初回判断(12-04)の新規売り 221銘柄のうち 40〜42銘柄、資金1,000万円版は 19銘柄中 7〜8銘柄が停止中。
- (済: (a) config.json は main_excl=true、(b) 台帳は停止中を建てない版に作り直し、(c) 買い戻し規則は short-v4 で不採用。上の節)当時の未了・次: (a) 事前の条件を満たしたので台帳の主は「v1・除外あり」(`snapshots/paper/config.json` の `main_excl` を true に。未変更)、(b) paper.py に新規売り停止を入力として渡す(停止中は建てない)、(c)「権利付最終日の前に買い戻す/注意喚起中・逆日歩つきは売らない」規則を別仕様で試す、(d) 2023-03 以前の逆日歩は公開サイトに無い。

## S2 の再検証 第2弾(short-v2)と模擬取引の台帳(2026-12-05、`reports/short-v2.md`、`reports/paper-daily.md`)

- **(A) 権利落ちの疑いは外れた。** Yahoo の調整後終値は配当込みで(権利落ちの 98.5% で調整済み)、J-Quants+配当で作り直したラベルとの相関は 0.9994。ラベルを差し替えて学習し直しても S2 は変わらない(T − Y17 = (i) +0.2 / −1.4 / −0.8、(ii) +0.8 / −1.2 / −0.8 ポイント。学習し直しのぶれの範囲)。権利落ち前の高配当銘柄は配当込みでも実際に下がっている(その後20日、貸借で −1.4% / −0.5% / −0.6%)。
- 主版 T(2017年〜学習・配当込みラベル)の S2、コスト控除後年率(調整 2018〜2021 / 確認 / 最終): (i) −4.55%(t −0.8)/ +7.97%(1.6)/ +21.53%(2.5)、(ii) −0.80% / +12.91%(2.5)/ +24.36%(2.9)。**関門2 不通過**(調整期間マイナス。原因は学習データの短さで、同じ窓の B2 は +7.90% / +15.90%)。スプレッド1.5倍で確認 +0.3% / +4.3%、2倍で −6.9% / −3.7%。
- 参考: short-v1 の B2 に今回の基準(1.5倍でも3期間プラス)を当てると、(ii) だけが関門1〜3 を満たす(1.5倍 +6.6 / +8.2 / +14.6%、2倍 −2.0 / +0.6 / +7.2%)。(i) は1.5倍で調整 −0.3%。
- 月次判断(回転を落とした版): T (i) −4.19% / +3.18% / +15.59%、(ii) −1.10% / +6.55% / +15.27%。スプレッドは半分になるが取り分がそれ以上に減る。不採用。権利落ち10営業日以内の新規売り除外は ±0.5 ポイントで差なし。
- 試行の累計 **203**。実弾に進める戦略は無い。
- **(B) 台帳は 2026-12-04 の判断から開始**(想定約定 12-07 引け。まだ約定前で損益ゼロ)。`python3 -m src.short.paper` が `snapshots/paper/`(decisions/ 判断時点の入力、ledger.csv、pnl.csv、positions.csv、exec_quality.csv、unit_excluded.csv、backtest_ref.json、config.json)と `reports/paper-daily.md` を更新する。台帳12本 = モデル(v1: ml-v2 base / v2: T)× 権利落ち除外(なし / x10)× 組み方(i / ii / 資金1,000万円)。主に見るのは v1・除外なし(理由は config.json と experiments.md)。
- 毎日の手順は CLAUDE.md「毎日の実行」7。判断日(週の最終営業日)の分は Yahoo 株価の取り直し(約75分)と特徴量の作り直しが要る。**火曜以降に遅れるとその週の判断は欠測**。v2 の日次モデルは `python3 -m src.ml.tr_daily --retrain`(月1回程度)。
- 未取得: 逆日歩・売り禁・増担保(日本証券金融の貸借取引情報など。接続許可が要る)、引けの板。台帳の損益は J-Quants の終値と仮定のコストで計算した値で、約定コストの検証にはならない。
- 何週間で何が言えるか: 損益が偶然でないと言うには、バックテストどおりでも (ii) で約60週、(i) で約95週、1,000万円版で約120週かかる(週次の平均 0.28〜0.34%、標準偏差 1.3〜1.4%)。1決算期(13週)では期待 +4% に対して ±8%(90%の範囲)で、符号すら確定しない。4〜8週で分かるのは、約定できない注文の頻度、回転とスプレッド支払いがバックテストの水準(週 0.25〜0.3%)と合うか、単元株の制約、信用倍率の分布だけ。
- 作業ツリーに残したもの: `reports/ml-daily.md`(12-04 のスコアで上書きされた。台帳の入力を作る過程で `daily_scores` を流したため。コミットしていない)。

## 次にやるべきこと(優先度順)

1. 修正・決算短信の PDF/XBRL を毎週取り続ける(消えるので最優先。上の定期起動コマンド)。
2. 過去の修正数値の入手先を決める(J-Quants の鍵、または www2.jpx.co.jp の接続許可)。利用者の判断が要る。第1弾の結果から、これが無いと「業績の上振れそのもの」を目的変数にできず、株価反応を当てる形では買いの利益が出ないことが分かった。
3. 決算短信 XBRL から会社予想・実績・進捗率・発行済株式数を抜くパーサを書く(貯めた分から)。目的変数を「株価反応」から「会社予想比の上振れ」に替えるための前提。
4. 対応が明確な少数の組に絞った検証(半導体製造装置×HS8486輸出、海運×運賃、電力×JEPX・LNG、ゲーム×売上ランキング)。16系列を全銘柄に当てる方式は標本不足で効かなかった。仕様は先に `docs/experiments.md` に書く。
5. 修正単独の「いつ出るか」の予測(進捗率、過去の修正月、決算の何日前に出す会社か)。修正は持ち越せば +0.9〜+1.7%、モメンタム・前回決算反応の上位はさらに高い(最終期間 Q5−Q1 +1.40% t 3.76 / +1.03% t 2.65。ただし発表日を知っている前提の数字)。
6. S2a と60日モメンタムを「決算前に外す銘柄」の規則として別仕様で検証(未使用期間は2027年以降)。S2a が何を拾っているかの分解も。
7. 増配(基準検証9節)と初日反応(7・8節)を、条件を事前に固定して再検証する。引け後開示の決算持ち越しが −0.5〜−0.6%・場中はほぼゼロという内訳(後付け)も同様に確かめる。
8. 株価の調整ミスの検査(分割イベントと価格の段差の突き合わせ)。
