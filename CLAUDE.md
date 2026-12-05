# kabu-altdata: 公開データで業績を先読みする日本株システム

## 目的
公開されている実体経済データ(市況・電力・貿易統計・ランキング等)と、会社予想・四季報的なコンセンサスとの「ずれ」を見つけ、
業績修正や決算の前に買う。まず過去データで「ずれ→上方修正→株価」が成り立つかを検証する。実弾は検証を通ってから。

## 運営ルール(利用者の指定)
- 利用者の返事待ちで止めない。判断が要る点は推奨案で進め、報告に書く。
- 実際のお金を動かす操作、取り消せない削除、外部への公開だけは利用者の明示の指示が要る。
- 使えそうな公開データは常に探し、`docs/data-catalog.md` に候補・検証状況を追記する。
- サイトに403等で拒否されたら再試行を重ねず止めて報告。取得は低頻度・一般的なUser-Agent・個人情報を送らない。
- 検証は時系列を守る(発表時刻より後の情報を使わない)。試した仮説の数を `docs/experiments.md` に全部記録する。
- エントリーは「開示の翌営業日寄り」を基準にし、コスト(スプレッド)を保守的に引く。
- 報告は日本語で、数字と根拠つき。良くない結果もそのまま書く。

## 構成
- `src/collect/` データ取得、`src/research/` 検証、`data/` (git管理外)、`reports/` 結果、`docs/STATE.md` 現在の状態と次の作業
- 定期起動のたびに `docs/STATE.md` を読み、止まっているものを直し、次の作業を進め、STATE.md を更新する。

## 保存(GitHub: junominami-oss/kabu-altdata、main に直接 push)
- コード・docs・reports は作業の区切りごとに commit して `git push origin main`。
- `data/` は git 管理外(大きく、取り直せる)。取り直せないデータ(アプリ売上ランキングの日次スナップショット等)は
  `snapshots/` に小さな圧縮ファイルで置き、git に入れて push する。
- コンテナが作り直されたら、リポジトリを clone し直し、STATE.md の再開コマンドで data/ を取り直す。

## 使えるデータ元(接続確認済み 2026-12-04)
- TDnet適時開示一覧: webapi.yanoshin.jp (2012年〜、タイトル・時刻・PDF/XBRLのURL)、www.release.tdnet.info
- 株価・為替・商品先物: query1.finance.yahoo.com の chart API(非公式)
- 電力: www.jepx.jp の `_download.php` (POST dir=spot_summary&file=spot_summary_YYYY.csv, Referer必須, Shift_JIS)
- 貿易統計: www.customs.go.jp / e-stat、アプリ売上ランキング: itunes.apple.com のRSS(履歴なし、毎日保存が必要)
- 逆日歩・貸株の申込停止・貸借残高: www.taisyaku.jp(日本証券金融。2023-04-03〜、申込日ごとの全銘柄 CSV。公開リポジトリに表を入れない。docs/data-catalog.md 8節)
- 鍵が必要で未設定: api.jquants.com、api.edinet-fsa.go.jp。未接続: stooq.com、fred.stlouisfed.org

## 利用者からの重点指定(2026-12-04)
- ゲームの売上ランキングを重点テーマにする。「発売日の順位を見る」のではなく「1タイトルの順位を毎日積み上げて四半期売上を推計し、会社予想・四季報とのずれを見る」やり方(テスタ氏が語っていた方法)。
- やること: 上位200位を毎日保存(snapshots/ に入れて push)、タイトル→上場会社の対応表、順位→売上の換算(各社の開示売上で較正)、過去の順位履歴を取れる公開ソースの調査(Web Archive 等。接続許可が要るホストはまとめて提案)。

## 戦略を採用する前の4つの関門(すべて通らないものは実弾に進めない)
1. 未使用期間での再現: 仮説と条件を先に固定し、触っていない期間で同じ向きの結果が出る。
2. コスト控除後もプラス: スプレッド・金利を保守的に引き、翌営業日寄りの約定を前提にしても残る。
3. 試行回数で割り引いても有意: docs/experiments.md の試行数を数え、まぐれ当たりの確率を見積もる。
4. 模擬取引と一致: 少なくとも1決算期、実際の板での模擬取引がバックテストと整合する。

## 基本姿勢: フロンティアを先に見つける(利用者の指定 2026-12-04)
セイバーメトリクスで守備シフトやフレーミングの価値を先に見つけた球団が勝ったように、「まだ市場が値付けしていない価値」を先に見つける。既に広く使われている指標の精度を上げるだけでは市場に追いつかれる。
- 最優先は「データとして存在しなかったものを自分で測りにいく」こと(フレーミングは、既存の記録を整理したのではなく、誰も測っていなかったものを測って指標にした)。世の中を毎日観測して自前の時系列を作る: 例) アプリ売上順位の毎日の記録、企業サイトの価格・在庫切れ・納期表示・店舗数・求人数の変化、開示文書の本文を読んで作る独自の数値(語調、受注残、値上げ、前提の変化)。
  - 自分で測るデータは過去に遡れないので、候補が出たらすぐ収集を始める(早く始めた分だけ他人が後から再現できない資産になる)。snapshots/ に入れて push する。
  - 測定器を作るときは「何の業績を先読みする測定か」「どの会社に効くか」「毎日同じ条件で測れるか」を先に書く。
- 次点として、既にあるデータからも探す: (1) 公開されているが誰も整理していないデータ(手間が大きいもの)、(2) 文章を大量に読めるようになって初めて数値化できる情報(開示文書の本文など)、(3) アナリストがいない小型株。
- すべての検証で「年別の効き目の推移」を出し、近年に薄れているか(=追いつかれたか)を必ず見る。薄れたシグナルは主力から外す。
- 既に無料サイト等で広く配られている指標(例: Game-i のゲーム売上予測、単純なモメンタム)は「混雑」と扱い、それ単独を根拠にしない。その指標が構造的に外す部分に注目する。
- 候補と検証状況は docs/frontier.md に一覧で管理する(着想、データ源、混雑度の見立て、検証結果、年別の減衰)。

## 毎日の実行(定期起動で必ず行う。自前測定は欠測を後から埋められない)
日本時間13〜16時台に1日1回、この順で実行し、snapshots/ と reports/ を commit して push する。
1. `python -m src.games.update`(ゲーム売上順位 App Store / Google Play)
2. `python -m src.frontier.appmeter`(アプリ評価件数メーター)
   続けて `python -m src.frontier.inventory`(M5 在庫メーター: ネクステージ掲載台数・店舗数、トレファクの日次入荷・値下げ点数と在庫点数〔在庫あり・値下げ価格など。2026-12-05 追加〕)と `python -m src.frontier.listings`(M4 掲載件数: ココナラ)。計23リクエスト・約3分。**トレファクの在庫点数は前日差を使うので、毎日13時台に測る**(時刻がずれると「消えた点数」が狂う)。403等で止まったサイトは再実行しない。失敗の理由は各 `snapshots/frontier/<meter>/log.txt` と CSV の note 列に残る(可否と規約の原文は docs/frontier.md 1-4)。
   最後に `python -m src.frontier.daily_report`(reports/frontier-daily.md を作り直す。取得なし)。トレファクの月次が出たら `snapshots/frontier/inventory/trefac_monthly_disclosed.csv` に1行足して `python -m src.frontier.trefac_report`。
3. `python3 -m src.collect.tdnet && python3 -m src.research.classify_events`
4. `python3 -m src.collect.tdnet_docs --kind revision --days 45 && python3 -m src.collect.tdnet_docs --kind tanshin --days 45`(約40日で消える)
5. `python -m src.frontier.textmeter`(決算短信の本文メーター。4の後)
6. `python3 -m src.research.parse_revisions`、`python -m src.collect.drivers.update_all`、J-Quants の差分取得
7. 模擬取引の台帳(発注なし。関門4 の準備): 6 の J-Quants 差分取得と `python3 -m src.collect.jquants --build` の後、`python3 -m src.short.panel && python3 -m src.short.exdiv && python3 -m src.short.paper`。snapshots/paper/ と reports/paper-daily.md を commit。J-Quants の日足は当日夕方以降に出るので、13時台の実行では前営業日分までの更新になる。
   週の最終営業日の分(判断日)だけは、paper.py の前にスコアも更新する: `python3 -m src.collect.prices --refresh`(約75分)→ `python3 -m src.ml.common && python3 -m src.ml.features` → `python3 -m src.ml.daily_scores --set base && python3 -m src.ml.tr_daily`。土日か月曜13時台(J-Quants がまだ金曜分まで)に行う。火曜以降に遅れると、その週の判断は欠測になる(後から埋めない)。
8. 逆日歩・売り禁(日本証券金融 www.taisyaku.jp。7 の後): `python3 -m src.short.jsf && python3 -m src.short.paper_jsf`。約15リクエスト・約1分(直近5営業日の全銘柄 CSV を取り直し、当日の一覧4本を保存)。403/429 が出たら止まるので再実行しない。**取得した表は規約上公開できないので data/short/jsf/(git 管理外)に置く。commit するのは集計だけ**(snapshots/paper/jsf_cost.csv・jsf_orders.csv、reports/short-v3-paper.md)。履歴は 2023-04-03 以降ならサイトから取り直せる(`--backfill`、約70分)。
docs/frontier.md の測定器が増えたら、ここに追記する。

## 毎月の実行(貿易統計の公表直後。予定日は data/drivers/trade/release_calendar.csv)
- 公表日の当日か翌日に `python -m src.collect.drivers.update_all` と税関官署別の取得(src/frontier/trade_customs.py)を実行し、取得した最新月のファイルを改訂前の版として snapshots/trade_vintage/YYYYMM_取得日/ に圧縮保存して push する(過去検証は改訂後の値しか無いので、今後の分は公表直後の版を残す)。
- その後 `python -m src.frontier.customs_nowcast` で reports/frontier-customs-nowcast.md(確度 高・中 の13社の個別監視。参考値)を更新する。
