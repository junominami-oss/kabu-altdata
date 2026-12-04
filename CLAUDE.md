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
- 鍵が必要で未設定: api.jquants.com、api.edinet-fsa.go.jp。未接続: stooq.com、fred.stlouisfed.org

## 利用者からの重点指定(2026-12-04)
- ゲームの売上ランキングを重点テーマにする。「発売日の順位を見る」のではなく「1タイトルの順位を毎日積み上げて四半期売上を推計し、会社予想・四季報とのずれを見る」やり方(テスタ氏が語っていた方法)。
- やること: 上位200位を毎日保存(snapshots/ に入れて push)、タイトル→上場会社の対応表、順位→売上の換算(各社の開示売上で較正)、過去の順位履歴を取れる公開ソースの調査(Web Archive 等。接続許可が要るホストはまとめて提案)。
