# STATE-ml: マクロ型モデル 第2弾(ml-v2)の状態

最終更新 2026-12-04。結果は `reports/ml-v2.md`、仕様と各段階の記録は `docs/experiments.md` の「マクロ型モデル 第2弾」節。

## 現在の状態

- 一通り完了(設定の選択 → 確認 2022〜2024 → 最終ホールドアウト 2025〜2026 を1回)。動いているバックグラウンド処理は無い。
- 結論: 順位の予測力(IC 0.10〜0.12)は3期間とも再現。売買代金10億円以上・コスト控除後の買い(主指標)は +8.9% → −5.2% → +14.0%(t 1.6)で関門1 不通過。**実弾に進める戦略は無い。日次スコアは参考値。**
- 2025〜2026年はこのモデルの最終ホールドアウトとして使用済み。次の未使用期間は2027年以降。

## ファイル

| 種類 | 場所 |
|---|---|
| コード | `src/ml/common.py`(価格行列・値幅制限)、`features.py`(特徴量129本と目的変数)、`jq_features.py`(J-Quants 21本)、`train.py`、`evaluate.py`、`ablate.py`、`earn.py`、`survivor.py`、`daily_scores.py` |
| データ(git 管理外、作り直せる) | `data/ml/px/`(価格行列 0.7GB)、`data/ml/wide/`(1特徴量=1ファイル、営業日×銘柄の float32、計 約9GB)、`data/ml/preds/<run>/`(予測)、`data/ml/models/`(日次スコア用モデル)、`data/ml/config.json`(選んだ設定)、`strategy.json`(主戦略)、`results_*.json` |
| レポート | `reports/ml-v2.md`(本体)、`ml-v2.tables.{tune,confirm,holdout}[.B2].md`、`ml-v2.pair-C02-CJ2.*.md`、`ml-v2.ablate.confirm.md`、`ml-v2.earn.*.md`、`ml-v2.survivor.md`、`ml-daily.md`(日次スコア、上書き) |

run 名: B = 順位ラベル(リッジつき)、**B2 = 基準化リターンのラベル(主モデル)**、A2 / A2_drop{P,L,E,S,M} = 上位1,500・週次のグループ除去、C02 / CJ2 = 学習開始2017の J-Quants なし / あり。

## 再実行コマンド(コンテナを作り直したとき。全部で3〜4時間、4コア・16GB)

```bash
pip install lightgbm scikit-learn pyarrow scipy
# 前提: data/prices、data/events.parquet、data/drivers、data/universe、data/jquants(fins_summary・bars_daily・master・topix)が docs/STATE.md の手順で揃っていること
rm -rf data/ml/px && python3 -m src.ml.common                 # 価格行列(2分)
python3 -m src.ml.features                                     # 特徴量・目的変数(約10分)
python3 -m src.ml.jq_features                                  # J-Quants 特徴量(約3分)
# data/ml/config.json と strategy.json が無ければ: python3 -m src.ml.train tune(約25分。config.json を作る)
nohup sh -c 'python3 -m src.ml.train run --run B2 --years 2016-2026 --holdout && \
  python3 -m src.ml.train run --run B --years 2016-2026 --holdout --ridge && \
  python3 -m src.ml.train run --run C02 --years 2020-2026 --holdout && python3 -m src.ml.train run --run CJ2 --years 2020-2026 --holdout && \
  python3 -m src.ml.train run --run A2 --years 2016-2024 --hs 20 && for g in P L E S M; do python3 -m src.ml.train run --run A2 --years 2016-2024 --hs 20 --drop $g; done' > logs/ml_run.log 2>&1 &
python3 -m src.ml.evaluate --stage holdout --run B2 --tag .B2   # strategy.json が無いときは先に --stage tune --run B(保有規則の選択)
python3 -m src.ml.evaluate --stage holdout --run B
python3 -m src.ml.ablate --stage confirm && python3 -m src.ml.ablate --stage holdout --pair C02,CJ2
python3 -m src.ml.earn --stage holdout && python3 -m src.ml.survivor
```

- 学習は出来ている年の予測ファイルを飛ばすので、同じコマンドで続きから再開できる。
- **LightGBM を2本同時に流さない**(4コアを取り合って1本あたり5〜10倍遅くなる)。1本ずつ直列で。
- `train.py` は `--holdout` を付けない限り2025年以降を計算しない(今回は使用済みなので、作り直しでは付けてよい)。
- `config.json`(yn ラベル・63葉・min_data 1000・200本・リッジ α=1e4)と `strategy.json`(20日・buffer)が消えた場合、`tune` と `evaluate --stage tune` で同じものが再現されるはず(乱数種固定)。違う値になったら experiments.md の記録を正とする。

## 毎日スコアを出す手順

```bash
# docs/STATE.md の定期更新(TDnet・株価・J-Quants)の後に
rm -rf data/ml/px && python3 -m src.ml.common && python3 -m src.ml.features && python3 -m src.ml.jq_features
python3 -m src.ml.daily_scores --set base      # または --set J(J-Quants 特徴量つき)。月1回程度 --retrain でモデルを作り直す
```

- 出力は `reports/ml-daily.md`(上位30、10億円以上/全銘柄)と `data/ml/daily/<日付>_<set>.csv`(全銘柄)。冒頭に「参考値」と明記してある。
- スコアは最終営業日 t の引けまでの情報。想定約定は翌営業日の引け。株価の取り直しは全銘柄で約70分かかるので、実質は週1回(週末)の運用が現実的(主戦略も週次)。
- 特徴量を作り直すと列の並びが変わることがある。`daily_scores.py` は並びがモデルと違えば止まるので、そのときは `--retrain`。

## 未解決

1. 主指標(10億円以上・コスト後)が期間で符号を変える理由が分かっていない(2021〜2024年の4年連続マイナス)。相場の型(大型バリュー主導)との関係は未分析。
2. 生存バイアスは等ウェイトと単純ルールでしか実測していない(−0.3〜+0.5%/年)。モデルの上位・下位に廃止銘柄がどう入るかは未測定。2012〜2016年は実測できない。
3. コストは仮定値。小型(1億円未満 0.5%)は甘い可能性。引け・寄りの実際の約定は未確認(関門4 未実施)。
4. J-Quants のサマリーが「当時の値」か「訂正後の値」か未確認。時価総額は自前計算(J-Quants の MktCap と未照合)。
5. Yahoo 株価の小さな調整ミスは未検査。J-Quants の調整済み株価への一本化が未了。
6. リッジは順位ラベル版だけ。グループ除去は20日・上位1,500だけ。

## 次の改善候補(優先度順)

1. 「避ける側」のフィルターとして使う検証(最下位十分位と決算前 E1 の Q1 が一番安定)。他の測定器(ゲーム順位など)で選んだ候補に掛ける形を別仕様で。
2. 自前データ(frontier)の特徴量を足して、C02 対 CJ2 と同じ枠で追加前後を比較する(`features.json` に新しいグループを足し、`train.py` の run を増やすだけ)。
3. J-Quants 日足で価格特徴量を作り直し、2017年以降を廃止銘柄込みで再検証。
4. 回転を減らす工夫(スコア平滑化、コスト込みの入れ替え判定)。新しい試行として数える。
5. 有料データ: J-Quants Premium の需給(信用残・空売り・投資部門別)、アナリスト予想、分足・板。
6. 関門4 の準備として、`ml-daily.md` の上位を毎週記録して実際の値動きと突き合わせる(記録目的)。
