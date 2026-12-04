"""自前測定 M4: 上場プラットフォームの掲載件数カウンター(検索結果の「N 件中」の表示を毎日読む)。

何の業績を先読みする測定か:
  ココナラ(4176)の 出品サービス総数・プロ人材(出品者)数・単発の仕事(公開依頼)の累計件数・継続(時給/月給)の仕事件数・占いカテゴリの出品数。
  公開依頼の累計件数の日次増分=その日に投稿された仕事の数(発注側の需要)。出品数・出品者数の増分=供給側の流入。
  四半期の流通高(マーケットプレイス)と、継続の仕事(ココナラテック/アシスト等の人材紹介系)の伸びを、決算の前に測る。
どの会社に効くか: ココナラ(4176)。較正先は四半期決算の流通高・購入UU・営業収益(決算説明資料)。月次開示は無い。
毎日同じ条件か: 同じURL・並び順既定・ログインなしで「N 件中」を1日1回。累計か現存かは項目ごとに違うので、
  水準ではなく日次増分を使う(増分が負になる日=削除・非公開化が上回った日)。
測らないと決めたサイト(crowdworks, en-japan, lancers, homes, baitoru, job-medley, gnavi, demae-can, green, makuake, veltra)と理由は
docs/frontier.md 1-4。

使い方: python -m src.frontier.listings   (1日1回。6リクエスト、間隔5秒)
"""
import sys

from .sitecount import run

CC = r"([\d,]+)\s*件中\s*1\s*-"
SITES = [
    {"name": "coconala", "code": "4176", "base": "https://coconala.com", "interval": 5, "rule_ver": 1, "pages": [
        ("services_total", "/search", CC),
        ("providers_total", "/users", CC),
        ("requests_total", "/requests", CC),
        ("jobs_continuous", "/job_matching/outsources", CC),
        ("services_uranai", "/categories/3", CC),
    ]},
]

if __name__ == "__main__":
    sys.exit(run("listings", SITES))
