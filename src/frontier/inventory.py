"""自前測定 M5: 上場リユース・中古車の自社サイト在庫メーター(掲載台数・在庫点数の表示を毎日読む)。

何の業績を先読みする測定か:
  ネクステージ(3186)の中古車掲載台数(全体、輸入車、ボディタイプ別)。在庫台数は「仕入れ(買取・オークション)の勢い − 販売」。
  四半期末の棚卸資産(商品)の水準と、在庫の積み増し/圧縮の向き(=次の四半期の販売台数・値引き圧力)を、決算の前に測る。
  ボディタイプ構成(軽・SUV・ミニバン)は単価ミックス。
どの会社に効くか: ネクステージ(3186)。較正先は四半期決算短信の棚卸資産と、決算説明資料の小売販売台数・在庫台数(月次開示は無い)。
毎日同じ条件か: 同じURL(/stockcar/ 系)の「中古車 掲載台数:N 台」を1日1回。サイト側は「(MM月DD日更新)」と日次更新を表示。
  表示が変わると no_match になる(値は欠測。規則を直したら rule_ver を上げる)。
測らないと決めたサイト(mapcamera, komehyo, trefac, bookoff, 221616)と理由は docs/frontier.md 1-4。

使い方: python -m src.frontier.inventory   (1日1回。8リクエスト、間隔は robots の Crawl-delay=5 秒以上)
"""
import sys

from .sitecount import run

NX = r"掲載台数[::]\s*([\d,]+)\s*台"
SITES = [
    {"name": "nextage", "code": "3186", "base": "https://www.nextage.jp", "interval": 6, "rule_ver": 1, "pages": [
        ("stock_total", "/stockcar/", NX),
        ("stock_import", "/stockcar/?mode=2&genre=1", NX),
        ("stock_kei", "/stockcar/bodytype+kei/", NX),
        ("stock_compact", "/stockcar/bodytype+compactcar/", NX),
        ("stock_minivan", "/stockcar/bodytype+minivan/", NX),
        ("stock_suv", "/stockcar/bodytype+suv/", NX),
        ("stock_hybrid", "/stockcar/bodytype+hybrid/", NX),
    ]},
]

if __name__ == "__main__":
    sys.exit(run("inventory", SITES))
