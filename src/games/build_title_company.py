"""スナップショットに出てくるゲーム → 日本の上場会社 の対応表を作る。

  python -m src.games.build_title_company

入力: snapshots/googleplay, snapshots/appstore200, snapshots/appstore(ゲームのセールスランキングに出た全アプリ)
出力:
  data/games/title_company.csv   全アプリ(上場会社に結びつかないものは code 空欄)
  src/games/title_company.csv    上場会社に結びついた行だけ(git に入れる)
1アプリが複数社に関係する場合は行を分ける(例: 配信=スクエニ、共同開発=コロプラ)。

規則は下の2つの表。**どれも担当者(AI)の知識によるもので、一次資料(有価証券報告書・決算説明資料)との突き合わせは未実施**。
confidence: high=販売元名がそのまま上場会社/その有名な完全子会社、medium=子会社関係や開発・IP関係をよく知られた事実として記憶、
low=記憶があいまい・関係が変わった可能性あり。relation:
  self=自社(子会社含む)配信、dev=開発/運営受託・共同開発(配信は他社)、ip=IP許諾元、affil=持分法・関連会社経由、
  platform=他社タイトルを自社プラットフォーム名義で配信(手数料のみ)
"""
from __future__ import annotations

import csv
import re
import unicodedata

from src.collect.drivers.common import ROOT

from . import store

# (販売元名の正規表現(小文字・NFKC 後), 証券コード, 会社名, relation, confidence, 注記)
PUBLISHER_RULES = [
    (r"^konami|コナミ", "9766", "コナミグループ", "self", "high", ""),
    (r"bandai ?namco|バンダイナムコ|^bandai co|^bandai spirits|株式会社バンダイ", "7832", "バンダイナムコHD", "self", "high", ""),
    (r"square ?enix|スクウェア・エニックス|^taito|タイトー", "9684", "スクウェア・エニックスHD", "self", "high", "タイトーは完全子会社"),
    (r"^sega|セガ|^sammy|サミーネットワークス|^atlus|アトラス", "6460", "セガサミーHD", "self", "high", ""),
    (r"xflag|^mixi|ミクシィ|株式会社mixi", "2121", "MIXI", "self", "high", "XFLAG は MIXI のゲームブランド"),
    (r"gungho|ガンホー", "3765", "ガンホー・オンライン・エンターテイメント", "self", "high", ""),
    (r"cygames|sumzap|qualiarts|applibot|colorful ?palette|craft ?egg|grenge|サムザップ|アプリボット|cyberagent|サイバーエージェント", "4751",
     "サイバーエージェント", "self", "medium", "いずれもサイバーエージェントの子会社(Cygames は連結子会社。グレンジは記憶ベース)"),
    (r"koei ?tecmo|コーエーテクモ", "3635", "コーエーテクモHD", "self", "high", ""),
    (r"^capcom|カプコン", "9697", "カプコン", "self", "high", ""),
    (r"^nintendo|任天堂", "7974", "任天堂", "self", "high", ""),
    (r"pok[eé]mon company|株式会社ポケモン", "7974", "任天堂", "affil", "medium", "株式会社ポケモンは任天堂の持分法適用会社(非上場)。任天堂の利益への寄与は持分法と版権収入のみ"),
    (r"^dena|ディー・エヌ・エー", "2432", "ディー・エヌ・エー", "self", "high", ""),
    (r"^mobage", "2432", "ディー・エヌ・エー", "platform", "medium", "mobage 名義の配信。DeNA の取り分はプラットフォーム手数料で、タイトルの売上そのものではない(指数に入れない)"),
    (r"^nexon|ネクソン", "3659", "ネクソン", "self", "high", "売上の大半は韓国・中国のPC/モバイル。日本のアプリ順位では効かない"),
    (r"^line |^line$|line corporation|ly corporation|line ?ヤフー", "4689", "LINEヤフー", "self", "high", "会社全体に対するゲーム比率は小さい"),
    (r"aniplex|アニプレックス|lasengle|ラセングル|sony|ソニー|forwardworks", "6758", "ソニーグループ", "self", "high", "FGO は大きいがソニー全体では小さい"),
    (r"^wfs|wright flyer|^gree[ ,]|^gree$|グリー|pokelabo|ポケラボ", "3632", "グリーHD", "self", "high", "WFS・ポケラボ・GREE Entertainment は子会社"),
    (r"^aiming|エイミング", "3911", "Aiming", "self", "high", ""),
    (r"drecom|ドリコム", "3793", "ドリコム", "self", "high", ""),
    (r"akatsuki|アカツキ", "3932", "アカツキ", "self", "high", ""),
    (r"colopl|コロプラ", "3668", "コロプラ", "self", "high", ""),
    (r"^klab|クラブ株式会社", "3656", "KLab", "self", "high", ""),
    (r"^gumi|株式会社gumi", "3903", "gumi", "self", "high", ""),
    (r"^coly|株式会社coly", "4175", "coly", "self", "high", ""),
    (r"voltage|ボルテージ", "3639", "ボルテージ", "self", "high", ""),
    (r"^ateam|エイチーム", "3662", "エイチームHD", "self", "low", "ゲーム事業の縮小・譲渡の動きがあった記憶。現在も自社配信かは未確認"),
    (r"^enish|エニッシュ", "3667", "enish", "self", "high", ""),
    (r"^cave|ケイブ|^delgames|でらゲー", "3760", "ケイブ", "self", "medium", "でらゲーは子会社(記憶ベース)"),
    (r"mynet|マイネット", "3928", "マイネット", "self", "medium", "他社タイトルの運営移管が主"),
    (r"bank of innovation|バンク・オブ・イノベーション", "4393", "バンク・オブ・イノベーション", "self", "high", ""),
    (r"bushiroad|ブシロード", "7803", "ブシロード", "self", "high", ""),
    (r"marvelous|マーベラス|honey ?parade|^g-mode|ジー・モード", "7844", "マーベラス", "self", "medium", "HONEY PARADE GAMES、ジー・モードは子会社(記憶ベース)"),
    (r"liberent|リベル|aeria|アエリア", "3758", "アエリア", "self", "medium", "リベル・エンタテインメントは子会社(記憶ベース)"),
    (r"mobile ?factory|モバイルファクトリー", "3912", "モバイルファクトリー", "self", "high", ""),
    (r"altplus|オルトプラス", "3672", "オルトプラスHD", "self", "medium", ""),
    (r"wonder ?planet|ワンダープラネット", "4199", "ワンダープラネット", "self", "high", ""),
    (r"appirits|アピリッツ", "4174", "アピリッツ", "self", "high", ""),
    (r"imagineer|イマジニア", "4644", "イマジニア", "self", "high", ""),
    (r"nippon ichi|日本一ソフトウェア", "3851", "日本一ソフトウェア", "self", "high", ""),
    (r"^heroz", "4382", "HEROZ", "self", "high", ""),
    (r"kadokawa|dwango|ドワンゴ|fromsoftware", "9468", "KADOKAWA", "self", "high", ""),
    (r"^tomy|takara ?tomy|タカラトミー", "7867", "タカラトミー", "self", "high", ""),
    (r"mobcast|モブキャスト", "3664", "WIZE(旧モブキャストHD)", "self", "low", "社名変更後の事業内容は未確認"),
    (r"^kayac|カヤック", "3904", "カヤック", "self", "high", ""),
    (r"^edia|エディア", "3935", "エディア", "self", "medium", ""),
    (r"tokyo ?tsushin|東京通信", "7359", "東京通信グループ", "self", "medium", "広告収入型のカジュアルゲームが主で、セールス順位には出にくい"),
    (r"falcom|ファルコム", "3723", "日本ファルコム", "self", "high", ""),
    (r"cyberstep|サイバーステップ", "3810", "サイバーステップHD", "self", "high", ""),
    (r"furyu|フリュー", "6238", "フリュー", "self", "high", ""),
    (r"^toho|東宝", "9602", "東宝", "self", "high", ""),
    (r"^cover corp|カバー株式会社", "5253", "カバー", "self", "high", ""),
    (r"anycolor", "5032", "ANYCOLOR", "self", "high", ""),
    (r"commseed|コムシード", "3739", "コムシード(名証。東証の銘柄一覧に無い)", "self", "medium", "株価データは未取得"),
    (r"avex|エイベックス", "7860", "エイベックス", "self", "high", ""),
    (r"^sanrio|サンリオ", "8136", "サンリオ", "self", "high", ""),
    (r"^genda|株式会社genda", "9166", "GENDA", "self", "medium", "GiGO のオンラインクレーン等。会社全体ではアミューズメント施設が主で、アプリ順位では効かない"),
    (r"universal entertainment|ユニバーサルエンターテインメント", "6425", "ユニバーサルエンターテインメント", "self", "medium", "遊技機アプリ。会社全体では遊技機・カジノが主で、アプリ順位では効かない"),
    (r"gravity game arise", "3765", "ガンホー・オンライン・エンターテイメント", "affil", "medium", "子会社 Gravity(NASDAQ上場)の日本法人"),
    (r"^gmo|gmoインターネット", "9449", "GMOインターネットグループ", "self", "low", "ゲームは小さい"),
]

# (アプリ名の正規表現(小文字・NFKC 後), 証券コード, 会社名, relation, confidence, 注記)。販売元規則に加えて行を足す。
TITLE_RULES = [
    (r"ドラゴンクエストウォーク", "3668", "コロプラ", "dev", "medium", "スクエニと共同開発。コロプラの売上の柱(依存度 高)"),
    (r"ドッカンバトル", "3932", "アカツキ", "dev", "medium", "バンダイナムコと共同開発・運営。アカツキの売上の柱(依存度 高)"),
    (r"ロマンシング ?サガ ?リ・?ユニバース|ロマサガ", "3932", "アカツキ", "dev", "medium", "スクエニと共同開発"),
    (r"ドラゴンクエストタクト", "3911", "Aiming", "dev", "medium", "スクエニ配信、Aiming 開発"),
    (r"ホロライブ麻雀|ホロじゃん|ホロライブドリームス|hololive|ホロライブ", "5253", "カバー", "ip", "medium", "ホロライブIPの許諾。カバーの売上は配信・物販が主で、アプリの寄与は許諾料のみ"),
    (r"にじさんじ", "5032", "ANYCOLOR", "ip", "medium", "IP許諾"),
    (r"呪術廻戦 ?ファントムパレード|ファンパレ", "9602", "東宝", "ip", "medium", "TOHO Games として企画・配信に関与(配信名義は Sumzap)"),
    (r"学園アイドルマスター", "4751", "サイバーエージェント", "dev", "medium", "バンダイナムコ配信、QualiArts 開発"),
    (r"プロジェクトセカイ", "4751", "サイバーエージェント", "dev", "medium", "セガ配信、Colorful Palette(サイバーエージェント子会社)と共同"),
    (r"ファイナルファンタジーvii エバークライシス|ever ?crisis", "4751", "サイバーエージェント", "dev", "medium", "スクエニ配信、アプリボット開発"),
    (r"pok[eé]mon trading card game pocket|pok[eé]mon tcg pocket|ポケポケ|ポケモンカード.*pocket", "2432", "ディー・エヌ・エー", "dev", "medium", "株式会社ポケモン配信、クリーチャーズと DeNA が開発。DeNA のゲーム利益への寄与が大きい"),
    (r"ポケモンマスターズ", "2432", "ディー・エヌ・エー", "dev", "medium", "共同開発・運営"),
    (r"モンスターハンター ?アウトランダーズ|monster hunter now|モンハン", "9697", "カプコン", "ip", "medium", "IP許諾(配信は Level Infinite / Niantic)。カプコンの売上は家庭用・PCが主"),
    (r"ブルーアーカイブ", "3659", "ネクソン", "affil", "medium", "開発は子会社 NEXON Games(韓国上場)。日本配信は Yostar"),
    (r"モンスターストライク", "3760", "ケイブ", "dev", "low", "子会社でらゲーがモンストの開発・運営に関与し収益分配を受けている、という記憶(未確認)"),
    (r"(ワンピース|one piece) ?トレジャークルーズ|トレクル", "3793", "ドリコム", "dev", "medium", "バンダイナムコ配信、ドリコム開発・運営"),
    (r"ダービースタリオン ?マスターズ", "3793", "ドリコム", "self", "medium", ""),
    (r"ディズニー ?ツムツム(?!ランド)", "4689", "LINEヤフー", "self", "high", ""),
    (r"#コンパス", "9468", "KADOKAWA", "ip", "medium", "NHN PlayArt とドワンゴの共同"),
    (r"あんさんぶるスターズ", "", "", "", "", ""),
    (r"ドラゴンボール|ワンピース|one piece|ナルト|naruto|ブリーチ|bleach|呪術廻戦|僕のヒーローアカデミア|ハイキュー|遊☆?戯☆?王|キャプテン翼", "", "", "", "", ""),
    (r"グランブルーファンタジー", "4751", "サイバーエージェント", "self", "medium", "Cygames。配信名義が mobage(DeNA)の版がある"),
    (r"信長の野望 真戦|三國志 真戦|三國志 戦棋版", "3635", "コーエーテクモHD", "ip", "medium", "コーエーテクモのIP許諾・監修(配信は Qookka)。許諾料収入のみ"),
    (r"ウマ娘", "4751", "サイバーエージェント", "self", "high", "Cygames。サイバーエージェントのゲーム事業の柱"),
    (r"bleach.*brave souls|ブレソル", "3656", "KLab", "self", "high", "KLab の売上の柱の1つ"),
    (r"キャプテン翼.*たたかえ", "3656", "KLab", "self", "high", "KLab の売上の柱の1つ"),
    (r"陰の実力者になりたくて|マスターオブガーデン", "3911", "Aiming", "self", "medium", ""),
    (r"転生したらスライムだった件 魔王と竜の建国譚|まおりゅう", "7832", "バンダイナムコHD", "self", "medium", ""),
    (r"ヘブンバーンズレッド", "3632", "グリーHD", "self", "high", "WFS×Key。グリーのゲーム事業の柱"),
    (r"メメントモリ", "4393", "バンク・オブ・イノベーション", "self", "high", "売上の大半(依存度 極めて高)"),
    (r"wizardry variants daphne|ウィザードリィ ヴァリアンツ", "3793", "ドリコム", "self", "high", "自社配信。ドリコムの利益を左右"),
    (r"刀剣乱舞", "", "", "", "", ""),
    (r"スタンドマイヒーローズ|魔法使いの約束|ブレイクマイケース", "4175", "coly", "self", "high", "この3本で売上の大半(依存度 高)"),
    (r"a3!", "3758", "アエリア", "self", "medium", "リベル・エンタテインメント"),
    (r"駅メモ|ステーションメモリーズ", "3912", "モバイルファクトリー", "self", "high", "売上の大半(依存度 高)。ただしブラウザ版・位置情報課金もある"),
    (r"クラッシュフィーバー", "4199", "ワンダープラネット", "self", "high", ""),
    (r"パズル&ドラゴンズ|パズル＆ドラゴンズ|パズドラ", "3765", "ガンホー・オンライン・エンターテイメント", "self", "high", "国内売上の柱(依存度 高)。連結では子会社 Gravity(ラグナロク、海外)も大きい"),
    (r"ラグナロク", "3765", "ガンホー・オンライン・エンターテイメント", "affil", "medium", "子会社 Gravity(NASDAQ)のIP。日本配信が別会社のこともある"),
    (r"白猫プロジェクト|白猫", "3668", "コロプラ", "self", "high", ""),
    (r"将棋ウォーズ", "4382", "HEROZ", "self", "high", ""),
    (r"メダロットs", "4644", "イマジニア", "self", "high", ""),
    (r"ディスガイアrpg", "3851", "日本一ソフトウェア", "ip", "low", "配信・運営会社は未確認"),
]
TITLE_RULES = [r for r in TITLE_RULES if r[1]]

# 会社ごとの注記(レポート用)。決算期・1タイトル依存度は知識ベース。未確認。
COMPANY_NOTES = {
    "4393": ("9月", "極めて高(メメントモリ)"), "3765": ("12月", "高(パズドラ。連結では Gravity も大)"), "2121": ("3月", "高(モンスト。ほかにスポーツ・投資)"),
    "3668": ("9月", "高(ドラクエウォーク)"), "3932": ("3月", "高(ドッカンバトル)"), "3793": ("3月", "中〜高(Wizardry Daphne、受託運営)"),
    "3911": ("12月", "中(受託開発と自社配信の混合)"), "3656": ("12月", "高(ブレソル、キャプテン翼。海外比率高)"), "4175": ("1月", "高(女性向け3本)"),
    "3912": ("12月", "高(駅メモ)"), "3632": ("6月", "中(ヘブバン等。投資・メタバースもある)"), "4751": ("9月", "低〜中(ゲームは全社の一部。ウマ娘の寄与大)"),
    "9766": ("3月", "低(モバイルは一部。eFootball・プロスピA は海外/多機種)"), "7832": ("3月", "低(玩具・家庭用・アミューズメントが大)"),
    "9684": ("3月", "低〜中(スマホ・PCブラウザ区分あり。HD ゲームと出版が大)"), "6460": ("3月", "低(遊技機・家庭用が大)"), "3635": ("3月", "低〜中"),
    "2432": ("3月", "中(ポケポケ次第でゲーム利益が大きく動く。ほかにスポーツ・ライブ配信・ヘルスケア)"), "9697": ("3月", "低(家庭用・PC が主)"),
    "7974": ("3月", "低(ハード・家庭用が主)"), "3659": ("12月", "低(韓国・中国が主)"), "4689": ("3月", "低"), "6758": ("3月", "低"),
    "5253": ("3月", "低(IP許諾料のみ)"), "9602": ("2月", "低(映画・不動産が主)"), "3903": ("4月", "中"), "3760": ("5月", "中〜高(未確認)"),
    "7803": ("6月", "低〜中(カード・ライブが主)"), "7844": ("3月", "低〜中"), "3758": ("12月", "中"), "4199": ("8月", "高"),
    "3639": ("6月", "中"), "3667": ("12月", "高"), "9468": ("3月", "低"), "7867": ("3月", "低"), "3928": ("12月", "中"),
}

COLS = ["store", "app_id", "title", "publisher", "best_rank_games", "code", "company", "relation", "confidence", "rule", "note"]


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").lower().strip()


def match(title: str, publisher: str) -> list[tuple]:
    out, seen = [], set()
    p, t = norm(publisher), norm(title)
    for rx, code, comp, rel, conf, note in PUBLISHER_RULES:
        if re.search(rx, p) and code not in seen:
            seen.add(code)
            out.append((code, comp, rel, conf, "publisher", note))
    for rx, code, comp, rel, conf, note in TITLE_RULES:
        if re.search(rx, t):
            if code in seen:  # 販売元規則と同じ会社なら注記だけ足す
                out = [(c, m, r, f, "publisher+title", note or n) if c == code else (c, m, r, f, k, n) for c, m, r, f, k, n in out]
            else:
                seen.add(code)
                out.append((code, comp, rel, conf, "title", note))
    return out


def apps() -> list[dict]:
    rows = []
    for st in ("googleplay", "appstore200", "appstore"):
        d = store.load_ranks(st)
        d = d[d.feed.str.startswith("grossing_games") | d.feed.str.startswith("grossing_ipad_games")]
        if d.empty:
            continue
        overall = d[d.feed == "grossing_games"].groupby("app_id")["rank"].min()
        last = d.sort_values("snapshot_jst").groupby("app_id").last()
        for k, r in last.iterrows():
            rows.append({"store": "appstore" if st.startswith("appstore") else st, "app_id": k, "title": r["name"],
                         "publisher": r["publisher"], "best_rank_games": int(overall[k]) if k in overall.index else ""})
    seen, out = set(), []
    for r in rows:  # appstore200 と appstore の重複を除く
        if (r["store"], r["app_id"]) not in seen:
            seen.add((r["store"], r["app_id"]))
            out.append(r)
    return out


def main(argv=None) -> None:
    full, mapped = [], []
    for a in apps():
        ms = match(a["title"], a["publisher"])
        if not ms:
            full.append({**a, "code": "", "company": "", "relation": "", "confidence": "", "rule": "", "note": ""})
        for code, comp, rel, conf, rule, note in ms:
            row = {**a, "code": code, "company": comp, "relation": rel, "confidence": conf, "rule": rule, "note": note}
            full.append(row)
            mapped.append(row)
    key = lambda r: (r["code"] or "zzzz", r["store"], r["best_rank_games"] if r["best_rank_games"] != "" else 999, r["title"])  # noqa: E731
    for path, rows in ((ROOT / "data" / "games" / "title_company.csv", full), (ROOT / "src" / "games" / "title_company.csv", mapped)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(sorted(rows, key=key))
    n_apps = len({(r["store"], r["app_id"]) for r in full})
    n_map = len({(r["store"], r["app_id"]) for r in mapped})
    print(f"アプリ {n_apps} 件(ストア別に数える)、うち上場会社に結びついたもの {n_map} 件、"
          f"対応行 {len(mapped)}、会社数 {len({r['code'] for r in mapped})}")


if __name__ == "__main__":
    main()
