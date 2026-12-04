"""ゲーム売上ランキング関連を1コマンドで更新する(src/collect/drivers/update_all.py の "games" ステップから呼ばれる)。

  python -m src.games.update            # Google Play 上位200 → App Store 上位200 → 対応表の作り直し → 日次レポート
  python -m src.games.update --force    # 前回から6時間未満でも取得する(動作確認用。普段は付けない)
各段は独立で、1つが失敗・拒否されても残りは続ける。取得後は snapshots/ と src/games/title_company.csv、
reports/games-daily.md を commit すること(順位は取り直せない)。
"""
from __future__ import annotations

import argparse
import importlib
import traceback

from src.collect.drivers.common import log

STEPS = [("googleplay", True), ("appstore200", True), ("build_title_company", False), ("daily_report", False)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for name, takes_force in STEPS:
        try:
            mod = importlib.import_module(f"src.games.{name}")
            mod.main(["--force"] if (a.force and takes_force) else [])
        except Exception as e:  # noqa: BLE001
            log("games", f"{name} 失敗: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
