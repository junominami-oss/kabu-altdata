"""ゲーム売上ランキング関連を1コマンドで更新する(src/collect/drivers/update_all.py の "games" ステップから呼ばれる)。

  python -m src.games.update          # Google Play 上位200 → App Store 上位200 → 日次レポート
各段は独立で、1つが失敗・拒否されても残りは続ける。
"""
from __future__ import annotations

import traceback

from src.collect.drivers.common import log


def main(argv=None) -> None:
    from . import appstore200, daily_report, googleplay
    for name, mod in (("googleplay", googleplay), ("appstore200", appstore200), ("daily_report", daily_report)):
        try:
            mod.main([])
        except Exception as e:  # noqa: BLE001
            log("games", f"{name} 失敗: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
