"""ドライバー系データを1コマンドで全部更新する。

  python -m src.collect.drivers.update_all                 # 日次運用(差分のみ。数分〜十数分)
  python -m src.collect.drivers.update_all --skip trade    # 一部を飛ばす
  python -m src.collect.drivers.update_all --only appstore,market

各収集は独立で、1つが失敗・拒否されても残りは続ける。最後に reports/drivers-summary.md を作り直す。
貿易統計の過去分の埋め戻しは別途: python -m src.collect.drivers.trade_estat --from-year 1988
"""
from __future__ import annotations

import argparse
import time
import traceback

from .common import log

STEPS = ["appstore", "games", "market", "jepx", "trade", "boj", "jma", "estat_files", "summary"]


def run(name: str) -> None:
    if name == "appstore":
        from . import appstore
        appstore.main([])
    elif name == "games":  # Google Play 上位200、App Store 上位200、日次レポート(src/games/、docs/STATE-games.md)
        from src.games import update
        update.main([])
    elif name == "market":
        from . import market_yahoo
        market_yahoo.main([])
    elif name == "jepx":
        from . import jepx
        jepx.main([])
    elif name == "trade":
        from . import trade_estat
        trade_estat.main([])  # 当年と前年の差分
    elif name == "boj":
        from . import boj
        boj.main([])
    elif name == "jma":
        from . import jma
        jma.main([])
    elif name == "estat_files":
        from . import estat_files
        estat_files.main([])
    elif name == "summary":
        from . import summary
        summary.main([])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    a = ap.parse_args(argv)
    only = [s for s in a.only.split(",") if s]
    skip = [s for s in a.skip.split(",") if s]
    results = []
    for s in STEPS:
        if (only and s not in only) or s in skip:
            continue
        t0 = time.time()
        try:
            run(s)
            results.append((s, "ok", time.time() - t0))
        except Exception as e:  # noqa: BLE001
            log("update_all", f"{s} 失敗: {e}\n{traceback.format_exc()}")
            results.append((s, f"失敗: {e}", time.time() - t0))
    for s, st, sec in results:
        log("update_all", f"{s}: {st} ({sec:.0f}秒)")


if __name__ == "__main__":
    main()
