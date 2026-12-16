"""The `triage` command.

    triage check          is this computer ready? (files, power, speed, decisions equal the evaluation)
    triage check --live-only   check Binance depth, trades and snapshot without running the replay
    triage demo           the recorded FOMC decision, played through the whole system
    triage demo --story cpi       the gate refuses a model with a better score
    triage live           Binance right now (needs internet)
    triage dashboard      one page in the browser: Binance live, or a replay (replay works offline)
    triage dashboard --saved   the older saved pages, no engine running
    triage record         record raw Binance messages into ./data/raw

`python -m triage ...` does the same when the `triage` command is not on the PATH.
"""
from __future__ import annotations

import sys


def _demo(argv: list[str]) -> int:
    from triage.live_demo import main
    return main(argv)


def _live(argv: list[str]) -> int:
    return _demo(["--live", *argv])


def _check(argv: list[str]) -> int:
    from triage.preflight import main
    return main(argv)


def _record(argv: list[str]) -> int:
    from triage.recorder import main
    sys.argv = ["triage record", *argv]
    main()
    return 0


def _dashboard(argv: list[str]) -> int:
    from triage.live_page import main
    return main(argv)


COMMANDS = dict(check=_check, demo=_demo, live=_live, dashboard=_dashboard, record=_record)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-V", "--version"):
        from triage import __version__
        print(f"triage {__version__}")
        return 0
    if argv and argv[0] in COMMANDS:
        return COMMANDS[argv[0]](argv[1:]) or 0
    asked = not argv or argv[0] in ("-h", "--help", "help")
    if not asked:
        print(f"unknown command: {argv[0]}\n")
    print(__doc__.strip())
    return 0 if asked else 2


if __name__ == "__main__":
    sys.exit(main())
