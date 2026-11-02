"""The one-command stop, from any folder, in any terminal:

    python3 ~/bridge_run/bridge/stop.py

The same as ``cd ~/bridge_run && python3 -m bridge.lab stop``. The bare ``python3 -m bridge.lab
stop`` only works inside that folder: the project is deliberately not installed, and a fresh
SSH login starts in the home folder (assumption, on the Pi), where it dies at import without
touching a chip. This file finds its own folder, so robot.json is read from there too. If
even the import fails it says so loudly: a person typing this wants the robot stopped.

Runs on the Pi: standard library here, ``bridge.lab`` (and so numpy) behind the import.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXIT_STOP_FAILED = 3  # bridge.safety's, which this file must not need in order to say it


def main(argv: list[str] | None = None) -> int:
    try:
        sys.path.insert(0, str(ROOT))
        os.chdir(ROOT)
        from bridge.lab import main as lab_main  # noqa: PLC0415 - the failure must land in this try

        return lab_main(["stop", *(sys.argv[1:] if argv is None else argv)])
    except Exception:  # noqa: BLE001 - nothing may end this without telling the person
        traceback.print_exc()
        print("THE STOP DID NOT RUN: THE SERVOS MAY STILL BE DRIVEN. CUT THE POWER NOW.", flush=True)
        return EXIT_STOP_FAILED


if __name__ == "__main__":
    sys.exit(main())
