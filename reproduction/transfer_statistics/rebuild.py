"""Rebuild both reports and cross-check the numerical results offline."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks")
    for script in ("report_moth.py", "verify_cv.py", "report_transfer.py"):
        runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
