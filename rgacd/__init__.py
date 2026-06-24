"""Source-tree import shim for running `python -m rgacd...` without install.

The real package lives under `src/rgacd`. This shim only extends the package
search path when commands are launched from the repository root.
"""

from __future__ import annotations

from pathlib import Path

_SRC_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "rgacd"
if _SRC_PACKAGE.exists():
    __path__.append(str(_SRC_PACKAGE))  # type: ignore[name-defined]

