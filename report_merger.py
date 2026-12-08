"""Thin compatibility entry point delegating ``python report_merger.py`` to yamelias."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from yamelias.core.errors import YameliasError  # noqa: E402
from yamelias.report.engine import merge_reports  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python report_merger.py <report_1.html> [report_2.html ...]", file=sys.stderr)
        return 1
    try:
        out_path = merge_reports(args, output_dir="merged_reports")
    except YameliasError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Merged report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
