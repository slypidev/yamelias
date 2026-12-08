"""Thin compatibility entry point delegating ``python main.py <config.yml>`` to yamelias."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from a source checkout without an editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from yamelias.cli.runner import run_pipeline  # noqa: E402
from yamelias.core.errors import YameliasError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: python main.py <path_to_pipeline.yml>", file=sys.stderr)
        return 1
    try:
        result = run_pipeline(args[0])
    except YameliasError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"Completed {result['run_id']} ({result['corpus_rows']} corpus rows). "
        f"Manifest: {result['manifest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
