"""Main real-time pipeline entrypoint (Stage 8)."""

from __future__ import annotations

from config import load_config


def main(argv: list[str] | None = None) -> int:
    _ = load_config(argv)
    raise NotImplementedError("Pipeline orchestration in main.py will be implemented in Stage 8.")


if __name__ == "__main__":
    raise SystemExit(main())
