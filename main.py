"""Compatibility wrapper that delegates to the rich CLI implementation."""

from __future__ import annotations

from denoisy_image.cli import run_cli


def main() -> None:
    """Invoke the command line interface with default arguments."""

    run_cli([])


if __name__ == "__main__":
    main()
