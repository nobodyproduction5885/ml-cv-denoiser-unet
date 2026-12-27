#!/usr/bin/env python3
"""Bump the project version and scaffold changelog entries."""

from __future__ import annotations

import argparse
from datetime import date
import re
from pathlib import Path

import tomllib


ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level",
        choices={"major", "minor", "patch"},
        default="patch",
        help="SemVer component to increment (default: patch)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only display the computed version without modifying files",
    )
    return parser.parse_args()


def load_version() -> str:
    data = tomllib.loads(PYPROJECT.read_text("utf-8"))
    return data["project"]["version"]


def bump(version: str, level: str) -> str:
    major, minor, patch = (int(part) for part in version.split("."))
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def update_pyproject(version: str, new_version: str) -> None:
    pattern = re.compile(rf"^version = \"{re.escape(version)}\"$", re.MULTILINE)
    text = PYPROJECT.read_text("utf-8")
    PYPROJECT.write_text(pattern.sub(f'version = "{new_version}"', text), "utf-8")


def update_changelog(new_version: str) -> None:
    today = date.today().isoformat()
    template = (
        f"## [{new_version}] - {today}\n\n"
        "### Added\n"
        f"- TODO(P2, 1h): Document highlights for {new_version}.\n\n"
        "### Changed\n"
        f"- TODO(P2, 1h): Document behaviour changes for {new_version}.\n\n"
        "### Fixed\n"
        f"- TODO(P2, 1h): Document fixes for {new_version}.\n\n"
    )
    content = CHANGELOG.read_text("utf-8")
    marker = "## ["
    index = content.find(marker)
    if index == -1:
        CHANGELOG.write_text("# Changelog\n\n" + template, "utf-8")
        return
    insertion = content.find(marker)
    CHANGELOG.write_text(content[:insertion] + template + content[insertion:], "utf-8")


def main() -> None:
    args = parse_args()
    current = load_version()
    new_version = bump(current, args.level)
    print(f"Current version: {current}")
    print(f"New version: {new_version}")
    if args.dry_run:
        return
    update_pyproject(current, new_version)
    update_changelog(new_version)
    print("Updated pyproject.toml and CHANGELOG.md")


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    main()
