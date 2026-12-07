#!/usr/bin/env python3
"""Normalize display equations to fenced ``math`` blocks.

The fenced form is rendered natively by GitHub and by the custom Arithmatex
SuperFences formatter configured in ``mkdocs.yml``. The script deliberately
ignores delimiters inside existing fenced code blocks.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
SINGLE_DOLLAR_RE = re.compile(r"^(?P<indent>[ \t]*)\$\$(?P<body>.+?)\$\$[ \t]*$")
SINGLE_SQUARE_RE = re.compile(r"^(?P<indent>[ \t]*)\\\[(?P<body>.+?)\\\][ \t]*$")
EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "build",
    "dist",
    "htmlcov",
    "site",
    "target",
    "venv",
}


@dataclass(frozen=True)
class Fence:
    character: str
    length: int


def markdown_files(root: Path) -> list[Path]:
    """Return repository Markdown sources, excluding generated/vendor trees."""

    files: list[Path] = []
    for path in root.rglob("*.md"):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def split_line(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def fence_from_line(raw: str) -> tuple[Fence, str] | None:
    match = FENCE_RE.match(raw)
    if not match:
        return None
    marker = match.group("marker")
    return Fence(marker[0], len(marker)), match.group("info").strip()


def is_fence_close(raw: str, fence: Fence) -> bool:
    stripped = raw.strip()
    return (
        len(stripped) >= fence.length
        and set(stripped) == {fence.character}
        and stripped.startswith(fence.character * fence.length)
    )


def normalize_text(text: str, *, source: str) -> str:
    lines = text.splitlines(keepends=True)
    output: list[str] = []
    code_fence: Fence | None = None
    legacy_close: str | None = None
    legacy_indent = ""
    legacy_line = 0

    for number, line in enumerate(lines, start=1):
        raw, newline = split_line(line)
        stripped = raw.strip()

        if legacy_close is not None:
            if stripped == legacy_close:
                output.append(f"{legacy_indent}```{newline}")
                legacy_close = None
                legacy_indent = ""
                legacy_line = 0
            else:
                output.append(line)
            continue

        if code_fence is not None:
            output.append(line)
            if is_fence_close(raw, code_fence):
                code_fence = None
            continue

        fence_data = fence_from_line(raw)
        if fence_data is not None:
            code_fence = fence_data[0]
            output.append(line)
            continue

        dollar = SINGLE_DOLLAR_RE.match(raw)
        if dollar:
            indent = dollar.group("indent")
            body = dollar.group("body").strip()
            output.extend(
                [
                    f"{indent}```math{newline}",
                    f"{indent}{body}{newline}",
                    f"{indent}```{newline}",
                ]
            )
            continue

        square = SINGLE_SQUARE_RE.match(raw)
        if square:
            indent = square.group("indent")
            body = square.group("body").strip()
            output.extend(
                [
                    f"{indent}```math{newline}",
                    f"{indent}{body}{newline}",
                    f"{indent}```{newline}",
                ]
            )
            continue

        if stripped == "$$":
            legacy_indent = raw[: len(raw) - len(raw.lstrip())]
            legacy_close = "$$"
            legacy_line = number
            output.append(f"{legacy_indent}```math{newline}")
            continue

        if stripped == r"\[":
            legacy_indent = raw[: len(raw) - len(raw.lstrip())]
            legacy_close = r"\]"
            legacy_line = number
            output.append(f"{legacy_indent}```math{newline}")
            continue

        output.append(line)

    if legacy_close is not None:
        raise ValueError(
            f"{source}:{legacy_line}: unclosed display equation; expected {legacy_close!r}"
        )
    if code_fence is not None:
        raise ValueError(f"{source}: unclosed fenced block")
    return "".join(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="rewrite files in place")
    mode.add_argument("--check", action="store_true", help="fail if normalization is needed")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    changed: list[Path] = []
    errors: list[str] = []
    root = args.root.resolve()
    files = markdown_files(root)

    for path in files:
        original = path.read_text(encoding="utf-8")
        try:
            normalized = normalize_text(original, source=str(path.relative_to(root)))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if normalized != original:
            changed.append(path)
            if args.write:
                path.write_text(normalized, encoding="utf-8")

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 2

    if args.check and changed:
        print("Display equations must use fenced `math` blocks:", file=sys.stderr)
        for path in changed:
            print(f"  - {path.relative_to(root)}", file=sys.stderr)
        print("Run: python scripts/normalize_math.py --write", file=sys.stderr)
        return 1

    action = "normalized" if args.write else "checked"
    print(f"{action} {len(files)} Markdown files; changed {len(changed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
