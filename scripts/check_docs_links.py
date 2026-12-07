#!/usr/bin/env python3
"""Check repository-local Markdown links without performing network requests."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from normalize_math import Fence, fence_from_line, is_fence_close, markdown_files

INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
REFERENCE_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", flags=re.MULTILINE)
SCHEMES = {"http", "https", "mailto", "tel", "data"}


def strip_fenced_blocks(text: str) -> str:
    output: list[str] = []
    active: Fence | None = None
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\r\n")
        if active is not None:
            if is_fence_close(raw, active):
                active = None
            output.append("\n")
            continue
        fence_data = fence_from_line(raw)
        if fence_data is not None:
            active = fence_data[0]
            output.append("\n")
            continue
        output.append(line)
    return "".join(output)


def normalize_target(raw: str) -> str:
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")]
    elif " " in target:
        target = target.split(None, 1)[0]
    return target.strip()


def check_target(source: Path, target: str, root: Path) -> str | None:
    target = normalize_target(target)
    if not target or target.startswith("#"):
        return None

    parsed = urlsplit(target)
    if parsed.scheme.lower() in SCHEMES or parsed.netloc:
        return None

    path_text = unquote(parsed.path)
    if not path_text:
        return None

    candidate = (source.parent / path_text).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return f"{source.relative_to(root)}: link escapes repository: {target}"

    if candidate.exists():
        return None
    if candidate.suffix == "" and candidate.with_suffix(".md").exists():
        return None

    return f"{source.relative_to(root)}: missing local target: {target}"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    errors: list[str] = []
    files = markdown_files(root)

    for path in files:
        text = strip_fenced_blocks(path.read_text(encoding="utf-8"))
        targets = [match.group(1) for match in INLINE_LINK_RE.finditer(text)]
        targets.extend(match.group(1) for match in REFERENCE_LINK_RE.finditer(text))
        for target in targets:
            error = check_target(path, target, root)
            if error is not None:
                errors.append(error)

    if errors:
        print("local Markdown link check failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"validated local links in {len(files)} Markdown files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
