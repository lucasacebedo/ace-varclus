#!/usr/bin/env python3
"""Validate the mathematical structure emitted by the MkDocs build."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ARITHMATEX_BLOCK_RE = re.compile(
    r'<div\b[^>]*class="[^"]*\barithmatex\b[^"]*"[^>]*>(.*?)</div>',
    flags=re.DOTALL,
)
CODE_BLOCK_RE = re.compile(r"<pre><code\b[^>]*>(.*?)</code></pre>", flags=re.DOTALL)
FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
TARGET_FORMULA = r"M_{\mathrm{explicit}}"
EXPECTED_MATHJAX = "mathjax@3.2.2/es5/tex-mml-chtml.js"
FORBIDDEN_GITHUB_MACROS = (r"\\operatorname",)
INLINE_MATH_RE = re.compile(r"(?<!\\)\\$(?!\\$)(.+?)(?<!\\)\\$", flags=re.DOTALL)


def fail(message: str) -> None:
    print(f"math-rendering check failed: {message}", file=sys.stderr)


def count_display_math_sources(docs_dir: Path) -> int:
    """Count real fenced math blocks, ignoring examples inside larger fences."""

    total = 0
    for path in sorted(docs_dir.rglob("*.md")):
        active: tuple[str, int] | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            match = FENCE_RE.match(line)
            if active is not None:
                marker, length = active
                stripped = line.strip()
                if (
                    len(stripped) >= length
                    and stripped.startswith(marker * length)
                    and set(stripped) == {marker}
                ):
                    active = None
                continue

            if match is None:
                continue

            marker = match.group("marker")
            info = match.group("info").strip()
            if info == "math":
                total += 1
            active = (marker[0], len(marker))

    return total


def find_forbidden_source_macros(docs_dir: Path) -> list[str]:
    """Find GitHub-incompatible TeX macros in real math, ignoring literal code examples."""

    violations: list[str] = []
    for path in sorted(docs_dir.rglob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        active: tuple[str, int, str] | None = None

        for number, line in enumerate(lines, start=1):
            match = FENCE_RE.match(line)

            if active is not None:
                marker, length, info = active
                stripped = line.strip()
                if (
                    len(stripped) >= length
                    and stripped.startswith(marker * length)
                    and set(stripped) == {marker}
                ):
                    active = None
                    continue

                if info == "math":
                    for macro in FORBIDDEN_GITHUB_MACROS:
                        if macro in line:
                            violations.append(
                                f"{path}:{number}: forbidden GitHub math macro {macro}"
                            )
                continue

            if match is not None:
                marker = match.group("marker")
                active = (marker[0], len(marker), match.group("info").strip())
                continue

            for expression in INLINE_MATH_RE.findall(line):
                for macro in FORBIDDEN_GITHUB_MACROS:
                    if macro in expression:
                        violations.append(
                            f"{path}:{number}: forbidden GitHub math macro {macro}"
                        )

    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("site_dir", nargs="?", type=Path, default=Path("site"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    pages = sorted(args.site_dir.rglob("*.html"))
    if not pages:
        fail(f"no HTML pages found below {args.site_dir}")
        return 2
    if not args.docs_dir.is_dir():
        fail(f"documentation directory not found: {args.docs_dir}")
        return 2

    html_documents = [page.read_text(encoding="utf-8") for page in pages]
    combined = "\n".join(html_documents)
    rendered_blocks = [
        block
        for document in html_documents
        for block in ARITHMATEX_BLOCK_RE.findall(document)
    ]
    source_blocks = count_display_math_sources(args.docs_dir)
    forbidden_source_macros = find_forbidden_source_macros(args.docs_dir)

    errors: list[str] = []
    errors.extend(forbidden_source_macros)
    if source_blocks == 0:
        errors.append("no fenced math blocks found in documentation sources")
    if len(rendered_blocks) != source_blocks:
        errors.append(
            "display-math count mismatch: "
            f"{source_blocks} source fences vs {len(rendered_blocks)} rendered Arithmatex blocks"
        )
    if not any(TARGET_FORMULA in block for block in rendered_blocks):
        errors.append("the categorical-cap formula is not inside an Arithmatex block")
    if any(TARGET_FORMULA in block for block in CODE_BLOCK_RE.findall(combined)):
        errors.append("the categorical-cap formula is still emitted as a code block")
    if re.search(r'class="[^"]*language-math[^"]*"', combined):
        errors.append("a fenced math block was emitted as syntax-highlighted code")
    if "javascripts/mathjax.js" not in combined:
        errors.append("the MathJax configuration asset is not linked")
    if "stylesheets/math.css" not in combined:
        errors.append("the responsive math stylesheet is not linked")
    if EXPECTED_MATHJAX not in combined:
        errors.append(f"the pinned MathJax runtime is not linked: {EXPECTED_MATHJAX}")

    if errors:
        for error in errors:
            fail(error)
        return 1

    print(
        f"validated {len(pages)} HTML pages, {len(rendered_blocks)} "
        "display-math containers with one-to-one source parity, and GitHub-portable TeX"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
