#!/usr/bin/env python3
"""Validate the mathematical structure emitted by the MkDocs build."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ARITHMATEX_BLOCK_RE = re.compile(
    r'<(?:div|span)\b[^>]*class="[^"]*\barithmatex\b[^"]*"[^>]*>(.*?)</(?:div|span)>',
    flags=re.DOTALL,
)
CODE_BLOCK_RE = re.compile(r"<pre><code\b[^>]*>(.*?)</code></pre>", flags=re.DOTALL)
TARGET_FORMULA = r"M_{\mathrm{explicit}}"


def fail(message: str) -> None:
    print(f"math-rendering check failed: {message}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("site_dir", nargs="?", type=Path, default=Path("site"))
    args = parser.parse_args()

    pages = sorted(args.site_dir.rglob("*.html"))
    if not pages:
        fail(f"no HTML pages found below {args.site_dir}")
        return 2

    html_documents = [page.read_text(encoding="utf-8") for page in pages]
    combined = "\n".join(html_documents)
    math_blocks = [
        block
        for document in html_documents
        for block in ARITHMATEX_BLOCK_RE.findall(document)
    ]

    errors: list[str] = []
    if len(math_blocks) < 10:
        errors.append(f"expected at least 10 Arithmatex blocks, found {len(math_blocks)}")
    if not any(TARGET_FORMULA in block for block in math_blocks):
        errors.append("the categorical-cap formula is not inside an Arithmatex block")
    if any(TARGET_FORMULA in block for block in CODE_BLOCK_RE.findall(combined)):
        errors.append("the categorical-cap formula is still emitted as a code block")
    if re.search(r'class="[^"]*language-math[^"]*"', combined):
        errors.append("a fenced math block was emitted as syntax-highlighted code")
    if "javascripts/mathjax.js" not in combined:
        errors.append("the MathJax configuration asset is not linked")
    if "stylesheets/math.css" not in combined:
        errors.append("the responsive math stylesheet is not linked")
    if "tex-mml-chtml.js" not in combined:
        errors.append("the MathJax runtime is not linked")

    if errors:
        for error in errors:
            fail(error)
        return 1

    print(
        f"validated {len(pages)} HTML pages and {len(math_blocks)} mathematical containers"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
