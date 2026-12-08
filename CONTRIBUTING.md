# Contributing

## Development environment

The supported Python baseline is 3.12–3.15. This aligns the package with the December 2026 stable NumPy/SciPy stack. The repository development toolchain uses Rust 1.100.1 while `rust/Cargo.toml` keeps MSRV 1.87 for the native crate.

```bash
git clone https://github.com/lucasacebedo/ace-varclus.git
cd ace-varclus
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the development dependencies:

```bash
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

To build the documentation, use Python 3.12 or newer and install:

```bash
python -m pip install -e ".[docs]"
```

## Required checks

For Python changes:

```bash
pytest -q
python -m compileall -q src tests examples
ruff check src tests examples benchmarks
```

For Rust changes, install the development-only components once for the pinned toolchain:

```bash
rustup component add clippy rustfmt --toolchain 1.100.1
cargo fmt --manifest-path rust/Cargo.toml --all
cargo check --manifest-path rust/Cargo.toml --all-targets
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
```

For documentation changes:

```bash
python scripts/normalize_math.py --check
python scripts/check_docs_links.py
mkdocs build --strict
python scripts/check_rendered_math.py site --docs-dir docs
```

The documentation checks are intentionally stricter than a successful Markdown build. They verify local links, mathematical source conventions, one-to-one display-equation rendering, and the pinned MathJax runtime.

## Numerical changes

A pull request changing preprocessing, clustering, or selection mathematics must include:

- the exact formula or algorithmic change;
- motivation and expected effect;
- tests covering ordinary and adversarial cases;
- comparison against current reference outputs;
- any changed automatic threshold;
- impact on determinism, leakage, performance, and diagnostics;
- documentation updates in `MATHEMATICAL_SPECIFICATION.md` and the relevant focused page.

Do not change a formula only in documentation or only in code.

## Performance changes

Performance claims require:

- reproducible benchmark command;
- raw JSON output;
- hardware, OS, Python, NumPy, and BLAS metadata;
- warm-up/repetition method;
- actual resolved automatic policies;
- peak memory;
- numerical and selection parity;
- downstream predictive checks when approximation changes.

## Public API changes

- constructor arguments must remain cloneable;
- learned attributes end in `_`;
- new behavior should default to `"auto"` only when safe and documented;
- deprecations should warn before removal once the project reaches beta;
- support masks remain defined over original features;
- output feature names must match returned columns.

## Documentation style

- describe implemented behavior, not intended behavior;
- mark roadmap capabilities explicitly;
- include exact default thresholds;
- use original-feature, encoded-column, and clustering-representation terminology consistently;
- keep formulas synchronized with code;
- label synthetic examples as illustrative;
- do not convert historical benchmark results into universal claims;
- write display equations with fenced `math` blocks;
- escape underscores in code-style identifiers used inside TeX, e.g. `\mathrm{max\_categories}`;
- do not use raw `$$ ... $$` or standalone `\[ ... \]` display delimiters outside literal examples.
