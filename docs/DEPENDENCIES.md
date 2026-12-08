# Dependency baseline

Verified on **2026-12-08**. This page records the stable dependency and toolchain baseline used by `varclus-ace 0.4.0a5`.

Prerelease versions are deliberately excluded from the baseline. In particular, scikit-learn 1.10.0rc1 and MkDocs 2.0 development releases are not selected.

## Python runtime

| Component | Baseline |
|---|---:|
| Supported CPython | 3.12–3.15 |
| Current CPython stable used for latest-version validation | 3.15.2 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| Joblib | 1.6.0 |

The minimum Python version is 3.12 because the December 2026 stable NumPy/SciPy baseline requires Python 3.12 or newer.

## Python development and documentation

| Component | Baseline |
|---|---:|
| maturin | 1.16.0 |
| pytest | 9.2.0 |
| pytest-cov | 7.1.0 |
| Ruff | 0.17.6 |
| mypy | 2.4.1 |
| build | 1.6.1 |
| psutil | 7.2.2 |
| MkDocs | 1.6.1 |
| Material for MkDocs | 9.8.2 |
| PyMdown Extensions | 13.1.2 |
| MathJax | 4.1.3 |

Material for MkDocs 9.8.2 is the current stable release in this baseline. Its announced end-of-life in 2027 should be handled as a separate documented migration rather than silently switching documentation engines.

## Rust and native backend

| Component | Baseline |
|---|---:|
| Development Rust toolchain | 1.100.1 |
| Native crate MSRV | 1.87 |
| Rust edition | 2024 |
| PyO3 | 0.30.1 |
| rust-numpy | 0.30.0 |
| wgpu | 31.0.1 |
| Rayon | 1.12.0 |
| bytemuck | 1.25.2 |
| pollster | 1.0.1 |

The MSRV remains 1.87 because it is a compatibility floor, not the development toolchain version. Current development and CI use Rust 1.100.1. The root `rust-toolchain.toml` pins the compiler with the minimal profile and deliberately does not auto-install development-only components; CI installs Clippy/rustfmt explicitly only in the Rust lint job. The GitHub Action itself is pinned to an immutable commit and receives `toolchain: 1.100.1` (or `1.87.0` for the MSRV job) explicitly.

## GitHub Actions

| Action | Pinned release |
|---|---:|
| actions/checkout | 7.0.1 |
| actions/setup-python | 7.1.0 |
| actions/upload-artifact | 7.0.2 |
| PyO3/maturin-action | 1.51.0 |
| dtolnay/rust-toolchain action | `df2a88e9fe4098bad09cb42c3dec7187f15861fc` (pinned action SHA; explicit toolchain inputs) |

CI covers Python 3.12, 3.13, 3.14, and 3.15 on Ubuntu, macOS, and Windows. The wheel workflow builds all four Python versions on all three operating-system families. CI also compiles the crate against the declared Rust 1.87 MSRV and smoke-builds/installs a Python 3.15 wheel.

## Keeping the baseline current

Dependabot checks pip, Cargo, and GitHub Actions weekly. Dependency PRs still require the complete automated validation matrix before merge. Stable releases are preferred; prereleases require an explicit engineering decision and documentation update.
