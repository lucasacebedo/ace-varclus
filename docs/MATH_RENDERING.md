# Mathematical rendering

The repository uses one source convention for display mathematics: fenced `math` blocks.

````markdown
```math
M_{\mathrm{explicit}}
=
\max\left(1,\mathrm{max\_categories}-1\right)
```
````

This is deliberate:

1. GitHub renders fenced `math` blocks natively as mathematical notation.
2. MkDocs sends the same blocks through PyMdown Arithmatex.
3. MathJax renders the resulting TeX in the generated documentation site.
4. The CI pipeline verifies that every source display equation produces one Arithmatex display block.

Inline expressions continue to use ordinary inline delimiters, for example `$R^2_{\mathrm{own}}$`.

## Rendering stack

The documentation build is constrained to compatible major versions:

- MkDocs 1.x;
- Material for MkDocs 9.8.2 or newer within major version 9;
- PyMdown Extensions 13.1.2 or newer within major version 13;
- MathJax 4.1.3, pinned in `mkdocs.yml`.

The MathJax runtime is pinned rather than referenced as an unversioned major so documentation rendering does not change unexpectedly between builds.

## Source rules

### Display equations

Use:

````markdown
```math
F_j=(1-w)S_j+wP_j
```
````

Do not use raw display delimiters in normal documentation text:

```text
$$
F_j=(1-w)S_j+wP_j
$$
```

or:

```text
\[
F_j=(1-w)S_j+wP_j
\]
```

Literal examples such as the two blocks above are permitted because they are contained inside ordinary code fences.

### Inline equations

Use inline TeX when the expression belongs naturally inside a sentence:

```markdown
The selected weight is $w\in[0,1]$.
```

### Identifiers that are code parameters

Code-like identifiers must be written in roman type and underscores must be escaped:

````markdown
```math
B_{\max}=\mathrm{max\_bins}
```
````

Use `\mathrm{...}` for code-like identifiers and named functions that need roman text. Do **not** use `\operatorname{...}`: GitHub's math renderer rejects that macro in repository Markdown.

### Multi-line derivations

Use a TeX alignment environment inside a `math` fence:

````markdown
```math
\begin{aligned}
S_j &= \frac{1}{1+\mathrm{RSRatio}_j},\\
F_j &= (1-w)S_j+wP_j.
\end{aligned}
```
````

## GitHub portability

The source notation must render in both GitHub Markdown and the MkDocs site. GitHub applies a stricter TeX safety policy than the local MathJax site.

Known forbidden source macro:

- `\\operatorname{...}`

Use a portable roman-name form instead:

````markdown
```math
B_h=\\min\\left(u,\\max\\left(4,\\min\\left(20,\\mathrm{round}(\\log_2(\\max(n_f,2)))\\right)\\right)\\right)
```
````

Likewise, use `\\mathrm{clip}`, `\\mathrm{Var}`, `\\mathrm{sd}`, and `\\mathrm{finfo}` instead of wrapping those names in `\\operatorname`.

CI scans real inline/display mathematics and rejects forbidden GitHub macros before the documentation is merged.

## Browser behavior

MathJax is configured to process only Arithmatex containers. On Material for MkDocs page updates, the renderer:

1. clears previous typesetting state with the public MathJax API;
2. resets TeX state;
3. re-typesets the current document asynchronously.

Long display equations are placed in a horizontally scrollable container on narrow screens and revert to overflow-free output for printing.

## Validation

After editing documentation, run:

```bash
python scripts/normalize_math.py --check
python scripts/check_docs_links.py
mkdocs build --strict
python scripts/check_rendered_math.py site --docs-dir docs
```

`scripts/normalize_math.py` scans all repository Markdown sources, excluding generated and virtual-environment directories. It fails if normal documentation text contains legacy display delimiters and can rewrite them with:

```bash
python scripts/normalize_math.py --write
```

`scripts/check_rendered_math.py` performs a source-to-output parity check. It counts every real fenced `math` block while ignoring literal examples nested inside larger code fences, then verifies that the generated site contains exactly the same number of display Arithmatex containers. It also checks the representative categorical-cap formula, rejects syntax-highlighted `language-math` output, and confirms that the local MathJax configuration, stylesheet, and pinned MathJax 4 runtime are linked.

`scripts/check_docs_links.py` checks all repository-local Markdown links without making network requests.

A documentation pull request is not considered valid unless all four commands pass.
