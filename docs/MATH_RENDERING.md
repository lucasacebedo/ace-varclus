# Mathematical rendering

The documentation uses a single portable convention for display equations: fenced `math` blocks.

````markdown
```math
M_{\mathrm{explicit}}
=\max\left(1,\mathrm{max\_categories}-1\right)
```
````

This syntax has two advantages:

1. GitHub renders it as mathematical notation instead of a generic code block.
2. MkDocs passes it through the Arithmatex SuperFences formatter and MathJax renders the resulting LaTeX.

Inline expressions continue to use ordinary delimiters, for example `$R^2_{\mathrm{own}}$`.

## Supported notation

The renderer supports standard MathJax TeX, including:

- fractions, sums, products and limits;
- matrices and aligned equations;
- `cases`, `aligned` and `array` environments;
- `\operatorname`, `\mathrm`, `\text` and `\mathbf`;
- subscripts, superscripts and Greek symbols.

For identifiers that represent code parameters, prefer roman text inside mathematics:

````markdown
```math
B_{\max}=\mathrm{max\_bins}
```
````

For multi-line derivations, use an alignment environment inside the math fence:

````markdown
```math
\begin{aligned}
S_j &= \frac{1}{1+\mathrm{RSRatio}_j},\\
F_j &= (1-w)S_j+wP_j.
\end{aligned}
```
````

## Validation

Run the normalizer after editing equations:

```bash
python scripts/normalize_math.py --write
```

CI performs three checks:

```bash
python scripts/normalize_math.py --check
mkdocs build --strict
python scripts/check_rendered_math.py site
```

The first check prevents legacy display delimiters outside literal examples. The final check inspects the generated HTML and verifies that equations are emitted as Arithmatex containers, that the representative categorical-cap formula is not inside a code block, and that the MathJax and responsive-style assets are linked.
