# Contributing

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
pytest -q
ruff check src tests examples
```

Changes to supervised encoding must include leakage tests. Performance changes must report end-to-end time, memory, selected-feature agreement, and downstream validation quality. Do not compare only isolated kernels.
