"""Internal state shared by mixed-data preprocessing modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import numpy as np

_MISSING = "__ACE_MISSING__"
_RARE = "__ACE_RARE__"
_EPS = np.finfo(np.float64).eps

@dataclass
class _FeatureState:
    name: str
    kind: Literal['numerical', 'categorical', 'datetime']
    mode: str
    n_bins: int
    output_names: tuple[str, ...]
    quality: float
    smoothing: float
    edges: np.ndarray | None = None
    category_to_bin: dict[str, int] | None = None
    full_encoding: np.ndarray | None = None
    unknown_encoding: np.ndarray | None = None
    median: float | None = None
    scale: float | None = None
    add_missing_indicator: bool = False
    missing_bin_index: int | None = None
    diagnostics: dict[str, Any] | None = None
