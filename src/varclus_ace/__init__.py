"""Public API for varclus-ace."""

from ._backend import gpu_info, native_available, native_version
from .preprocessing import MixedDataEncoder
from .selector import VarClusACE

__all__ = [
    "MixedDataEncoder",
    "VarClusACE",
    "gpu_info",
    "native_available",
    "native_version",
]
__version__ = "0.4.0a3"
