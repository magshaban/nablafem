"""Pluggable matrix backend registry."""

from __future__ import annotations

from typing import Union

import numpy as np
import scipy.sparse as sp

from .base import Matrix
from .numpy_backend import NumpyMatrix
from .scipy_backend import ScipyMatrix

_DEFAULT_BACKEND = "scipy"


def set_backend(name: str) -> None:
    """Set default matrix backend ('scipy' or 'numpy')."""
    global _DEFAULT_BACKEND
    if name not in ("scipy", "numpy", "auto"):
        raise ValueError(f"Unknown matrix backend: {name!r}")
    _DEFAULT_BACKEND = "scipy" if name == "auto" else name


def get_backend() -> str:
    return _DEFAULT_BACKEND


def from_scipy(mat: sp.spmatrix, backend: str | None = None) -> Matrix:
    be = _DEFAULT_BACKEND if backend is None else backend
    if be in ("scipy", "auto"):
        return ScipyMatrix(mat)
    if be == "numpy":
        return NumpyMatrix(mat.toarray())
    raise ValueError(f"Unknown matrix backend: {be!r}")


def from_array(mat: Union[np.ndarray, sp.spmatrix], backend: str | None = None) -> Matrix:
    be = _DEFAULT_BACKEND if backend is None else backend
    if sp.issparse(mat):
        return from_scipy(mat, backend=be)
    if be in ("scipy", "auto"):
        return ScipyMatrix(sp.csr_matrix(mat, dtype=np.float64))
    if be == "numpy":
        return NumpyMatrix(mat)
    raise ValueError(f"Unknown matrix backend: {be!r}")


__all__ = ["Matrix", "ScipyMatrix", "NumpyMatrix", "set_backend", "get_backend", "from_scipy", "from_array"]
