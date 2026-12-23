"""NumPy dense matrix backend."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .base import Matrix


class NumpyMatrix(Matrix):
    """Dense NumPy matrix wrapper suitable for small systems and testing."""

    def __init__(self, mat: np.ndarray) -> None:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
        self._mat = arr

    @property
    def shape(self) -> Tuple[int, int]:
        return self._mat.shape

    def toarray(self) -> np.ndarray:
        return self._mat.copy()

    def matvec(self, x: np.ndarray) -> np.ndarray:
        return self._mat @ np.asarray(x, dtype=np.float64)

    def submatrix(self, rows: np.ndarray, cols: np.ndarray) -> "NumpyMatrix":
        return NumpyMatrix(self._mat[np.ix_(rows, cols)])

    def solve(
        self,
        rhs: np.ndarray,
        *,
        solver: str = "direct",
        atol: float = 1e-10,
        rtol: float = 1e-10,
        maxiter: Optional[int] = None,
        x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=np.float64)
        if self._mat.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        if solver in ("direct", "solve"):
            return np.linalg.solve(self._mat, rhs)
        if solver == "lstsq":
            sol, *_ = np.linalg.lstsq(self._mat, rhs, rcond=None)
            return sol
        raise ValueError(f"Unknown NumPy solver: {solver!r}")

    def __add__(self, other: Matrix) -> "NumpyMatrix":
        return NumpyMatrix(self._mat + other.toarray())

    def __mul__(self, scalar: float) -> "NumpyMatrix":
        return NumpyMatrix(self._mat * float(scalar))
