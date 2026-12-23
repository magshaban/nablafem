"""SciPy sparse CSR matrix backend."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .base import Matrix


class ScipyMatrix(Matrix):
    """Sparse CSR matrix wrapper backed by scipy.sparse and scipy.sparse.linalg."""

    def __init__(self, mat: sp.spmatrix) -> None:
        self._mat: sp.csr_matrix = mat.tocsr().astype(np.float64, copy=False)

    @property
    def shape(self) -> Tuple[int, int]:
        return self._mat.shape

    @property
    def nnz(self) -> int:
        return int(self._mat.nnz)

    @property
    def scipy(self) -> sp.csr_matrix:
        return self._mat

    def toarray(self) -> np.ndarray:
        return self._mat.toarray()

    def matvec(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._mat @ x, dtype=np.float64)

    def submatrix(self, rows: np.ndarray, cols: np.ndarray) -> "ScipyMatrix":
        return ScipyMatrix(self._mat[rows, :][:, cols])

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
        n = self._mat.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if solver == "direct":
            sol = spla.spsolve(self._mat.tocsc(), rhs)
            return np.atleast_1d(np.asarray(sol, dtype=np.float64))
        if solver == "cg":
            diag = self._mat.diagonal()
            inv_diag = np.where(np.abs(diag) > 1e-14, 1.0 / diag, 1.0)
            M = sp.diags(inv_diag, format="csr")
            sol, info = spla.cg(self._mat, rhs, x0=x0, rtol=rtol, atol=atol, maxiter=maxiter, M=M)
            if info != 0:
                raise RuntimeError(f"CG solver failed to converge (info={info})")
            return np.asarray(sol, dtype=np.float64)
        if solver == "gmres":
            diag = self._mat.diagonal()
            inv_diag = np.where(np.abs(diag) > 1e-14, 1.0 / diag, 1.0)
            M = sp.diags(inv_diag, format="csr")
            sol, info = spla.gmres(self._mat, rhs, x0=x0, rtol=rtol, atol=atol, maxiter=maxiter, M=M)
            if info != 0:
                raise RuntimeError(f"GMRES solver failed to converge (info={info})")
            return np.asarray(sol, dtype=np.float64)
        raise ValueError(f"Unknown SciPy solver: {solver!r}")

    def __add__(self, other: Matrix) -> "ScipyMatrix":
        if isinstance(other, ScipyMatrix):
            return ScipyMatrix(self._mat + other._mat)
        return ScipyMatrix(self._mat + sp.csr_matrix(other.toarray()))

    def __mul__(self, scalar: float) -> "ScipyMatrix":
        return ScipyMatrix(self._mat * float(scalar))
