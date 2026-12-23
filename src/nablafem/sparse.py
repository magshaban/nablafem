"""Lightweight sparse vector/matrix accumulation utilities for FEM assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import scipy.sparse as sp


@dataclass
class SparseMatrixCOO:
    """COO accumulator for 2D finite element assembly."""

    shape: Tuple[int, int]
    _rows: list[np.ndarray]
    _cols: list[np.ndarray]
    _vals: list[np.ndarray]

    def __init__(self, shape: Tuple[int, int]) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self._rows = []
        self._cols = []
        self._vals = []

    def add_block(self, row_idx: np.ndarray, col_idx: np.ndarray, block: np.ndarray) -> None:
        """Scatter-add dense local block (len(row_idx), len(col_idx)) into COO storage."""
        if block.size == 0:
            return
        nr, nc = len(row_idx), len(col_idx)
        r = np.broadcast_to(row_idx[:, None], (nr, nc)).ravel()
        c = np.broadcast_to(col_idx[None, :], (nr, nc)).ravel()
        v = block.ravel()
        mask = v != 0.0
        if np.any(mask):
            self._rows.append(r[mask])
            self._cols.append(c[mask])
            self._vals.append(v[mask])

    def to_scipy_csr(self) -> sp.csr_matrix:
        if not self._vals:
            return sp.csr_matrix(self.shape, dtype=np.float64)
        rows = np.concatenate(self._rows)
        cols = np.concatenate(self._cols)
        vals = np.concatenate(self._vals)
        mat = sp.coo_matrix((vals, (rows, cols)), shape=self.shape, dtype=np.float64)
        return mat.tocsr()

    def to_dense(self) -> np.ndarray:
        return self.to_scipy_csr().toarray()


def add_vector_block(target: np.ndarray, idx: np.ndarray, block: np.ndarray) -> None:
    """Scatter-add a local vector block into global dense 1D array `target`."""
    if block.size == 0:
        return
    np.add.at(target, idx, block)


def from_dense(arr: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(arr, dtype=np.float64)


def concat_sparse_blocks(blocks: Sequence[Sequence[sp.spmatrix | None]]) -> sp.csr_matrix:
    return sp.bmat(blocks, format="csr")
