"""Visualization and mesh export utilities (VTK/VTU XML for ParaView, CSV)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Union
from xml.sax.saxutils import escape

import numpy as np

from .function import TensorExpr, ensure_expr
from .sample import Sample
from .topology import RectilinearTopology, Topology, UnstructuredTopology


def _format_array(arr: np.ndarray) -> str:
    return " ".join(f"{float(v):.8g}" for v in arr.ravel())


def _pad_to_3d(coords: np.ndarray) -> np.ndarray:
    n, d = coords.shape
    if d == 3:
        return coords
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, :d] = coords
    return out


def to_vtu(
    filename: Union[str, Path],
    topology: Topology,
    point_data: Optional[Mapping[str, Union[np.ndarray, TensorExpr]]] = None,
    *,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    cell_data: Optional[Mapping[str, np.ndarray]] = None,
) -> Path:
    """Write a mesh and optional nodal/cell fields to an ASCII VTK UnstructuredGrid (.vtu) file.

    Supports both RectilinearTopology and UnstructuredTopology directly.
    """
    path = Path(filename)
    if isinstance(topology, RectilinearTopology):
        coords, cells, vtk_type = topology.vertices_and_cells()
        types = np.full(len(cells), vtk_type, dtype=np.int32)
        cell_list = [np.asarray(c, dtype=np.int64) for c in cells]
    elif isinstance(topology, UnstructuredTopology):
        coords, cells, types_list = topology.vertices_and_cells()
        types = np.asarray(types_list, dtype=np.int32)
        cell_list = [np.asarray(c, dtype=np.int64) for c in cells]
    else:
        raise TypeError(f"VTU export not supported for {type(topology).__name__}")

    pts_3d = _pad_to_3d(coords)
    n_points = pts_3d.shape[0]
    n_cells = len(cell_list)
    conn = np.concatenate(cell_list) if n_cells else np.empty(0, dtype=np.int64)
    offsets = np.cumsum([len(c) for c in cell_list], dtype=np.int64) if n_cells else np.empty(0, dtype=np.int64)

    # Evaluate any symbolic TensorExpr point_data on vertex nodes
    evaluated_pt_data: Dict[str, np.ndarray] = {}
    if point_data:
        for name, val in point_data.items():
            if isinstance(val, TensorExpr):
                arr = _eval_expr_at_vertices(topology, val, n_points, arguments=arguments)
                evaluated_pt_data[name] = arr
            else:
                arr = np.asarray(val, dtype=np.float64)
                if arr.shape[0] != n_points:
                    raise ValueError(f"point_data {name!r} first dim {arr.shape[0]} != n_points {n_points}")
                evaluated_pt_data[name] = arr

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        '  <UnstructuredGrid>',
        f'    <Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">',
    ]

    # PointData
    if evaluated_pt_data:
        lines.append('      <PointData>')
        for name, arr in evaluated_pt_data.items():
            if arr.ndim == 1:
                ncomp = 1
                data_arr = arr
            elif arr.ndim == 2:
                if arr.shape[1] == 2:
                    # Pad 2D vectors to 3D for ParaView
                    data_arr = _pad_to_3d(arr)
                    ncomp = 3
                else:
                    data_arr = arr
                    ncomp = arr.shape[1]
            else:
                data_arr = arr.reshape(n_points, -1)
                ncomp = data_arr.shape[1]
            lines.append(
                f'        <DataArray type="Float64" Name="{escape(name)}" '
                f'NumberOfComponents="{ncomp}" format="ascii">'
            )
            lines.append("          " + _format_array(data_arr))
            lines.append("        </DataArray>")
        lines.append('      </PointData>')

    # CellData
    if cell_data:
        lines.append('      <CellData>')
        for name, arr in cell_data.items():
            a = np.asarray(arr, dtype=np.float64)
            ncomp = 1 if a.ndim == 1 else a.shape[1]
            lines.append(
                f'        <DataArray type="Float64" Name="{escape(name)}" '
                f'NumberOfComponents="{ncomp}" format="ascii">'
            )
            lines.append("          " + _format_array(a))
            lines.append("        </DataArray>")
        lines.append('      </CellData>')

    # Points
    lines.extend([
        '      <Points>',
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        "          " + _format_array(pts_3d),
        '        </DataArray>',
        '      </Points>',
        '      <Cells>',
        '        <DataArray type="Int64" Name="connectivity" format="ascii">',
        "          " + " ".join(str(int(v)) for v in conn),
        '        </DataArray>',
        '        <DataArray type="Int64" Name="offsets" format="ascii">',
        "          " + " ".join(str(int(v)) for v in offsets),
        '        </DataArray>',
        '        <DataArray type="Int32" Name="types" format="ascii">',
        "          " + " ".join(str(int(v)) for v in types),
        '        </DataArray>',
        '      </Cells>',
        '    </Piece>',
        '  </UnstructuredGrid>',
        '</VTKFile>',
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _eval_expr_at_vertices(
    topology: Topology,
    expr: TensorExpr,
    n_points: int,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
) -> np.ndarray:
    """Average a symbolic expression at every corner vertex of the mesh."""
    from .function import EvalContext

    if isinstance(topology, RectilinearTopology):
        _, cells, _ = topology.vertices_and_cells()
        cell_list = [np.asarray(c, dtype=np.int64) for c in cells]
    elif isinstance(topology, UnstructuredTopology):
        _, cells, _ = topology.vertices_and_cells()
        cell_list = [np.asarray(c, dtype=np.int64) for c in cells]
    else:
        raise TypeError("Unsupported topology")

    out = np.zeros((n_points,) + expr.shape, dtype=np.float64)
    counts = np.zeros(n_points, dtype=np.float64)
    args = dict(arguments or {})
    for e in range(topology.nelems):
        ref = topology.element_ref(e)
        verts = ref.vertices
        ctx = EvalContext(topology, e, verts, arguments=args)
        vals = expr.eval_dense(ctx)
        v_ids = cell_list[e]
        for loc_i, gid in enumerate(v_ids):
            out[gid] += vals[loc_i]
            counts[gid] += 1.0
    counts = np.where(counts > 0.0, counts, 1.0)
    return out / counts.reshape((-1,) + (1,) * expr.ndim)


def save_csv(
    filename: Union[str, Path],
    columns: Mapping[str, np.ndarray],
) -> Path:
    """Save 1D arrays of equal length as a CSV file."""
    path = Path(filename)
    names = list(columns.keys())
    arrays = [np.asarray(columns[n]).ravel() for n in names]
    n_rows = len(arrays[0])
    if any(len(a) != n_rows for a in arrays):
        raise ValueError("All columns must have equal length")
    lines = [",".join(names)]
    for i in range(n_rows):
        lines.append(",".join(f"{float(a[i]):.10g}" for a in arrays))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
