"""Lightweight matplotlib-based visualization for nablafem meshes and fields."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.collections import LineCollection
    from matplotlib.tri import Triangulation
except ImportError:  # pragma: no cover
    plt = None  # type: ignore
    Axes = Any  # type: ignore
    LineCollection = None  # type: ignore
    Triangulation = None  # type: ignore


def _require_matplotlib() -> None:
    if plt is None:
        raise ImportError(
            "matplotlib is required for nablafem.visualize. "
            "Install it with: pip install nablafem[plot]"
        )


def _get_ax(ax: Optional[Axes]) -> Axes:
    _require_matplotlib()
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _corner_coords(topology: Any) -> np.ndarray:
    """Return array of shape (nelems, n_vertices, dim) of corner coordinates."""
    pts, cells, _ = topology.vertices_and_cells()
    if isinstance(cells, np.ndarray) and cells.dtype == object:
        return np.array([pts[c] for c in cells], dtype=object)
    return pts[cells]


def plot_mesh(topology: Any, ax: Optional[Axes] = None, *, alpha: float = 1.0, linewidth: float = 0.5, color: str = "k", **kw: Any) -> Axes:
    """Plot the wireframe of a 2D mesh.

    Parameters
    ----------
    topology : Topology
        A 2D bulk topology (RectilinearTopology or UnstructuredTopology).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    """
    ax = _get_ax(ax)
    if topology.ndims != 2:
        raise ValueError(f"plot_mesh expects a 2D topology, got ndims={topology.ndims}")
    corners = _corner_coords(topology)
    segments = []
    for poly in corners:
        if poly.ndim != 2 or poly.shape[1] != 2:
            raise ValueError("plot_mesh currently supports 2D coordinates only")
        n = len(poly)
        for i in range(n):
            segments.append([poly[i], poly[(i + 1) % n]])
    lc = LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha, **kw)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def plot_boundary_groups(topology: Any, ax: Optional[Axes] = None, *, cmap: str = "tab10", **kw: Any) -> Axes:
    """Colour-code the boundary groups of a 2D topology."""
    ax = _get_ax(ax)
    bdy = topology.boundary
    if bdy.ndims != 1:
        raise ValueError("plot_boundary_groups supports codimension-1 boundaries in 2D/3D")
    groups = list(bdy.groups)
    if not groups:
        return ax
    colors = plt.get_cmap(cmap)
    for gi, gname in enumerate(groups):
        sub = bdy[gname]
        segs = []
        for e in range(sub.nelems):
            ref = sub.element_ref(e)
            pts_xi = ref.vertices
            xi = pts_xi
            if xi.shape[1] == 1:
                xi = np.linspace(0.0, 1.0, 2)[:, None]
            x, _, _, _ = sub._eval_geom(e, xi)
            if x.shape[1] >= 2:
                segs.append(x[:, :2])
        if segs:
            for s in segs:
                ax.plot(s[:, 0], s[:, 1], color=colors(gi / max(1, len(groups))), lw=2.0, label=gname if s is segs[0] else None, **kw)
    ax.set_aspect("equal")
    ax.legend()
    return ax


def plot_field(
    topology: Any,
    expr: Any,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    ax: Optional[Axes] = None,
    *,
    cmap: str = "viridis",
    shading: str = "gouraud",
    **kw: Any,
) -> Axes:
    """Plot a scalar or vector ``TensorExpr`` evaluated on a 2D topology.

    Uses corner vertices (for 2D meshes) and triangulates quads for tripcolor.
    """
    ax = _get_ax(ax)
    if topology.ndims != 2:
        raise ValueError(f"plot_field expects a 2D topology, got ndims={topology.ndims}")

    args = dict(arguments or {})
    pts, cells, _ = topology.vertices_and_cells()
    if pts.shape[1] < 2:
        raise ValueError("plot_field needs 2D coordinates")
    if isinstance(cells, np.ndarray) and cells.dtype != object:
        if cells.shape[1] == 3:
            tri = Triangulation(pts[:, 0], pts[:, 1], cells)
        else:
            tris = []
            for c in cells:
                if len(c) == 4:
                    tris.append([c[0], c[1], c[2]])
                    tris.append([c[0], c[2], c[3]])
            tri = Triangulation(pts[:, 0], pts[:, 1], np.array(tris, dtype=np.int64))
    else:
        tris = []
        for c in cells:
            if len(c) == 3:
                tris.append(list(c))
            elif len(c) == 4:
                tris.append([c[0], c[1], c[2]])
                tris.append([c[0], c[2], c[3]])
        tri = Triangulation(pts[:, 0], pts[:, 1], np.array(tris, dtype=np.int64))

    if hasattr(expr, "shape"):
        # Evaluate at corner vertices using a temporary sample: use field_from_func not needed here;
        # fall back to evaluation on a uniform sample for simplicity
        raise NotImplementedError(
            "plot_field for symbolic TensorExpr is not yet implemented; "
            "pass a vertex-based NumPy array of length pts.shape[0]."
        )
    values = np.asarray(expr, dtype=np.float64)
    n_vert = pts.shape[0]
    if values.shape[0] != n_vert:
        raise ValueError(
            f"plot_field requires a vertex-based array of length {n_vert}; got {values.shape[0]}"
        )
    ax.tripcolor(tri, values, cmap=cmap, shading=shading, **kw)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax