"""Mesh generators and Gmsh (.msh v2/v4) reader."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .element import CUBE, LINE, SQUARE, TETRAHEDRON, TRIANGLE, Reference
from .function import GeometryExpr
from .topology import RectilinearTopology, UnstructuredTopology


def rectilinear(
    coords: Sequence[Union[int, np.ndarray, Sequence[float]]],
    *,
    periodic: Sequence[int] = (),
) -> Tuple[RectilinearTopology, GeometryExpr]:
    """Create a structured rectilinear domain and its geometry expression.

    Each entry of `coords` may be:
    - a 1D array/sequence of grid vertex positions, e.g. ``np.linspace(0, 1, 11)``
    - an integer ``n``, shorthand for ``np.linspace(0, 1, n + 1)``
    """
    axes: List[np.ndarray] = []
    for c in coords:
        if isinstance(c, (int, np.integer)):
            axes.append(np.linspace(0.0, 1.0, int(c) + 1, dtype=np.float64))
        else:
            axes.append(np.asarray(c, dtype=np.float64))
    topo = RectilinearTopology(axes, periodic=periodic)
    return topo, topo.geometry


def unitsquare(nx: int, ny: int) -> Tuple[RectilinearTopology, GeometryExpr]:
    """Create a uniform [0, 1]^2 quadrilateral mesh."""
    return rectilinear([nx, ny])


def unitcube(nx: int, ny: int, nz: int) -> Tuple[RectilinearTopology, GeometryExpr]:
    """Create a uniform [0, 1]^3 hexahedral mesh."""
    return rectilinear([nx, ny, nz])


def triangles(
    nx: int,
    ny: int,
    *,
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
) -> Tuple[UnstructuredTopology, GeometryExpr]:
    """Create a structured 2D triangular mesh with left/right/bottom/top boundary groups."""
    (x0, x1), (y0, y1) = bounds
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    def nid(i: int, j: int) -> int:
        return i * (ny + 1) + j

    elems: List[np.ndarray] = []
    refs: List[Reference] = []
    for i in range(nx):
        for j in range(ny):
            v00 = nid(i, j)
            v10 = nid(i + 1, j)
            v11 = nid(i + 1, j + 1)
            v01 = nid(i, j + 1)
            elems.append(np.array([v00, v10, v11], dtype=np.int64))
            refs.append(TRIANGLE)
            elems.append(np.array([v00, v11, v01], dtype=np.int64))
            refs.append(TRIANGLE)

    # Tag boundary edges
    bdy_groups: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    tol = 1e-12
    for e, en in enumerate(elems):
        for ed in range(3):
            v_a, v_b = en[ed], en[(ed + 1) % 3]
            xa, ya = coords[v_a]
            xb, yb = coords[v_b]
            if abs(xa - x0) < tol and abs(xb - x0) < tol:
                bdy_groups["left"].append((e, ed))
            elif abs(xa - x1) < tol and abs(xb - x1) < tol:
                bdy_groups["right"].append((e, ed))
            elif abs(ya - y0) < tol and abs(yb - y0) < tol:
                bdy_groups["bottom"].append((e, ed))
            elif abs(ya - y1) < tol and abs(yb - y1) < tol:
                bdy_groups["top"].append((e, ed))

    topo = UnstructuredTopology(coords, refs, elems, geom_degree=1, boundary_groups=dict(bdy_groups))
    return topo, topo.geometry


def tetrahedra(
    nx: int,
    ny: int,
    nz: int,
    *,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)
    ),
) -> Tuple[UnstructuredTopology, GeometryExpr]:
    """Create a structured 3D tetrahedral mesh (Kuhn 6-tet decomposition per cube)."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    zs = np.linspace(z0, z1, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    def nid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    # 6 Kuhn tetrahedra sharing diagonal (0,0,0) -> (1,1,1)
    kuhn = [
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
    ]

    elems: List[np.ndarray] = []
    refs: List[Reference] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for tet in kuhn:
                    v = [nid(i + a, j + b, k + c) for (a, b, c) in tet]
                    # Ensure positive orientation
                    p = coords[v]
                    det = np.linalg.det(np.vstack([p[1] - p[0], p[2] - p[0], p[3] - p[0]]))
                    if det < 0:
                        v[2], v[3] = v[3], v[2]
                    elems.append(np.array(v, dtype=np.int64))
                    refs.append(TETRAHEDRON)

    topo = UnstructuredTopology(coords, refs, elems, geom_degree=1)
    return topo, topo.geometry


# ---------------------------------------------------------------------------
# Gmsh .msh v2.2 & v4.1 ASCII Parser
# ---------------------------------------------------------------------------

# Maps Gmsh element type -> (Reference, degree, node_perm_to_nablafem_or_None)
_GMSH_ELEM_INFO: Dict[int, Tuple[Reference, int, Optional[List[int]]]] = {
    1: (LINE, 1, [0, 1]),
    2: (TRIANGLE, 1, [0, 1, 2]),
    3: (SQUARE, 1, [0, 3, 1, 2]),  # Gmsh quad CCW (0,0),(1,0),(1,1),(0,1) -> ij (0,0),(0,1),(1,0),(1,1)
    4: (TETRAHEDRON, 1, [0, 1, 2, 3]),
    5: (CUBE, 1, [0, 4, 3, 7, 1, 5, 2, 6]),  # Gmsh hex -> ij k ordering
    8: (LINE, 2, [0, 2, 1]),  # Gmsh P2 line: [0, 1, mid] -> [0, mid, 1]
}


def _reorder_higher_order(ref: Reference, degree: int, gmsh_pts: np.ndarray, ref_nodes: np.ndarray) -> List[int]:
    """Reorder Gmsh node indices by matching reference node positions (general fallback)."""
    # Build affine map from corner vertices
    corners = ref.vertices
    n_c = len(corners)
    if n_c <= gmsh_pts.shape[0]:
        # Actually use known corner ordering from linear type when available
        pass
    raise NotImplementedError("Higher-order Gmsh reordering helper requires element table")


def _parse_msh_v2(lines: List[str]) -> Tuple[np.ndarray, Dict[int, Tuple[int, str]], List[Tuple[int, int, List[int]]]]:
    """Parse Gmsh v2.2 ASCII sections.

    Returns (coords, physical_names, elements) where each element is (etype, phys_tag, node_indices).
    """
    i = 0
    phys_names: Dict[int, Tuple[int, str]] = {}
    node_tags: Dict[int, int] = {}
    coords_list: List[List[float]] = []
    elements: List[Tuple[int, int, List[int]]] = []

    while i < len(lines):
        line = lines[i].strip()
        if line == "$PhysicalNames":
            i += 1
            count = int(lines[i].strip())
            i += 1
            for _ in range(count):
                parts = lines[i].strip().split(maxsplit=2)
                dim = int(parts[0])
                tag = int(parts[1])
                name = parts[2].strip('"')
                phys_names[tag] = (dim, name)
                i += 1
        elif line == "$Nodes":
            i += 1
            count = int(lines[i].strip())
            i += 1
            for idx in range(count):
                parts = lines[i].strip().split()
                node_tags[int(parts[0])] = idx
                coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                i += 1
        elif line == "$Elements":
            i += 1
            count = int(lines[i].strip())
            i += 1
            for _ in range(count):
                parts = lines[i].strip().split()
                etype = int(parts[1])
                ntags = int(parts[2])
                phys_tag = int(parts[3]) if ntags >= 1 else 0
                nodes = [node_tags[int(n)] for n in parts[3 + ntags :]]
                elements.append((etype, phys_tag, nodes))
                i += 1
        else:
            i += 1

    return np.array(coords_list, dtype=np.float64), phys_names, elements


def _parse_msh_v4(lines: List[str]) -> Tuple[np.ndarray, Dict[int, Tuple[int, str]], List[Tuple[int, int, List[int]]]]:
    """Parse Gmsh v4.1 ASCII sections."""
    i = 0
    phys_names: Dict[int, Tuple[int, str]] = {}
    entity_phys: Dict[Tuple[int, int], int] = {}
    node_tags: Dict[int, int] = {}
    coords_list: List[List[float]] = []
    elements: List[Tuple[int, int, List[int]]] = []

    while i < len(lines):
        line = lines[i].strip()
        if line == "$PhysicalNames":
            i += 1
            count = int(lines[i].strip())
            i += 1
            for _ in range(count):
                parts = lines[i].strip().split(maxsplit=2)
                phys_names[int(parts[1])] = (int(parts[0]), parts[2].strip('"'))
                i += 1
        elif line == "$Entities":
            i += 1
            n_pt, n_cv, n_sf, n_vl = (int(x) for x in lines[i].strip().split())
            i += 1
            for _ in range(n_pt):
                parts = lines[i].strip().split()
                tag = int(parts[0])
                n_phys = int(parts[4])
                if n_phys > 0:
                    entity_phys[(0, tag)] = int(parts[5])
                i += 1
            for dim, cnt in ((1, n_cv), (2, n_sf), (3, n_vl)):
                for _ in range(cnt):
                    parts = lines[i].strip().split()
                    tag = int(parts[0])
                    n_phys = int(parts[7])
                    if n_phys > 0:
                        entity_phys[(dim, tag)] = int(parts[8])
                    i += 1
        elif line == "$Nodes":
            i += 1
            n_blocks, n_nodes, _, _ = (int(x) for x in lines[i].strip().split())
            i += 1
            for _ in range(n_blocks):
                _, _, _, n_in_blk = (int(x) for x in lines[i].strip().split())
                i += 1
                tags = []
                for _ in range(n_in_blk):
                    tags.append(int(lines[i].strip()))
                    i += 1
                for t in tags:
                    parts = lines[i].strip().split()
                    node_tags[t] = len(coords_list)
                    coords_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    i += 1
        elif line == "$Elements":
            i += 1
            n_blocks, _, _, _ = (int(x) for x in lines[i].strip().split())
            i += 1
            for _ in range(n_blocks):
                edim, etag, etype, n_in_blk = (int(x) for x in lines[i].strip().split())
                i += 1
                phys_tag = entity_phys.get((edim, etag), 0)
                for _ in range(n_in_blk):
                    parts = lines[i].strip().split()
                    nodes = [node_tags[int(n)] for n in parts[1:]]
                    elements.append((etype, phys_tag, nodes))
                    i += 1
        else:
            i += 1

    return np.array(coords_list, dtype=np.float64), phys_names, elements


def gmsh(filename: Union[str, Path]) -> Tuple[UnstructuredTopology, GeometryExpr]:
    """Read an ASCII Gmsh `.msh` (v2.2 or v4.1) file into an UnstructuredTopology.

    Supports linear Line, Triangle, Quad, Tetrahedron, Hexahedron, and P2 Line elements,
    automatically detecting ambient dimension (2D if all z == 0) and preserving physical
    boundary groups.
    """
    path = Path(filename)
    lines = path.read_text(encoding="utf-8").splitlines()

    version = 2.0
    for i, line in enumerate(lines):
        if line.strip() == "$MeshFormat" and i + 1 < len(lines):
            version = float(lines[i + 1].strip().split()[0])
            break

    if version >= 4.0:
        coords_3d, phys_names, raw_elems = _parse_msh_v4(lines)
    else:
        coords_3d, phys_names, raw_elems = _parse_msh_v2(lines)

    if not raw_elems:
        raise ValueError(f"No elements found in Gmsh file: {path}")

    # Determine highest topological dimension present
    max_dim = 0
    for etype, _, _ in raw_elems:
        if etype in _GMSH_ELEM_INFO:
            max_dim = max(max_dim, _GMSH_ELEM_INFO[etype][0].ndims)

    # Drop z coordinate for planar 2D/1D meshes
    if max_dim <= 2 and np.allclose(coords_3d[:, 2], 0.0):
        coords = coords_3d[:, :max_dim] if max_dim == 1 and np.allclose(coords_3d[:, 1], 0.0) else coords_3d[:, :2]
    else:
        coords = coords_3d

    bulk_refs: List[Reference] = []
    bulk_nodes: List[np.ndarray] = []
    elem_groups: Dict[str, List[int]] = defaultdict(list)
    bdy_vertex_groups: Dict[Tuple[int, ...], List[str]] = defaultdict(list)
    geom_degree = 1

    for etype, phys_tag, nodes in raw_elems:
        info = _GMSH_ELEM_INFO.get(etype)
        if info is None:
            continue
        ref, deg, perm = info
        if ref.ndims == max_dim:
            geom_degree = max(geom_degree, deg)
            ordered = [nodes[p] for p in perm] if perm is not None else nodes
            idx = len(bulk_refs)
            bulk_refs.append(ref)
            bulk_nodes.append(np.array(ordered, dtype=np.int64))
            if phys_tag in phys_names:
                elem_groups[phys_names[phys_tag][1]].append(idx)
        elif ref.ndims == max_dim - 1 and phys_tag in phys_names:
            # Tag boundary facet by sorted corner node IDs
            gname = phys_names[phys_tag][1]
            lin_count = len(ref.vertices)
            ordered = [nodes[p] for p in perm] if perm is not None else nodes
            key = tuple(sorted(ordered[:lin_count]))
            bdy_vertex_groups[key].append(gname)

    # Match boundary facet tags to (bulk_elem, edge_idx)
    bdy_groups: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    if bdy_vertex_groups:
        temp_topo = UnstructuredTopology(coords, bulk_refs, bulk_nodes, geom_degree=geom_degree)
        for e, ref in enumerate(bulk_refs):
            for ed in range(len(ref.edge_refs)):
                key = temp_topo._facet_vertex_key(e, ed)
                if key in bdy_vertex_groups:
                    for gn in bdy_vertex_groups[key]:
                        bdy_groups[gn].append((e, ed))

    topo = UnstructuredTopology(
        coords,
        bulk_refs,
        bulk_nodes,
        geom_degree=geom_degree,
        boundary_groups=dict(bdy_groups),
        elem_groups=dict(elem_groups),
    )
    return topo, topo.geometry
