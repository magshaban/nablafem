"""Tests for mesh generation, topology boundaries/interfaces, Gmsh import, and divergence theorem."""

import numpy as np
import pytest

from nablafem import Namespace, function as fn, mesh, unit


def test_rectilinear_volume_and_boundary_areas():
    domain, geom = mesh.rectilinear([np.linspace(0, 2, 5), np.linspace(-1, 3, 4)])
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))

    vol = domain.integrate("dV" @ ns, degree=1)
    assert np.isclose(vol, 8.0, atol=1e-13)
    assert np.isclose(domain.boundary["left"].integrate("dS" @ ns, degree=1), 4.0, atol=1e-13)
    assert np.isclose(domain.boundary["right"].integrate("dS" @ ns, degree=1), 4.0, atol=1e-13)
    assert np.isclose(domain.boundary["bottom"].integrate("dS" @ ns, degree=1), 2.0, atol=1e-13)
    assert np.isclose(domain.boundary["top"].integrate("dS" @ ns, degree=1), 2.0, atol=1e-13)

    # Check divergence theorem: integral_Omega div(x) dV == integral_dOmega x . n dS
    div_vol = domain.integrate("x_i,i dV" @ ns, degree=1)
    flux = domain.boundary["left,right,bottom,top"].integrate("x_i n_i dS" @ ns, degree=1)
    assert np.isclose(div_vol, 16.0, atol=1e-12)
    assert np.isclose(flux, 16.0, atol=1e-12)


def test_triangle_and_tetrahedron_divergence_theorem():
    tri, geom2 = mesh.triangles(4, 3, bounds=((0.0, 2.0), (0.0, 1.5)))
    ns2 = Namespace()
    ns2.x = geom2
    ns2.define_for("x", jacobians=("dV", "dS"))
    assert np.isclose(tri.integrate("dV" @ ns2, degree=1), 3.0, atol=1e-12)
    assert np.isclose(tri.boundary.integrate("x_i n_i dS" @ ns2, degree=1), 6.0, atol=1e-12)

    tet, geom3 = mesh.tetrahedra(2, 2, 2, bounds=((0.0, 2.0), (0.0, 1.0), (0.0, 3.0)))
    ns3 = Namespace()
    ns3.x = geom3
    ns3.define_for("x", jacobians=("dV", "dS"))
    assert np.isclose(tet.integrate("dV" @ ns3, degree=1), 6.0, atol=1e-12)
    assert np.isclose(tet.boundary.integrate("x_i n_i dS" @ ns3, degree=1), 18.0, atol=1e-12)


def test_interface_jump_and_mean_dg_basis():
    domain, geom = mesh.unitsquare(3, 2)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.b = domain.basis("std", degree=1)
    # Continuous basis has zero jump across every interior interface!
    u = ns.b.dot(fn.argument("u", (ns.b.shape[0],)))
    rng = np.random.default_rng(42)
    u_vec = rng.normal(size=ns.b.shape[0])
    jump_sq = domain.interfaces.integrate(fn.jump(u) ** 2 * fn.JacobianExpr(), degree=2, u=u_vec)
    assert np.isclose(jump_sq, 0.0, atol=1e-13)

    # Discontinuous basis has non-zero jump for random DOFs
    b_dg = domain.basis("discont", degree=1)
    u_dg = b_dg.dot(fn.argument("u_dg", (b_dg.shape[0],)))
    dg_vec = rng.normal(size=b_dg.shape[0])
    dg_jump = domain.interfaces.integrate(fn.jump(u_dg) ** 2 * fn.JacobianExpr(), degree=2, u_dg=dg_vec)
    assert dg_jump > 1e-2


def test_gmsh_v2_and_v4_import(tmp_path):
    # Minimal valid Gmsh v2.2 unit square with 2 triangles and physical boundary tags
    msh_v2 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "left"
1 2 "right"
2 10 "fluid"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
$EndNodes
$Elements
4
1 1 2 1 1 4 1
2 1 2 2 2 2 3
3 2 2 10 10 1 2 3
4 2 2 10 10 1 3 4
$EndElements
"""
    p2 = tmp_path / "square_v2.msh"
    p2.write_text(msh_v2)
    topo2, geom2 = mesh.gmsh(p2)
    assert topo2.nelems == 2
    assert topo2.space_dims == 2
    assert np.isclose(topo2.integrate(fn.JacobianExpr(), degree=1), 1.0, atol=1e-12)
    assert np.isclose(topo2.boundary["left"].integrate(fn.JacobianExpr(), degree=1), 1.0, atol=1e-12)
    assert np.isclose(topo2.boundary["right"].integrate(fn.JacobianExpr(), degree=1), 1.0, atol=1e-12)

    # Minimal valid Gmsh v4.1 unit square with 2 triangles
    msh_v4 = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
1 1 "left"
2 10 "domain"
$EndPhysicalNames
$Entities
0 1 1 0
1 0 0 0 0 1 0 1 1 0
1 0 0 0 1 1 0 1 10 0
$EndEntities
$Nodes
1 4 1 4
2 1 0 4
1
2
3
4
0 0 0
1 0 0
1 1 0
0 1 0
$EndNodes
$Elements
2 3 1 3
1 1 1 1
1 4 1
2 1 2 2
2 1 2 3
3 1 3 4
$EndElements
"""
    p4 = tmp_path / "square_v4.msh"
    p4.write_text(msh_v4)
    topo4, _ = mesh.gmsh(p4)
    assert topo4.nelems == 2
    assert np.isclose(topo4.integrate(fn.JacobianExpr(), degree=1), 1.0, atol=1e-12)
    assert np.isclose(topo4.boundary["left"].integrate(fn.JacobianExpr(), degree=1), 1.0, atol=1e-12)


def test_units_helper():
    m, mm, N, Pa, kPa = unit.create("m", "mm", "N", "Pa", "kPa")
    assert np.isclose((2.5 * m).in_units(mm), 2500.0)
    pressure = (100 * N) / (0.1 * m ** 2)
    assert np.isclose(pressure.in_units(kPa), 1.0)
    with pytest.raises(ValueError):
        _ = m + N
