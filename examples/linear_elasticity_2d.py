"""Example: 2D plane-strain linear elasticity (uniaxial tension patch test) on a triangular mesh.

Mathematical formulation
------------------------
We solve the 2D plane-strain linear elasticity problem on the unit square
Omega = [0, 1]^2:

    -div(sigma(u)) = 0          in  Omega
     sigma(u) . n = t            on  Gamma_N  (right edge)
                 u = 0           on  Gamma_D  (roller supports)

Constitutive law (isotropic, plane strain):

    eps_ij(u)   = 0.5 * (u_i,j + u_j,i)
    sigma_ij(u) = lambda * eps_kk * delta_ij + 2 * mu * eps_ij

with Lamé parameters lambda = 1.0, mu = 0.5.

Weak form:

    int_Omega  sigma_ij(u) * v_i,j  dV  -  int_{Gamma_N}  t_i * v_i  dS  =  0

for all test functions v in V_0.

Boundary conditions (uniaxial tension patch test):
    u_x = 0  on  x = 0           (left, roller)
    u_y = 0  on  y = 0 and y = 1 (bottom & top, rollers)
    t   = (0.2, 0.0)  on  x = 1  (right, traction)

Exact solution: u_x = 0.1 * x, u_y = 0.

Visualization uses the `coolwarm` colormap — the classic structural-mechanics
blue-to-red scale for displacement/stress fields.
"""

from pathlib import Path
import numpy as np

from nablafem import Namespace, export, function as fn, mesh, solver
from nablafem.topology import BoundaryTopology


def _boundary_subset(domain, cond_fn):
    """Return boundary sub-topology whose facet centroids satisfy cond_fn(xy)."""
    bdy = domain.boundary
    selected = []
    for i in range(bdy.nelems):
        xi = np.array([[0.5]]) if bdy.ndims == 1 else np.full((1, bdy.ndims), 0.5)
        x, _, _, _ = bdy._eval_geom(i, xi)
        if cond_fn(x[0]):
            selected.append(bdy._facets[i])
    return BoundaryTopology(domain, selected)


def main() -> None:
    # --- Triangular mesh discretization ---
    nx, ny = 16, 12
    domain, geom = mesh.triangles(nx, ny)

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.ubasis = domain.basis("std", degree=1).vector(2)
    ns.u_i = "ubasis_ni ?lhs_n"

    # Lamé parameters (plane strain)
    ns.lam = 1.0
    ns.mu = 0.5
    ns.eps_ij = "0.5 (u_i,j + u_j,i)"
    ns.stress_ij = "lam eps_kk delta_ij + 2 mu eps_ij"
    ns.traction = np.array([0.2, 0.0])

    # Geometric boundary subsets
    left = _boundary_subset(domain, lambda p: abs(p[0] - 0.0) < 1e-8)
    right = _boundary_subset(domain, lambda p: abs(p[0] - 1.0) < 1e-8)
    bottom = _boundary_subset(domain, lambda p: abs(p[1] - 0.0) < 1e-8)
    top = _boundary_subset(domain, lambda p: abs(p[1] - 1.0) < 1e-8)

    # Roller constraints: u_x = 0 on left, u_y = 0 on bottom & top
    sqr_x = left.integral("u_0^2 dS" @ ns, degree=2)
    sqr_y = bottom.integral("u_1^2 dS" @ ns, degree=2) + top.integral("u_1^2 dS" @ ns, degree=2)
    cons = solver.optimize("lhs", sqr_x + sqr_y, droptol=1e-15)

    res = (
        domain.integral("ubasis_ni,j stress_ij dV" @ ns, degree=2)
        - right.integral("ubasis_ni traction_i dS" @ ns, degree=2)
    )
    lhs = solver.solve_linear("lhs", res, constrain=cons)

    l2_err = np.sqrt(domain.integrate("(u_0 - 0.1 x_0)^2 + u_1^2 dV" @ ns, degree=2, lhs=lhs))
    print(f"L2 displacement error: {l2_err:.3e}")

    # --- Export VTU ---
    out = Path(__file__).parent / "linear_elasticity_2d.vtu"
    export.to_vtu(
        out, domain,
        point_data={"u": ns.u, "stress": ns.stress},
        arguments={"lhs": lhs},
    )
    print(f"Exported ParaView file: {out}")

    # --- Visualization ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        from matplotlib.collections import PolyCollection

        # Dense uniform sample for smooth field
        sample = domain.sample(scheme="uniform", degree=3)
        u_vals = sample.eval(ns.u, arguments={"lhs": lhs})
        c_coords = sample.eval(geom)

        scale = 1e8
        keys = np.round(c_coords * scale).astype(np.int64)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        u_unique = u_vals[unique_idx]
        xy_unique = c_coords[unique_idx]
        mag = np.sqrt(u_unique[:, 0] ** 2 + u_unique[:, 1] ** 2)

        tri_field = mtri.Triangulation(xy_unique[:, 0], xy_unique[:, 1])
        tri_field.set_mask(
            (xy_unique[tri_field.triangles, 0].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 0].mean(axis=1) > 1.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) > 1.0)
        )

        pts, cells, _ = domain.vertices_and_cells()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

        # Left: mesh + BCs
        polys = [pts[c] for c in cells]
        pc = PolyCollection(polys, facecolors="none", edgecolors="k", linewidths=0.35, alpha=0.7)
        ax1.add_collection(pc)
        for sub, color, label in [(left, "C0", "u_x=0 (left)"),
                                  (bottom, "C2", "u_y=0 (bottom)"),
                                  (top, "C3", "u_y=0 (top)"),
                                  (right, "C1", "traction (right)")]:
            for e in range(sub.nelems):
                xi = np.linspace(0.0, 1.0, 2)[:, None]
                x, _, _, _ = sub._eval_geom(e, xi)
                ax1.plot(x[:, 0], x[:, 1], color=color, lw=2.0, label=label if e == 0 else None)
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("Mesh & boundary conditions")
        ax1.set_aspect("equal")
        ax1.legend(loc="lower right", fontsize=8, framealpha=0.9)

        # Right: |u| field with coolwarm (structural-mechanics standard)
        tpc = ax2.tripcolor(tri_field, mag, cmap="coolwarm", shading="gouraud")
        cb = plt.colorbar(tpc, ax=ax2, fraction=0.046, pad=0.04)
        cb.set_label("|u(x, y)|", fontsize=11)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("Displacement magnitude |u|")
        ax2.set_aspect("equal")

        fig.suptitle(
            f"nablafem 2D elasticity  |  L² error = {l2_err:.2e}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()