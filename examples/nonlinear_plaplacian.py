"""Example: Nonlinear p-Laplacian-like diffusion solved with Newton-Raphson and AD.

Mathematical formulation
------------------------
We minimise the regularized p-Dirichlet energy on Omega = [0, 1]^2:

    E(u) = int_Omega  [ (1/p) (|grad u|^2 + eps)^(p/2) - f * u ]  dV

with p = 3, eps = 1e-4 (small regularization), f = 1, and homogeneous
Dirichlet boundary conditions u = 0 on dOmega.

The first variation gives the Euler-Lagrange (weak) equation:

    delta E(u; v) = int_Omega  [ (|grad u|^2 + eps)^(p/2 - 1) grad u . grad v
                                 - f * v ]  dV  =  0

for all test functions v in V_0.

The nonlinear residual R(u) = delta E(u; .) is solved with Newton-Raphson:

    J(u^k) delta u^k = -R(u^k),     u^{k+1} = u^k + alpha_k delta u^k

where the tangent J = dR/du is computed **exactly** by symbolic automatic
differentiation of the energy functional (double AD: first variation for R,
second variation for J).
"""

import numpy as np

from nablafem import Namespace, mesh, solver


def main() -> None:
    # --- Structured quadrilateral (square) mesh ---
    nx, ny = 16, 16
    domain, geom = mesh.unitsquare(nx, ny)

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=1)
    ns.u = "basis_n ?lhs_n"
    ns.f = "1.0"

    # Homogeneous Dirichlet BC u = 0 on all four sides
    sqr = domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=2)
    cons = solver.optimize("lhs", sqr, droptol=1e-15)

    # Regularized p-Laplacian energy (p = 3):
    # E(u) = int [ (1/p)(|grad u|^2 + eps)^(p/2) - f u ] dV
    p = 3.0
    eps = 1e-4
    energy = domain.integral(
        f"(1 / {p}) (u_,i u_,i + {eps})^({p / 2}) dV - f u dV" @ ns,
        degree=4,
    )
    res = energy.derivative("lhs")
    lhs = solver.newton("lhs", res, constrain=cons, tol=1e-10, verbose=True)
    print(f"Converged! max(u) = {np.max(lhs):.6f}")

    # --- Visualization: solution field on square mesh ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        from matplotlib.collections import PolyCollection
        from nablafem import visualize

        # Dense uniform sample for smooth field
        sample = domain.sample(scheme="uniform", degree=3)
        u_vals = sample.eval(ns.u, arguments={"lhs": lhs})
        c_coords = sample.eval(geom)

        # Deduplicate sample points
        scale = 1e8
        keys = np.round(c_coords * scale).astype(np.int64)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        u_unique = u_vals[unique_idx]
        xy_unique = c_coords[unique_idx]

        # Delaunay triangulation on unique points, mask to [0,1]^2
        tri_field = mtri.Triangulation(xy_unique[:, 0], xy_unique[:, 1])
        tri_field.set_mask(
            (xy_unique[tri_field.triangles, 0].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 0].mean(axis=1) > 1.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) > 1.0)
        )

        pts, cells, _ = domain.vertices_and_cells()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

        # Left: square mesh wireframe + boundary groups
        polys = [pts[c] for c in cells]
        pc = PolyCollection(polys, facecolors="none", edgecolors="k", linewidths=0.4, alpha=0.7)
        ax1.add_collection(pc)
        visualize.plot_boundary_groups(domain, ax=ax1)
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("Square mesh & boundary conditions")
        ax1.set_aspect("equal")
        ax1.legend(loc="lower right", fontsize=8, framealpha=0.9)

        # Right: solution field (coolwarm, no contours)
        tpc = ax2.tripcolor(tri_field, u_unique, cmap="coolwarm", shading="gouraud")
        cb = plt.colorbar(tpc, ax=ax2, fraction=0.046, pad=0.04)
        cb.set_label("u(x, y)", fontsize=11)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("p-Laplacian solution u(x, y)")
        ax2.set_aspect("equal")

        fig.suptitle(
            f"nablafem nonlinear p-Laplacian  |  max(u) = {np.max(lhs):.4f}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()