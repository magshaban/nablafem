"""Example: 2D Poisson solved with C^1 quadratic B-splines (isogeometric analysis).

Mathematical formulation
------------------------
We solve the Poisson problem on Omega = [0, 1]^2:

    -Delta u = f          in  Omega
           u = 0          on  dOmega

with manufactured exact solution

    u_ex(x, y) = x (1 - x) y (1 - y)
    f(x, y)    = 2 [ x (1 - x) + y (1 - y) ]

The trial and test spaces are built from **clamped tensor-product B-splines**
of degree p = 2 with continuity C^c (here c = 1, i.e. C^1 quadratic splines).
In 1D, the basis functions are defined by the Cox–de Boor recursion on a
clamped knot vector; in 2D they are tensor products of the 1D bases.

Weak form:

    int_Omega  grad u . grad v  dV  =  int_Omega  f v  dV

for all v in the B-spline space satisfying the homogeneous Dirichlet BC.
"""

import numpy as np

from nablafem import Namespace, mesh, solver


def main() -> None:
    # --- Structured mesh (required for tensor-product B-splines) ---
    nx, ny = 8, 8
    domain, geom = mesh.unitsquare(nx, ny)

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("spline", degree=2)  # C^1 continuity by default
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "x_0 (1 - x_0) x_1 (1 - x_1)"
    ns.f = "2 (x_0 (1 - x_0) + x_1 (1 - x_1))"

    cons = solver.optimize(
        "lhs",
        domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
        droptol=1e-15,
    )
    res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
    lhs = solver.solve_linear("lhs", res, constrain=cons)

    l2_err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
    print(f"B-spline DOFs: {ns.basis.shape[0]}")
    print(f"L2 error: {l2_err:.3e}")

    # --- Visualization: numerical solution and pointwise error ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        from matplotlib.collections import PolyCollection
        from nablafem import visualize

        # Dense uniform sample for smooth field
        sample = domain.sample(scheme="uniform", degree=3)
        u_vals = sample.eval(ns.u, arguments={"lhs": lhs})
        ex_vals = sample.eval(ns.uexact)
        c_coords = sample.eval(geom)

        # Deduplicate
        scale = 1e8
        keys = np.round(c_coords * scale).astype(np.int64)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        u_unique = u_vals[unique_idx]
        ex_unique = ex_vals[unique_idx]
        err_unique = np.abs(u_unique - ex_unique)
        xy_unique = c_coords[unique_idx]

        tri_field = mtri.Triangulation(xy_unique[:, 0], xy_unique[:, 1])
        tri_field.set_mask(
            (xy_unique[tri_field.triangles, 0].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 0].mean(axis=1) > 1.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) > 1.0)
        )

        pts, cells, _ = domain.vertices_and_cells()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

        # Left: B-spline mesh wireframe + boundary
        polys = [pts[c] for c in cells]
        pc = PolyCollection(polys, facecolors="none", edgecolors="k", linewidths=0.4, alpha=0.7)
        ax1.add_collection(pc)
        visualize.plot_boundary_groups(domain, ax=ax1)
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("B-spline mesh & boundary conditions")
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
        ax2.set_title("IGA B-spline solution u(x, y)")
        ax2.set_aspect("equal")

        fig.suptitle(
            f"nablafem B-spline IGA Poisson  |  DOFs = {ns.basis.shape[0]},  L² error = {l2_err:.2e}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()