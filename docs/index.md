# nablafem Documentation

**`nablafem`** (named after the differential operator $\nabla$ central to weak-form finite element analysis) is a lightweight, symbolic Python finite element library. It is written from scratch and depends only on `numpy` and `scipy`.

## Highlights

- **Separation of topology, geometry, quadrature, and algebra** — swap meshes, element orders, or matrix backends without rewriting weak forms.
- **Symbolic tensor graph with exact automatic differentiation** — differentiate residuals or scalar energy functionals (first and second derivatives) directly via `.derivative(arg)`.
- **Element-local sparse DOF tracking** — nonlinear AD tangents and bilinear matrices stay sparse per element instead of materializing global dense arrays.
- **Einstein-notation weak-form parser (`Namespace`)** — supports both comma-derivative (`basis_n,i u_,i dV`) and nabla-operator (`∇_i(basis_n) ∇_i(u) dV`) styles.
- **Structured, simplex, B-spline (IGA), and Gmsh meshes** — rectilinear grids, triangles, tetrahedra, $C^c$ clamped B-splines, and ASCII Gmsh `.msh` v2.2/v4.1 import.
- **Pluggable linear backends, ParaView export & matplotlib visualization** — SciPy CSR (`spsolve`, preconditioned `cg`, `gmres`), NumPy dense fallback, ASCII `.vtu` / `.csv` writers, and optional `nablafem.visualize`.

## Installation

### Requirements

- Python `>= 3.9`
- `numpy >= 1.24`
- `scipy >= 1.10`
- `matplotlib >= 3.7` (optional, for `nablafem.visualize`)
- `pytest >= 7.0` (optional, for running tests)

### Running from Source

```bash
PYTHONPATH=src pytest -v
```

### Editable Install

```bash
pip install setuptools wheel
pip install --no-build-isolation --no-deps -e .
```

### Optional plotting extra

```bash
pip install -e ".[plot]"
```

## Quick Start

```python
import numpy as np
from nablafem import Namespace, export, function as fn, mesh, solver

domain, geom = mesh.unitsquare(12, 12)

ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=2)
ns.u = "basis_n ?lhs_n"
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

# Project homogeneous Dirichlet BC on all four sides
sqr = domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)

# Assemble and solve -Δu = f
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
lhs = solver.solve_linear("lhs", res, constrain=cons)

export.to_vtu(
    "poisson_2d.vtu",
    domain,
    point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)},
    arguments={"lhs": lhs},
)
```

## Documentation Guide

1. **[Architecture & Concepts](concepts.md)** — How topologies, transforms, quadrature, sparse local AD, and `Namespace` fit together.
2. **[Tutorials](tutorials.md)** — Step-by-step worked examples from 2D Poisson to nonlinear p-Laplacian, elasticity, B-spline IGA, transient heat conduction, DG advection–diffusion, and Gmsh import.
3. **[API Reference](api.md)** — Module-by-module reference of public classes, functions, and options.
4. **[Examples & Gallery](../EXAMPLES.md)** — Full gallery with mathematical formulations and generated figures.

## Package Layout

```text
nablafem/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── EXAMPLES.md
├── docs/
│   ├── index.md
│   ├── concepts.md
│   ├── tutorials.md
│   └── api.md
├── figs/
│   ├── poisson_2d.png
│   ├── linear_elasticity_2d.png
│   ├── nonlinear_plaplacian.png
│   ├── bspline_iga_poisson.png
│   ├── transient_heat.png
│   └── dg_advection_1d.png
├── examples/
│   ├── poisson_2d.py
│   ├── linear_elasticity_2d.py
│   ├── nonlinear_plaplacian.py
│   ├── bspline_iga_poisson.py
│   ├── transient_heat.py
│   └── dg_advection_1d.py
├── src/nablafem/
│   ├── numeric.py       # Quadrature math, Lagrange/Bernstein/B-spline 1D evaluators
│   ├── unit.py          # Lightweight dimension-checked SI physical units
│   ├── points.py        # Hypercube & simplex quadrature and evaluation point sets
│   ├── element.py       # Reference elements (Point, Line, Square, Cube, Tri, Tet)
│   ├── transform.py     # Affine, isoparametric & composed transforms, Nanson normals
│   ├── topology.py      # Rectilinear, Unstructured, Boundary/Interface, B-spline basis
│   ├── mesh.py          # Structured generators & Gmsh .msh v2.2/v4.1 ASCII parser
│   ├── function.py      # Symbolic tensor graph, exact sparse-DOF AD, calculus & DG ops
│   ├── expression.py    # Einstein-notation weak-form parser & Namespace
│   ├── sample.py        # Quadrature Sample & differentiable multi-domain Integral
│   ├── sparse.py        # COO/CSR sparse accumulator utilities
│   ├── matrix/          # Abstract Matrix + SciPy CSR & NumPy dense backends
│   ├── solver.py        # solve_linear, newton, optimize, theta_method, impliciteuler
│   ├── export.py        # ParaView ASCII VTU XML & CSV exporters
│   └── visualize.py     # matplotlib mesh & field plotting (optional dependency)
└── tests/
    ├── test_elements_points.py
    ├── test_function_ad.py
    ├── test_mesh_topology.py
    └── test_solver_pde.py
```