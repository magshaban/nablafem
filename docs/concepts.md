# Architecture & Concepts

`nablafem` follows a clean separation of concerns between **mesh topology**, **geometry mapping**, **symbolic weak forms**, **quadrature sampling**, **solvers**, **export**, and **visualization**.

```mermaid
flowchart LR
    M["mesh (rectilinear, triangles, tetrahedra, gmsh)"] --> T["Topology (bulk, boundary, interfaces)"]
    T --> B["BasisExpr (std, discont, bernstein, spline)"]
    T --> G["GeometryExpr / NormalExpr"]
    B --> E["Namespace / function (TensorExpr graph)"]
    G --> E
    E --> I["Integral (Sample + TensorExpr)"]
    I -->|"AD: .derivative(arg)"| I
    I --> S["solver (solve_linear, newton, optimize, theta_method)"]
    S --> MAT["Matrix backend (SciPy CSR / NumPy dense)"]
    S --> OUT["export (VTU XML / CSV)"]
    OUT --> VIS["visualize (matplotlib)"]
```

## 1. Reference Elements & Coordinates

Every element family uses a canonical unit reference domain:

| Element | Singleton | Dimension | Reference Domain | VTK Type |
| --- | --- | --- | --- | --- |
| Point | `element.POINT` | 0 | `()` | `1` (`VTK_VERTEX`) |
| Line | `element.LINE` | 1 | $[0, 1]$ | `3` (`VTK_LINE`) |
| Square | `element.SQUARE` | 2 | $[0, 1]^2$ | `9` (`VTK_QUAD`) |
| Cube | `element.CUBE` | 3 | $[0, 1]^3$ | `12` (`VTK_HEXAHEDRON`) |
| Triangle | `element.TRIANGLE` | 2 | $\{x, y \ge 0,\; x + y \le 1\}$ | `5` (`VTK_TRIANGLE`) |
| Tetrahedron | `element.TETRAHEDRON` | 3 | $\{x, y, z \ge 0,\; x + y + z \le 1\}$ | `10` (`VTK_TETRA`) |

Quadrature rules live in `nablafem.points`:
- **Hypercubes**: Tensor-product Gauss-Legendre (`gauss`) and Gauss-Lobatto (`lobatto`).
- **Triangles & Tetrahedra**: Compact symmetric Dunavant/Keast rules for low degrees, automatically switching to Duffy-collapsed Gauss-Jacobi rules for arbitrarily high polynomial degree.
- **Plotting / sampling**: Equispaced `uniform` point grids without quadrature weights.

## 2. Topologies, Facets & Transforms

- **`RectilinearTopology`**: Structured Cartesian grids in 1D, 2D, and 3D with optional periodic axes (`periodic=(0,)`). Element geometry maps are exact diagonal `AffineTransform`s. Supports uniform refinement via `.refine(factor=2)`.
- **`UnstructuredTopology`**: General meshes with mixed element types and arbitrary isoparametric geometry degree (`IsoparametricTransform`). Created by `mesh.triangles()`, `mesh.tetrahedra()`, or `mesh.gmsh()`.
- **`BoundaryTopology`**: Codimension-1 facets returned by `topo.boundary` (exterior) and `topo.interfaces` (interior).
  - Supports group slicing: `domain.boundary["left"]` or `domain.boundary["left,right"]`.
  - Transforms facet reference coordinates $\eta$ into parent bulk coordinates $\xi = A\eta + b$, computing surface Jacobian $\sqrt{\det(J^T J)}$ and outward unit physical normal via Nanson's formula:
    $$n = \frac{J^{-T} n_{\text{ref}}}{\|J^{-T} n_{\text{ref}}\|}$$
  - On interior `interfaces`, both owner (`"plus"`) and neighbor (`"minus"`) transforms are aligned in physical space so discontinuous Galerkin operators `jump(u)`, `mean(u)`, and `opposite(u)` work cleanly.

## 3. Finite Element Bases

Call `topo.basis(basis_type, degree, continuity=None)`:

| `basis_type` | Description | Supported Topologies |
| --- | --- | --- |
| `'std'` / `'lagrange'` | Continuous $C^0$ nodal Lagrange basis with globally shared DOFs | All bulk topologies |
| `'discont'` | Discontinuous cell-local Lagrange basis (independent DOFs per element) | All bulk topologies |
| `'bernstein'` | Bernstein polynomial basis (non-negative, partition of unity) | All bulk topologies |
| `'spline'` / `'bspline'` | Clamped tensor-product B-splines with continuity $0 \le c < p$ (default $c = p - 1$) for isogeometric analysis | `RectilinearTopology` |

To form a vector-valued basis (e.g., displacement in 2D/3D elasticity), call `.vector(dim)`:

```python
ubasis = domain.basis("std", degree=1).vector(2)  # shape (2 * n_scalar, 2)
```

DOFs are interleaved as `(scalar_dof * dim + component)`.

## 4. Symbolic Tensor Graph & Element-Local Sparse AD

Every expression in `nablafem.function` subclasses `TensorExpr` and carries a static `shape: tuple[int, ...]`.

When evaluated on an element via `EvalContext`, each node returns a `LocalArray(values, dof_indices)`:
- `values` has shape `(n_pts, *local_shape)`.
- Each entry in `dof_indices` is either `None` (dense tensor axis, e.g., spatial dimension `2` or `3`) or a 1D `int64` array of active **global DOF indices** (sparse axis, e.g., length `4` on a Q1 quad instead of `N = 10000`).

When you contract a basis with a named unknown vector (`BasisDotArg`, created by `basis.dot('lhs')` or `'basis_n ?lhs_n' @ ns`):
- **Value evaluation** contracts only against the element's local slice `arg[dofs]`, returning a dense field.
- **Symbolic differentiation** `.derivative(arg)` returns the sparse `BasisExpr` directly (preserving element-local `dof_indices`).

Because `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Einsum`, `Grad`, `Stack`, `Take`, `Transpose`, and `UnaryFunc` propagate `LocalArray` sparsity automatically:
1. Residual vectors $R_n$ assemble only active local entries into the global RHS.
2. Jacobian matrices $J_{mn} = \partial R_m / \partial u_n$ assemble `(n_local, n_local)` blocks straight into `SparseMatrixCOO` → SciPy CSR.
3. Second derivatives (Hessians of scalar energy functionals $\delta^2 \Pi$) work identically with zero dense global intermediates.

## 5. Einstein-Notation Weak Forms (`Namespace`)

`Namespace` compiles strings using `'expr' @ ns` (via `__rmatmul__`):

| Feature | Syntax Example | Notes |
| --- | --- | --- |
| Comma derivative (v1 style) | `'basis_n,i u_,i dV'` | Differentiates w.r.t. registered geometry `ns.x` |
| Nabla operator (v2 style) | `'∇_i(basis_n) ∇_i(u) dV'` | Also supports `grad_i(u)`, `div(u)`, `symgrad_ij(u)`, `curl(u)`, `laplace(u)` |
| Contraction / Einstein sum | `'eps_kk delta_ij + 2 mu eps_ij'` | Repeated indices are summed automatically |
| Implicit multiplication | `'x_0 (1 - x_0)'` | Spaces or juxtaposition multiply terms |
| Unknown arguments | `'?lhs_n'` | Shape inferred automatically from matching basis index `n` |
| Component slicing | `'x_0'`, `'u_1'` | Numeric subscripts select fixed indices |
| Indexed LHS assignment | `ns.stress_ij = "lam eps_kk delta_ij + 2 mu eps_ij"` | Automatically transposes RHS to match LHS index order |
| Jacobian measures | `'dV'`, `'dS'` | Bound automatically by `ns.define_for('x', jacobians=('dV', 'dS'))` |
| Built-in tensors | `'delta_ij'`, `'eps_ij'`, `'eps_ijk'`, `'n_i'` | Kronecker delta, Levi-Civita, outward unit normal |
| Math & DG functions | `sin`, `cos`, `exp`, `log`, `sqrt`, `tanh`, `jump`, `mean`, `opposite`, `norm2`, `trace` | All smooth functions carry exact AD rules |

## 6. Dirichlet Constraint Projection & Solvers

Dirichlet boundary conditions are imposed by minimizing the boundary $L^2$ error with `droptol`:

```python
sqr = domain.boundary["left"].integral("(u - g)^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)
```

DOFs whose diagonal Hessian entry is `<= droptol` do not touch the boundary and are left as `np.nan` (free). Passing `constrain=cons` to `solve_linear`, `newton`, `optimize`, `theta_method`, or `impliciteuler` eliminates fixed DOFs cleanly:

$$A_{ff} x_f = b_f - A_{fc} x_c$$

## 7. Pluggable Matrix Backends

Switch between SciPy sparse CSR (default) and NumPy dense matrices globally or per call:

```python
from nablafem import matrix, solver

matrix.set_backend("scipy")  # or "numpy"
lhs = solver.solve_linear("lhs", res, constrain=cons, solver="cg", rtol=1e-12)
```

SciPy supports `solver="direct"` (`spsolve`), `"cg"` (Jacobi-preconditioned conjugate gradient), and `"gmres"` (Jacobi-preconditioned GMRES). NumPy supports `"direct"` and `"lstsq"`.