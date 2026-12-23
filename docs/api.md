# API Reference

## `nablafem.mesh`

- **`rectilinear(coords, *, periodic=()) -> (RectilinearTopology, GeometryExpr)`**
  Build a structured 1D/2D/3D Cartesian mesh. Each entry of `coords` may be a 1D array of grid positions or an integer `n` (shorthand for `np.linspace(0, 1, n + 1)`).
- **`unitsquare(nx, ny) -> (RectilinearTopology, GeometryExpr)`**
  Uniform quadrilateral mesh on $[0, 1]^2$.
- **`unitcube(nx, ny, nz) -> (RectilinearTopology, GeometryExpr)`**
  Uniform hexahedral mesh on $[0, 1]^3$.
- **`triangles(nx, ny, *, bounds=((0, 1), (0, 1))) -> (UnstructuredTopology, GeometryExpr)`**
  Structured 2D triangular mesh with boundary groups.
- **`tetrahedra(nx, ny, nz, *, bounds=((0, 1), (0, 1), (0, 1))) -> (UnstructuredTopology, GeometryExpr)`**
  Structured 3D tetrahedral mesh (6-tet Kuhn decomposition per cube).
- **`gmsh(filename) -> (UnstructuredTopology, GeometryExpr)`**
  Parse ASCII Gmsh `.msh` v2.2 or v4.1 files. Supports linear Line, Triangle, Quad, Tetrahedron, Hexahedron, and P2 Line elements; auto-detects ambient dimension and preserves physical volume and boundary groups.

## `nablafem.topology`

### `Topology` (abstract base)
- `.ndims`, `.space_dims`, `.nelems`
- `.element_ref(elem_idx) -> Reference`
- `.sample(scheme='gauss', degree=1) -> Sample`
- `.integral(expr, degree, scheme='gauss') -> Integral`
- `.integrate(expr, degree, scheme='gauss', arguments=None, **kw_arguments)`
- `.integrate_w(expr, degree, scheme='gauss', arguments=None, **kw_arguments)` — multiplies integrand by `JacobianExpr()`
- `.basis(basis_type='std', degree=1, continuity=None) -> BasisExpr`

### `RectilinearTopology(Topology)`
- `.geometry -> GeometryExpr`
- `.shape`, `.coords_1d`
- `.boundary -> BoundaryTopology` (groups: `'left'`, `'right'`, `'bottom'`, `'top'`, `'back'`, `'front'`)
- `.interfaces -> BoundaryTopology`
- `.refine(factor=2) -> RectilinearTopology`
- `.vertices_and_cells() -> (coords, cells, vtk_cell_type)`

### `UnstructuredTopology(Topology)`
- `.geometry -> GeometryExpr`
- `.coords`, `.elem_nodes`, `.elem_groups`
- `.boundary -> BoundaryTopology` (always includes `'boundary'` plus any physical/tagged groups)
- `.interfaces -> BoundaryTopology`
- `.vertices_and_cells() -> (coords, cells, vtk_cell_types)`

### `BoundaryTopology(Topology)`
- `.parent -> Topology`
- `.groups -> tuple[str, ...]`
- `bdy["left,right"] -> BoundaryTopology` — select one or more comma-separated groups (or sequence of names).

## `nablafem.element`

- Singletons: `POINT`, `LINE`, `SQUARE`, `CUBE`, `TRIANGLE`, `TETRAHEDRON`
- Classes: `Reference`, `PointReference`, `LineReference`, `HypercubeReference`, `TriangleReference`, `TetrahedronReference`
- Key methods on `Reference`: `.getpoints(scheme, degree)`, `.eval_basis(basis_type, degree, xi, deriv=0)`, `.local_nodes(degree)`, `.n_basis(basis_type, degree)`

## `nablafem.points`

- **`Points(coords, weights=None)`** — Immutable reference coordinates `(n_pts, ndims)` and optional weights `(n_pts,)`.
- **`point_quadrature()`**, **`gauss_hypercube(ndims, degree)`**, **`lobatto_hypercube(ndims, degree)`**, **`gauss_triangle(degree)`**, **`gauss_tetrahedron(degree)`**, **`uniform_hypercube(ndims, n_per_axis=2)`**

## `nablafem.transform`

- **`AffineTransform(linear, offset)`**, **`IsoparametricTransform(ref, degree, coords)`**, **`ComposedTransform(outer, inner)`**
- **`metric_det(jacobian)`**, **`physical_normal(parent_jac, ref_normal)`**, **`grad_to_physical(dN_dxi, jacobian)`**

## `nablafem.function`

### Core Types & Builders
- `TensorExpr` (base class supporting `+`, `-`, `*`, `/`, `**`, `@`, slicing, `.T`, `.sum()`, `.transpose()`, `.dot()`, `.grad(geom)`, `.derivative(arg)`, `__call__(**kwargs)`)
- `constant(value)`, `argument(name, shape)`, `zeros(shape)`, `kronecker(dim)`, `levi(dim)`
- `GeometryExpr(space_dims)`, `NormalExpr(space_dims)`, `JacobianExpr()`
- `BasisExpr` (`.vector(dim) -> VectorBasisExpr`), `dotarg(basis, arg)`
- `field_from_func(geom, func, shape=None)` — wrap a Python callable `f(x)` evaluated on physical coordinates

### Tensor, Calculus & DG Operators
- `einsum(spec, *operands)`, `dot(a, b, axes=None)`, `matmul(a, b)`, `outer(a, b)`, `inner(a, b)`, `trace(a)`, `transpose(expr, axes=None)`, `reduce_sum(expr, axis=None)`, `stack(operands, axis=0)`
- `grad(expr, geom)`, `symgrad(vec, geom)`, `div(vec, geom)`, `curl(vec, geom)`, `laplace(expr, geom)`, `norm2(expr)`
- `opposite(expr)`, `jump(expr)`, `mean(expr)`
- `derivative(expr, arg)`, `replace_arguments(expr, mapping)`

### Elementary Math (AD-enabled)
- `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `sinh`, `cosh`, `tanh`, `arctan`, `abs_`

## `nablafem.expression`

### `Namespace`
- `ns.define_for(geom_name, *, gradient='∇', normal='n', jacobians=('dV', 'dS'))`
- `ns.set_argshape(name, shape)` — explicitly register an argument shape if it cannot be inferred
- `ns.copy() -> Namespace`
- `ns.eval(text) -> TensorExpr` / `'expr' @ ns`

## `nablafem.sample`

### `Sample(topology, scheme='gauss', degree=1, points_per_elem=None)`
- `.npoints`, `.points_for(elem_idx)`
- `.eval(expr, arguments=None, **kw_arguments)`
- `.integrate(expr, arguments=None, *, backend=None, **kw_arguments)`
- `.integrate_w(expr, arguments=None, *, backend=None, **kw_arguments)`

### `Integral`
- `Integral.single(sample, expr)`
- `.shape`, `.ndim`, `.terms`, `.arguments_used()`
- `.derivative(arg) -> Integral` — differentiates all terms symbolically w.r.t. `arg`
- `.eval(arguments=None, *, backend=None, **kw_arguments)`
- Supports `+`, `-`, scalar `*` and `/`

## `nablafem.sparse` & `nablafem.matrix`

- `SparseMatrixCOO(shape)` — `.add_block(row_idx, col_idx, block)`, `.to_scipy_csr()`, `.to_dense()`
- `add_vector_block(target, idx, block)`, `from_dense(arr)`, `concat_sparse_blocks(blocks)`
- `matrix.set_backend('scipy' | 'numpy' | 'auto')`, `matrix.get_backend()`
- `matrix.from_scipy(mat, backend=None)`, `matrix.from_array(mat, backend=None)`
- `Matrix`: `.shape`, `.toarray()`, `.matvec(x)`, `.submatrix(rows, cols)`, `.solve(rhs, solver='direct', ...)`, `.solve_constrained(rhs, constrain=None, ...)`
- Backends: `ScipyMatrix` (`'direct'`, `'cg'`, `'gmres'`), `NumpyMatrix` (`'direct'`, `'lstsq'`)

## `nablafem.solver`

- **`solve_linear(target, residual, *, constrain=None, arguments=None, solver='direct', backend=None, **solver_kwargs)`**
- **`newton(target, residual, *, lhs0=None, constrain=None, arguments=None, tol=1e-10, maxiter=30, linesearch=True, solver='direct', backend=None, verbose=False, **solver_kwargs)`**
- **`optimize(target, functional, *, droptol=None, lhs0=None, constrain=None, arguments=None, tol=1e-10, maxiter=30, linesearch=True, solver='direct', backend=None, **solver_kwargs)`**
- **`theta_method(target, residual, inertia, *, timestep, lhs0, theta=0.5, nsteps=None, constrain=None, arguments=None, tol=1e-10, maxiter=25, solver='direct', backend=None)`** — yields solution vector after each time step
- **`impliciteuler(...)`** — convenience wrapper around `theta_method(..., theta=1.0)`

## `nablafem.export`

- **`to_vtu(filename, topology, point_data=None, *, arguments=None, cell_data=None) -> Path`**
  Writes an ASCII VTK UnstructuredGrid (`.vtu`) file. `point_data` accepts either NumPy arrays or symbolic `TensorExpr`s evaluated at corner vertices; 2D vectors are zero-padded to 3D for ParaView.
- **`save_csv(filename, columns) -> Path`**
  Writes equal-length 1D columns to CSV.

## `nablafem.visualize`

- **`plot_mesh(topology, ax=None, *, alpha=1.0, linewidth=0.5, color='k', **kw) -> Axes`**
  Wireframe plot of a 2D mesh.
- **`plot_boundary_groups(topology, ax=None, *, cmap='tab10', **kw) -> Axes`**
  Colour-coded boundary groups for a 2D/3D topology.
- **`plot_field(topology, expr, arguments=None, ax=None, *, cmap='viridis', shading='gouraud', **kw) -> Axes`**
  Plot a scalar field evaluated on a 2D topology.

## `nablafem.numeric`

- `as_float_array`, `as_int_array`, `kronecker_delta`, `levi_civita`, `gauss_legendre_unit`, `gauss_jacobi_unit`, `gauss_lobatto_unit`, `equispaced_1d`, `lagrange_1d`, `bernstein_1d`, `bspline_1d`, `multi_indices`, `simplex_equispaced_nodes`, `kron_all`

## `nablafem.unit`

- `Quantity(value, dim)` — supports arithmetic, `.in_units(unit)`, `.is_dimensionless`
- `SI` — attribute access (`SI.m`, `SI.mm`, `SI.N`, `SI.Pa`, `SI.kPa`, `SI.MPa`, `SI.J`, `SI.W`, `SI.s`, `SI.kg`, `SI.K`, `SI.V`, `SI.A`, `SI.Hz`, ...)
- `create(*specs) -> tuple[Quantity, ...]`
- `parse_unit(spec) -> Quantity`