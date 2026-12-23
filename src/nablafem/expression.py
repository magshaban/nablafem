"""Einstein-notation weak-form parser and Namespace (supporting v1 and v2 styles)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import function as fn
from .function import Argument, BasisDotArg, BasisExpr, JacobianExpr, TensorExpr, VectorBasisExpr


@dataclass
class _IndexedExpr:
    """A TensorExpr paired with its Einstein index labels (one char per axis).

    Numeric index characters (e.g. '0', '1') have already been sliced out.
    """

    expr: TensorExpr
    indices: Tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != self.expr.ndim:
            raise ValueError(
                f"Index count mismatch: {len(self.indices)} indices {self.indices} "
                f"for tensor shape {self.expr.shape}"
            )


def _contract_self(ie: _IndexedExpr) -> _IndexedExpr:
    """Contract any repeated index inside a single tensor (e.g. A_ii -> trace(A))."""
    seen: Dict[str, int] = {}
    repeated = set()
    for ch in ie.indices:
        if ch in seen:
            repeated.add(ch)
        seen[ch] = seen.get(ch, 0) + 1
    if not repeated:
        return ie
    in_sub = "".join(ie.indices)
    out_sub = "".join(ch for ch in dict.fromkeys(ie.indices) if ch not in repeated)
    return _IndexedExpr(fn.einsum(f"{in_sub}->{out_sub}", ie.expr), tuple(out_sub))


def _multiply_indexed(a: _IndexedExpr, b: _IndexedExpr) -> _IndexedExpr:
    """Multiply two indexed tensors with automatic Einstein summation on repeated indices."""
    a = _contract_self(a)
    b = _contract_self(b)

    if not a.indices and not b.indices:
        return _IndexedExpr(a.expr * b.expr, ())

    # Fast path for sparse Basis * Argument contraction -> BasisDotArg!
    if (
        isinstance(b.expr, Argument)
        and b.expr.ndim == 1
        and len(b.indices) == 1
        and b.indices[0] in a.indices
        and a.indices.index(b.indices[0]) == 0
    ):
        return _IndexedExpr(fn.dotarg(a.expr, b.expr), a.indices[1:])
    if (
        isinstance(a.expr, Argument)
        and a.expr.ndim == 1
        and len(a.indices) == 1
        and a.indices[0] in b.indices
        and b.indices.index(a.indices[0]) == 0
    ):
        return _IndexedExpr(fn.dotarg(b.expr, a.expr), b.indices[1:])

    if not a.indices:
        return _IndexedExpr(a.expr * b.expr, b.indices)
    if not b.indices:
        return _IndexedExpr(a.expr * b.expr, a.indices)

    # Check shared indices (Einstein contraction)
    set_a = set(a.indices)
    set_b = set(b.indices)
    shared = set_a & set_b
    out_indices = tuple(
        ch for ch in (a.indices + b.indices)
        if ch not in shared
    )
    # Remove any duplicates just in case
    out_indices = tuple(dict.fromkeys(out_indices))
    in_a = "".join(a.indices)
    in_b = "".join(b.indices)
    out_s = "".join(out_indices)
    return _IndexedExpr(fn.einsum(f"{in_a},{in_b}->{out_s}", a.expr, b.expr), out_indices)


def _add_indexed(a: _IndexedExpr, b: _IndexedExpr, sub: bool = False) -> _IndexedExpr:
    """Add or subtract two indexed tensors, aligning index order."""
    a = _contract_self(a)
    b = _contract_self(b)
    if a.indices == b.indices:
        return _IndexedExpr(a.expr - b.expr if sub else a.expr + b.expr, a.indices)
    if set(a.indices) != set(b.indices):
        raise ValueError(
            f"Incompatible free indices in {'subtraction' if sub else 'addition'}: "
            f"{a.indices} vs {b.indices}"
        )
    perm = tuple(b.indices.index(ch) for ch in a.indices)
    b_aligned = fn.transpose(b.expr, perm)
    return _IndexedExpr(a.expr - b_aligned if sub else a.expr + b_aligned, a.indices)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<NUM>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    | (?P<GRADOP>∇)
    | (?P<POW>\*\*)
    | (?P<ARG>\?[A-Za-z_][A-Za-z0-9_]*)
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<OP>[+\-*/^(),])
    """,
    re.VERBOSE,
)

# Note: subscript syntax like `u_i`, `u_i_,j`, `ubasis_n,i`, `delta_ij` is parsed cleanly from IDENT + optional `,idx`


@dataclass
class _Tok:
    kind: str
    value: str


def _tokenize(text: str) -> List[_Tok]:
    tokens: List[_Tok] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise SyntaxError(f"Unexpected character {text[pos]!r} at position {pos} in expression {text!r}")
        pos = m.end()
        kind = m.lastgroup
        assert kind is not None
        if kind == "WS":
            continue
        tokens.append(_Tok(kind, m.group()))
    return tokens


_BUILTIN_FUNCS: Dict[str, Callable[[TensorExpr], TensorExpr]] = {
    "sin": fn.sin,
    "cos": fn.cos,
    "tan": fn.tan,
    "exp": fn.exp,
    "log": fn.log,
    "sqrt": fn.sqrt,
    "sinh": fn.sinh,
    "cosh": fn.cosh,
    "tanh": fn.tanh,
    "arctan": fn.arctan,
    "abs": fn.abs_,
    "jump": fn.jump,
    "mean": fn.mean,
    "opposite": fn.opposite,
    "norm2": fn.norm2,
    "trace": fn.trace,
}

_BUILTIN_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _split_var_and_indices(token: str, known_names: set[str]) -> Tuple[str, str]:
    """Split an identifier like 'ubasis_n' or 'stress_ij' into (base_name, index_str)."""
    if token in known_names or token in _BUILTIN_FUNCS or token in _BUILTIN_CONSTS:
        return token, ""
    if "_" in token:
        # Try longest prefix matching a known name
        parts = token.split("_")
        for k in range(len(parts) - 1, 0, -1):
            base = "_".join(parts[:k])
            if base in known_names:
                idx = "".join(parts[k:])
                return base, idx
        # Fallback: split at last underscore
        base, idx = token.rsplit("_", 1)
        return base, idx
    return token, ""


class _Parser:
    def __init__(self, text: str, ns: "Namespace") -> None:
        self.text = text
        self.ns = ns
        self.tokens = _tokenize(text)
        self.pos = 0
        self.arg_shapes_hint: Dict[str, Tuple[int, ...]] = {}

    def peek(self, offset: int = 0) -> Optional[_Tok]:
        i = self.pos + offset
        if 0 <= i < len(self.tokens):
            return self.tokens[i]
        return None

    def consume(self) -> _Tok:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, value: str) -> _Tok:
        tok = self.peek()
        if tok is None or tok.value != value:
            got = tok.value if tok else "EOF"
            raise SyntaxError(f"Expected {value!r}, got {got!r} in {self.text!r}")
        return self.consume()

    def parse(self) -> _IndexedExpr:
        if not self.tokens:
            raise SyntaxError("Empty expression")
        res = self.parse_add()
        if self.pos < len(self.tokens):
            raise SyntaxError(f"Unexpected trailing token {self.tokens[self.pos].value!r} in {self.text!r}")
        return _contract_self(res)

    def parse_add(self) -> _IndexedExpr:
        left = self.parse_mul()
        while True:
            tok = self.peek()
            if tok and tok.kind == "OP" and tok.value in ("+", "-"):
                op = self.consume().value
                right = self.parse_mul()
                left = _add_indexed(left, right, sub=(op == "-"))
            else:
                break
        return left

    def _starts_primary(self, tok: Optional[_Tok]) -> bool:
        if tok is None:
            return False
        if tok.kind in ("NUM", "IDENT", "ARG", "GRADOP"):
            return True
        if tok.kind == "OP" and tok.value == "(":
            return True
        return False

    def parse_mul(self) -> _IndexedExpr:
        left = self.parse_unary()
        while True:
            tok = self.peek()
            if tok and tok.kind == "OP" and tok.value == "*":
                self.consume()
                right = self.parse_unary()
                left = _multiply_indexed(left, right)
            elif tok and tok.kind == "OP" and tok.value == "/":
                self.consume()
                right = self.parse_unary()
                if right.indices:
                    raise ValueError(f"Cannot divide by non-scalar indexed expression {right.indices}")
                left = _IndexedExpr(left.expr / right.expr, left.indices)
            elif self._starts_primary(tok):
                # Implicit multiplication (Einstein juxtaposition, e.g. 'u_,i v_,i dV')
                right = self.parse_unary()
                left = _multiply_indexed(left, right)
            else:
                break
        return left

    def parse_unary(self) -> _IndexedExpr:
        tok = self.peek()
        if tok and tok.kind == "OP" and tok.value == "+":
            self.consume()
            return self.parse_unary()
        if tok and tok.kind == "OP" and tok.value == "-":
            self.consume()
            inner = self.parse_unary()
            return _IndexedExpr(-inner.expr, inner.indices)
        return self.parse_pow()

    def parse_pow(self) -> _IndexedExpr:
        base = self.parse_primary()
        tok = self.peek()
        if tok and (tok.kind == "POW" or (tok.kind == "OP" and tok.value == "^")):
            self.consume()
            exp = self.parse_unary()
            if exp.indices:
                raise ValueError("Exponent must be scalar")
            return _IndexedExpr(base.expr ** exp.expr, base.indices)
        return base

    def _resolve_indexed_lookup(self, raw_expr: TensorExpr, idx_str: str) -> _IndexedExpr:
        """Apply numeric slicing and attach symbolic Einstein index letters."""
        expr = raw_expr
        if not idx_str:
            return _IndexedExpr(expr, ())
        if len(idx_str) != expr.ndim:
            raise ValueError(
                f"Index string {idx_str!r} (len {len(idx_str)}) does not match shape {expr.shape}"
            )
        slice_items: List[Any] = []
        free_indices: List[str] = []
        has_int = False
        for ch in idx_str:
            if ch.isdigit():
                slice_items.append(int(ch))
                has_int = True
            else:
                slice_items.append(slice(None))
                free_indices.append(ch)
        if has_int:
            expr = expr[tuple(slice_items)]
        return _IndexedExpr(expr, tuple(free_indices))

    def _apply_grad(self, ie: _IndexedExpr, grad_idx: str) -> _IndexedExpr:
        geom = self.ns._get_geometry()
        for ch in grad_idx:
            g_expr = fn.grad(ie.expr, geom)
            if ch.isdigit():
                idx = int(ch)
                sl = (slice(None),) * (g_expr.ndim - 1) + (idx,)
                ie = _IndexedExpr(g_expr[sl], ie.indices)
            else:
                ie = _IndexedExpr(g_expr, ie.indices + (ch,))
        return ie

    def _parse_arg_token(self, raw: str) -> _IndexedExpr:
        known_args = set(self.ns._arg_shapes.keys())
        name, idx_str = _split_var_and_indices(raw[1:], known_args)
        # Check if shape is known from namespace or inferred
        if name in self.ns._arg_shapes:
            shape = self.ns._arg_shapes[name]
        else:
            # Infer shape lazily from neighbor tokens?
            shape = self._infer_arg_shape(idx_str)
        arg_expr = Argument(name, shape)
        return self._resolve_indexed_lookup(arg_expr, idx_str)

    def _infer_arg_shape(self, idx_str: str) -> Tuple[int, ...]:
        """Scan remaining/preceding tokens to match index letter against a known variable."""
        dims: List[int] = []
        for ch in idx_str:
            found: Optional[int] = None
            for tok in self.tokens:
                if tok.kind == "IDENT":
                    base, sub = _split_var_and_indices(tok.value, self.ns._known_names())
                    if base in self.ns._values and ch in sub:
                        val = self.ns._values[base]
                        if isinstance(val, TensorExpr) and len(sub) == val.ndim:
                            found = val.shape[sub.index(ch)]
                            break
            if found is None:
                raise KeyError(
                    f"Cannot infer shape for unknown argument index {ch!r}; "
                    f"specify it with ns.argshapes or define the matching basis first"
                )
            dims.append(found)
        return tuple(dims)

    def parse_primary(self) -> _IndexedExpr:
        tok = self.peek()
        if tok is None:
            raise SyntaxError(f"Unexpected end of expression in {self.text!r}")

        if tok.kind == "NUM":
            self.consume()
            return _IndexedExpr(fn.Constant(float(tok.value)), ())

        if tok.kind == "OP" and tok.value == "(":
            self.consume()
            inner = self.parse_add()
            self.expect(")")
            # Allow trailing gradient subscript: (u + v)_,i
            if self.peek() and self.peek().value == ",":  # type: ignore[union-attr]
                self.consume()
                g_tok = self.consume()
                inner = self._apply_grad(inner, g_tok.value)
            return inner

        if tok.kind == "GRADOP":
            # v2 gradient operator: ∇_i(expr)
            self.consume()
            nxt = self.peek()
            grad_idx = ""
            if nxt and nxt.kind == "IDENT" and nxt.value.startswith("_"):
                grad_idx = self.consume().value[1:]
            else:
                raise SyntaxError(f"Expected subscript after ∇ (e.g. ∇_i(u)) in {self.text!r}")
            self.expect("(")
            inner = self.parse_add()
            self.expect(")")
            return self._apply_grad(inner, grad_idx)

        if tok.kind == "ARG":
            self.consume()
            ie = self._parse_arg_token(tok.value)
            if self.peek() and self.peek().value == ",":  # type: ignore[union-attr]
                self.consume()
                g_tok = self.consume()
                ie = self._apply_grad(ie, g_tok.value)
            return ie

        if tok.kind == "IDENT":
            raw = self.consume().value
            # Special v2 function call: grad_i(u), div(u), symgrad_ij(u), etc.
            _func_names = set(_BUILTIN_FUNCS.keys()) | {"grad", "div", "symgrad", "curl", "laplace"}
            if self.peek() and self.peek().value == "(":  # type: ignore[union-attr]
                base, idx_str = _split_var_and_indices(raw, _func_names)
                if base in _func_names:
                    self.consume()  # '('
                    arg_expr = self.parse_add()
                    self.expect(")")
                    geom = self.ns._get_geometry()
                    if base == "grad":
                        return self._apply_grad(arg_expr, idx_str) if idx_str else _IndexedExpr(fn.grad(arg_expr.expr, geom), arg_expr.indices)
                    if base == "div":
                        return _IndexedExpr(fn.div(arg_expr.expr, geom), ())
                    if base == "symgrad":
                        sg = fn.symgrad(arg_expr.expr, geom)
                        return self._resolve_indexed_lookup(sg, idx_str) if idx_str else _IndexedExpr(sg, ())
                    if base == "curl":
                        c = fn.curl(arg_expr.expr, geom)
                        return self._resolve_indexed_lookup(c, idx_str) if idx_str else _IndexedExpr(c, ())
                    if base == "laplace":
                        return _IndexedExpr(fn.laplace(arg_expr.expr, geom), arg_expr.indices)
                    res = _BUILTIN_FUNCS[base](arg_expr.expr)
                    return _IndexedExpr(res, arg_expr.indices)

            if raw in _BUILTIN_CONSTS:
                return _IndexedExpr(fn.Constant(_BUILTIN_CONSTS[raw]), ())

            base, idx_str = _split_var_and_indices(raw, self.ns._known_names())
            if base in self.ns._jacobians:
                return _IndexedExpr(JacobianExpr(), ())
            if base not in self.ns._values:
                raise NameError(f"Unknown symbol {base!r} (from {raw!r}) in expression {self.text!r}")
            val = self.ns._values[base]
            ie = self._resolve_indexed_lookup(val, idx_str)
            # Check for trailing gradient comma notation: u_,i or ubasis_n,i
            if self.peek() and self.peek().value == ",":  # type: ignore[union-attr]
                self.consume()
                g_tok = self.consume()
                if g_tok.kind not in ("IDENT", "NUM"):
                    raise SyntaxError(f"Invalid gradient index {g_tok.value!r} in {self.text!r}")
                ie = self._apply_grad(ie, g_tok.value)
            return ie

        raise SyntaxError(f"Unexpected token {tok.value!r} in expression {self.text!r}")


class Namespace:
    """Symbolic namespace for Einstein-notation weak forms.

    Supports both Nutils v7 v1-style and v2-style expressions::

        ns = Namespace()
        ns.x = geom
        ns.define_for('x', jacobians=('dV', 'dS'))
        ns.basis = topo.basis('std', degree=1)
        ns.u = 'basis_n ?lhs_n'
        ns.v = 'basis_n'
        weak = 'u_,i v_,i dV' @ ns          # or '∇_i(u) ∇_i(v) dV' @ ns
    """

    def __init__(self, *, fallback_length: int = 0) -> None:
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_arg_shapes", {})
        object.__setattr__(self, "_geometry_name", None)
        object.__setattr__(self, "_jacobians", set())
        object.__setattr__(self, "_normal_name", None)
        object.__setattr__(self, "fallback_length", fallback_length)

    def _known_names(self) -> set[str]:
        return set(self._values.keys()) | set(self._jacobians)

    def _get_geometry(self) -> TensorExpr:
        if self._geometry_name is not None and self._geometry_name in self._values:
            return self._values[self._geometry_name]
        if "x" in self._values:
            return self._values["x"]
        raise ValueError("No geometry defined in Namespace; set ns.x = geom and call ns.define_for('x', ...)")

    def define_for(
        self,
        geom_name: str,
        *,
        gradient: str = "∇",
        normal: Optional[str] = "n",
        jacobians: Sequence[str] = ("dV", "dS"),
    ) -> "Namespace":
        """Register geometry variable name and Jacobian tokens ('dV', 'dS') for this namespace."""
        object.__setattr__(self, "_geometry_name", geom_name)
        if normal is not None:
            object.__setattr__(self, "_normal_name", normal)
        object.__setattr__(self, "_jacobians", set(jacobians))
        if geom_name in self._values:
            geom = self._values[geom_name]
            d = geom.shape[0]
            if normal is not None and normal not in self._values:
                self._values[normal] = fn.NormalExpr(d)
            if "δ" not in self._values:
                self._values["δ"] = fn.kronecker(d)
            if "delta" not in self._values:
                self._values["delta"] = fn.kronecker(d)
            if d in (2, 3) and "ε" not in self._values:
                self._values["ε"] = fn.levi(d)
        return self

    def set_argshape(self, name: str, shape: Tuple[int, ...]) -> None:
        self._arg_shapes[name] = tuple(shape)

    def copy(self) -> "Namespace":
        new_ns = Namespace(fallback_length=self.fallback_length)
        object.__setattr__(new_ns, "_values", dict(self._values))
        object.__setattr__(new_ns, "_arg_shapes", dict(self._arg_shapes))
        object.__setattr__(new_ns, "_geometry_name", self._geometry_name)
        object.__setattr__(new_ns, "_jacobians", set(self._jacobians))
        object.__setattr__(new_ns, "_normal_name", self._normal_name)
        return new_ns

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, str):
            # Support indexed LHS names like ns.stress_ij = '...'
            parsed = self.eval_indexed(value)
            if "_" in name and name not in self._values:
                base, idx_str = name.rsplit("_", 1)
                if len(idx_str) == parsed.expr.ndim and set(idx_str) == set(parsed.indices):
                    perm = tuple(parsed.indices.index(ch) for ch in idx_str)
                    expr = fn.transpose(parsed.expr, perm)
                    self._values[base] = expr
                    return
            self._values[name] = parsed.expr
        elif isinstance(value, TensorExpr):
            self._values[name] = value
            # Auto-populate kronecker/levi helpers when setting 'x'
            if name == "x" and value.ndim == 1:
                d = value.shape[0]
                if self._geometry_name is None:
                    object.__setattr__(self, "_geometry_name", "x")
                self._values.setdefault("delta", fn.kronecker(d))
                self._values.setdefault("δ", fn.kronecker(d))
                self._values.setdefault("dV", JacobianExpr())
                self._values.setdefault("dS", JacobianExpr())
                self._jacobians.update(("dV", "dS"))
                if d in (2, 3):
                    self._values.setdefault("ε", fn.levi(d))
        else:
            self._values[name] = fn.ensure_expr(value)

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(f"Namespace has no attribute {name!r}")

    def eval_indexed(self, text: str) -> _IndexedExpr:
        return _Parser(text, self).parse()

    def eval(self, text: str) -> TensorExpr:
        return self.eval_indexed(text).expr

    def __rmatmul__(self, text: str) -> TensorExpr:
        if not isinstance(text, str):
            return NotImplemented
        return self.eval(text)

    def __repr__(self) -> str:
        keys = ", ".join(sorted(self._values.keys()))
        return f"Namespace({keys})"
