"""Lightweight SI physical unit support for nablafem."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

# Base dimension exponents: (m, s, kg, K, A, mol, cd)
DimTuple = Tuple[int, int, int, int, int, int, int]

_BASE_UNITS: Dict[str, DimTuple] = {
    "m": (1, 0, 0, 0, 0, 0, 0),
    "s": (0, 1, 0, 0, 0, 0, 0),
    "kg": (0, 0, 1, 0, 0, 0, 0),
    "K": (0, 0, 0, 1, 0, 0, 0),
    "A": (0, 0, 0, 0, 1, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1, 0),
    "cd": (0, 0, 0, 0, 0, 0, 1),
}

_ZERO_DIM: DimTuple = (0, 0, 0, 0, 0, 0, 0)

_PREFIXES: Dict[str, float] = {
    "G": 1e9,
    "M": 1e6,
    "k": 1e3,
    "d": 1e-1,
    "c": 1e-2,
    "m": 1e-3,
    "u": 1e-6,
    "μ": 1e-6,
    "n": 1e-9,
}


@dataclass(frozen=True)
class Quantity:
    """Scalar value carrying SI base-unit dimensions."""

    value: float
    dim: DimTuple = _ZERO_DIM

    def __float__(self) -> float:
        return float(self.value)

    def __repr__(self) -> str:
        names = ("m", "s", "kg", "K", "A", "mol", "cd")
        parts = []
        for n, e in zip(names, self.dim):
            if e == 1:
                parts.append(n)
            elif e != 0:
                parts.append(f"{n}^{e}")
        unit_str = "*".join(parts)
        return f"{self.value:g} {unit_str}" if unit_str else f"{self.value:g}"

    def _check_same_dim(self, other: "Quantity") -> None:
        if self.dim != other.dim:
            raise ValueError(f"Incompatible dimensions: {self} vs {other}")

    def __add__(self, other: object) -> "Quantity":
        if isinstance(other, Quantity):
            self._check_same_dim(other)
            return Quantity(self.value + other.value, self.dim)
        if self.dim == _ZERO_DIM and isinstance(other, (int, float)):
            return Quantity(self.value + float(other), _ZERO_DIM)
        return NotImplemented

    def __radd__(self, other: object) -> "Quantity":
        return self.__add__(other)

    def __sub__(self, other: object) -> "Quantity":
        if isinstance(other, Quantity):
            self._check_same_dim(other)
            return Quantity(self.value - other.value, self.dim)
        if self.dim == _ZERO_DIM and isinstance(other, (int, float)):
            return Quantity(self.value - float(other), _ZERO_DIM)
        return NotImplemented

    def __rsub__(self, other: object) -> "Quantity":
        if self.dim == _ZERO_DIM and isinstance(other, (int, float)):
            return Quantity(float(other) - self.value, _ZERO_DIM)
        return NotImplemented

    def __mul__(self, other: object) -> "Quantity":
        if isinstance(other, Quantity):
            dim = tuple(a + b for a, b in zip(self.dim, other.dim))
            return Quantity(self.value * other.value, dim)  # type: ignore[arg-type]
        if isinstance(other, (int, float)):
            return Quantity(self.value * float(other), self.dim)
        return NotImplemented

    def __rmul__(self, other: object) -> "Quantity":
        return self.__mul__(other)

    def __truediv__(self, other: object) -> "Quantity":
        if isinstance(other, Quantity):
            dim = tuple(a - b for a, b in zip(self.dim, other.dim))
            return Quantity(self.value / other.value, dim)  # type: ignore[arg-type]
        if isinstance(other, (int, float)):
            return Quantity(self.value / float(other), self.dim)
        return NotImplemented

    def __rtruediv__(self, other: object) -> "Quantity":
        if isinstance(other, (int, float)):
            dim = tuple(-a for a in self.dim)
            return Quantity(float(other) / self.value, dim)  # type: ignore[arg-type]
        return NotImplemented

    def __pow__(self, exponent: int) -> "Quantity":
        if not isinstance(exponent, int):
            raise ValueError("Unit exponents must be integers")
        dim = tuple(a * exponent for a in self.dim)
        return Quantity(self.value ** exponent, dim)  # type: ignore[arg-type]

    def __neg__(self) -> "Quantity":
        return Quantity(-self.value, self.dim)

    def in_units(self, unit: "Quantity") -> float:
        """Convert this quantity to a scalar value in the given unit."""
        self._check_same_dim(unit)
        return self.value / unit.value

    @property
    def is_dimensionless(self) -> bool:
        return self.dim == _ZERO_DIM


def _make_si_table() -> Dict[str, Quantity]:
    table: Dict[str, Quantity] = {
        name: Quantity(1.0, dim) for name, dim in _BASE_UNITS.items()
    }
    m, s, kg, K, A = table["m"], table["s"], table["kg"], table["K"], table["A"]
    table["g"] = Quantity(1e-3, kg.dim)
    table["N"] = kg * m / (s ** 2)
    table["Pa"] = table["N"] / (m ** 2)
    table["J"] = table["N"] * m
    table["W"] = table["J"] / s
    table["Hz"] = 1.0 / s
    table["V"] = table["W"] / A
    table["C"] = A * s
    table["Ohm"] = table["V"] / A
    table["bar"] = 1e5 * table["Pa"]
    table["hour"] = 3600.0 * s
    table["min"] = 60.0 * s
    # Prefixed variants
    for base_name in ("m", "s", "g", "N", "Pa", "J", "W", "Hz", "V"):
        base_q = table[base_name]
        for pref, factor in _PREFIXES.items():
            key = pref + base_name
            if key not in table:
                table[key] = factor * base_q
    return table


_SI_TABLE = _make_si_table()


def parse_unit(spec: str) -> Quantity:
    """Parse a simple unit string such as 'm', 'mm', 'kPa', 'kg*m/s^2'."""
    token = spec.strip()
    if not token:
        return Quantity(1.0, _ZERO_DIM)
    if token in _SI_TABLE:
        return _SI_TABLE[token]

    # Split numerator / denominator by '/'
    if "/" in token:
        num_str, den_str = token.split("/", 1)
        return parse_unit(num_str) / parse_unit(den_str)

    result = Quantity(1.0, _ZERO_DIM)
    for factor in token.split("*"):
        factor = factor.strip()
        if not factor:
            continue
        if "^" in factor:
            base, exp_s = factor.split("^", 1)
            result = result * (parse_unit(base) ** int(exp_s))
        else:
            try:
                result = result * float(factor)
            except ValueError as exc:
                raise KeyError(f"Unknown unit token: {factor!r}") from exc
    return result


class _SINamespace:
    """Attribute access to SI units (e.g. SI.m, SI.mm, SI.MPa)."""

    def __getattr__(self, name: str) -> Quantity:
        if name in _SI_TABLE:
            return _SI_TABLE[name]
        raise AttributeError(f"Unknown SI unit: {name!r}")

    def __call__(self, spec: str) -> Quantity:
        return parse_unit(spec)


SI = _SINamespace()


def create(*specs: str) -> Tuple[Quantity, ...]:
    """Return tuple of Quantity objects for the given unit strings."""
    return tuple(parse_unit(s) for s in specs)
