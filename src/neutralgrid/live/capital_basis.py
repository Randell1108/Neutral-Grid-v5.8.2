"""Canonical capital-basis contract for sizing, backtest, live, and certificates."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any, Mapping

CAPITAL_BASIS_VERSION = "capital_basis_v1"


class CapitalBasisError(ValueError):
    pass


def _decimal(value: Any, field: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise CapitalBasisError(f"{field} must be a finite decimal")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CapitalBasisError(f"{field} is not a decimal") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise CapitalBasisError(f"{field} must be positive and finite")
    return parsed


@dataclass(frozen=True)
class CapitalBasis:
    capital_base_usdt: Decimal
    capital_fraction: Decimal
    deploy_margin_usdt: Decimal
    version: str = CAPITAL_BASIS_VERSION

    @classmethod
    def from_values(
        cls,
        *,
        capital_base_usdt: Any,
        capital_fraction: Any,
        deploy_margin_usdt: Any | None = None,
        version: str = CAPITAL_BASIS_VERSION,
    ) -> "CapitalBasis":
        base = _decimal(capital_base_usdt, "capital_base_usdt")
        fraction = _decimal(capital_fraction, "capital_fraction")
        if fraction > 1:
            raise CapitalBasisError("capital_fraction must be <= 1")
        margin = (
            _decimal(deploy_margin_usdt, "deploy_margin_usdt")
            if deploy_margin_usdt is not None
            else base * fraction
        )
        basis = cls(base, fraction, margin, version)
        basis.validate()
        return basis

    def expected_margin(self) -> Decimal:
        return self.capital_base_usdt * self.capital_fraction

    def validate(self, *, absolute_tolerance_usdt: Decimal = Decimal("0.000001")) -> None:
        if not self.version:
            raise CapitalBasisError("capital_basis_version is required")
        expected = self.expected_margin()
        residual = abs(self.deploy_margin_usdt - expected)
        if residual > absolute_tolerance_usdt:
            raise CapitalBasisError(
                "deploy_margin_usdt does not equal capital_base_usdt * capital_fraction: "
                f"observed={self.deploy_margin_usdt}, expected={expected}, residual={residual}"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "capital_basis_version": self.version,
            "capital_base_usdt": str(self.capital_base_usdt),
            "capital_fraction": str(self.capital_fraction),
            "deploy_margin_usdt": str(self.deploy_margin_usdt),
        }


def load_capital_basis_map(path: Path) -> dict[str, CapitalBasis]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise CapitalBasisError("capital-basis JSON must be a non-empty object")
    result: dict[str, CapitalBasis] = {}
    for symbol, values in raw.items():
        if not isinstance(values, dict):
            raise CapitalBasisError(f"capital basis for {symbol} must be an object")
        result[str(symbol).upper()] = CapitalBasis.from_values(
            capital_base_usdt=values.get("capital_base_usdt"),
            capital_fraction=values.get("capital_fraction"),
            deploy_margin_usdt=values.get("deploy_margin_usdt"),
            version=str(values.get("capital_basis_version", CAPITAL_BASIS_VERSION)),
        )
    return result


def assert_stage_match(
    expected: CapitalBasis,
    observed: CapitalBasis,
    *,
    stage: str,
    absolute_tolerance_usdt: Decimal = Decimal("0.000001"),
) -> None:
    if expected.to_dict() != observed.to_dict():
        exp = expected.to_dict()
        obs = observed.to_dict()
        differing = {key: (exp[key], obs.get(key)) for key in exp if exp[key] != obs.get(key)}
        raise CapitalBasisError(f"capital basis mismatch at {stage}: {differing}")

