"""Schema contracts for the loan dataset.

A contract declares what a trustworthy loan table looks like: columns, their
semantic kind, nullability, numeric ranges and categorical vocabularies. It is
applied to the raw input (to detect dirt), to the cleaned output (to prove the
result is trustworthy), and later to Task-2 feature-engineering artifacts
(which may add columns but must keep the identifier and the label).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

KIND_ID = "id"
KIND_LABEL = "label"
KIND_NUMERIC = "numeric"
KIND_CATEGORICAL = "categorical"

KINDS = (KIND_ID, KIND_LABEL, KIND_NUMERIC, KIND_CATEGORICAL)

EDUCATION_VALUES = frozenset({"PhD", "Master's", "Bachelor's", "High School"})
EMPLOYMENT_VALUES = frozenset({"Full-time", "Part-time", "Self-employed", "Unemployed"})
MARITAL_VALUES = frozenset({"Single", "Married", "Divorced"})
YES_NO_VALUES = frozenset({"Yes", "No"})
LOAN_PURPOSE_VALUES = frozenset({"Home", "Auto", "Education", "Business", "Other"})
LOAN_TERM_VALUES = frozenset({12.0, 24.0, 36.0, 48.0, 60.0})


@dataclass(frozen=True)
class ColumnSpec:
    """Expected shape of one column."""

    name: str
    kind: str
    nullable: bool = False
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: frozenset[str] | None = None
    allowed_numeric: frozenset[float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown column kind {self.kind!r} for {self.name!r}")


@dataclass(frozen=True)
class SchemaContract:
    """A named collection of column specifications."""

    name: str
    columns: tuple[ColumnSpec, ...]
    id_col: str | None = None
    label_col: str | None = None
    allow_extra: bool = True

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.columns)

    @property
    def spec_map(self) -> dict[str, ColumnSpec]:
        return {spec.name: spec for spec in self.columns}


@dataclass(frozen=True)
class Violation:
    column: str | None
    rule: str
    severity: str  # "error" | "warning"
    count: int
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "rule": self.rule,
            "severity": self.severity,
            "count": self.count,
            "details": self.details,
        }


@dataclass
class ValidationReport:
    contract: str
    n_rows: int
    violations: list[Violation] = field(default_factory=list)

    def add(self, violation: Violation) -> None:
        self.violations.append(violation)

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, Any]:
        by_column: dict[str, list[dict[str, Any]]] = {}
        for violation in self.violations:
            by_column.setdefault(violation.column or "<table>", []).append(violation.to_dict())
        return {
            "contract": self.contract,
            "n_rows": self.n_rows,
            "passed": self.passed,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "violations": [v.to_dict() for v in self.violations],
            "by_column": by_column,
        }


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _examples(values: Iterable[Any], limit: int = 5) -> str:
    unique = sorted({str(v) for v in values})
    shown = unique[:limit]
    suffix = f" (+{len(unique) - limit} more)" if len(unique) > limit else ""
    return ", ".join(shown) + suffix


def validate_contract(df: pd.DataFrame, contract: SchemaContract) -> ValidationReport:
    """Check ``df`` against ``contract`` and collect every violation.

    The function never mutates ``df`` and never raises on bad data: callers
    decide how strict to be based on ``report.passed``.
    """
    report = ValidationReport(contract=contract.name, n_rows=int(len(df)))
    present = set(df.columns)

    for spec in contract.columns:
        if spec.name not in present:
            report.add(Violation(spec.name, "missing_column", "error", 1, "required column is absent"))
            continue

        series = df[spec.name]
        null_count = int(series.isna().sum())
        if null_count and not spec.nullable:
            report.add(Violation(spec.name, "null", "error", null_count, "nulls in a non-nullable column"))

        if spec.kind in (KIND_NUMERIC, KIND_LABEL):
            coerced = _coerce_numeric(series)
            invalid_type = int(series.notna().sum() - coerced.notna().sum())
            if invalid_type:
                report.add(
                    Violation(spec.name, "dtype", "error", invalid_type, "values that cannot be parsed as numeric")
                )
            if spec.min_value is not None:
                below = int((coerced < spec.min_value).sum())
                if below:
                    report.add(
                        Violation(spec.name, "out_of_range", "error", below, f"values < {spec.min_value}")
                    )
            if spec.max_value is not None:
                above = int((coerced > spec.max_value).sum())
                if above:
                    report.add(
                        Violation(spec.name, "out_of_range", "error", above, f"values > {spec.max_value}")
                    )
            if spec.allowed_numeric is not None:
                invalid = int((coerced.notna() & ~coerced.isin(spec.allowed_numeric)).sum())
                if invalid:
                    report.add(
                        Violation(
                            spec.name,
                            "unknown_value",
                            "error",
                            invalid,
                            f"allowed: {sorted(spec.allowed_numeric)}",
                        )
                    )

        if spec.kind == KIND_CATEGORICAL:
            text = series.dropna().astype(str).str.strip()
            unknown = text[~text.isin(spec.allowed_values or frozenset())]
            if len(unknown):
                report.add(
                    Violation(
                        spec.name,
                        "unknown_category",
                        "error",
                        int(len(unknown)),
                        f"unknown: {_examples(unknown)}; allowed: {sorted(spec.allowed_values or [])}",
                    )
                )

        if spec.kind == KIND_ID:
            blank = int((series.notna() & (series.astype("string").str.strip() == "")).sum())
            if blank:
                report.add(Violation(spec.name, "blank_id", "error", blank, "blank/whitespace identifiers"))
            duplicated = int(series.dropna().duplicated().sum())
            if duplicated:
                report.add(Violation(spec.name, "duplicate_id", "error", duplicated, "repeated identifiers"))

    extra = sorted(present - set(contract.column_names))
    for column in extra:
        severity = "warning" if contract.allow_extra else "error"
        report.add(Violation(column, "extra_column", severity, int(df[column].notna().sum()), "column not declared in contract"))

    return report


def loan_contract() -> SchemaContract:
    """The contract of the public loan-default dataset (18 columns)."""
    return SchemaContract(
        name="loan_default_v1",
        id_col="LoanID",
        label_col="Default",
        columns=(
            ColumnSpec("LoanID", KIND_ID),
            ColumnSpec("Age", KIND_NUMERIC, min_value=18, max_value=100),
            ColumnSpec("Income", KIND_NUMERIC, min_value=1, max_value=100_000_000),
            ColumnSpec("LoanAmount", KIND_NUMERIC, min_value=1, max_value=100_000_000),
            ColumnSpec("CreditScore", KIND_NUMERIC, min_value=300, max_value=850),
            ColumnSpec("MonthsEmployed", KIND_NUMERIC, min_value=0, max_value=1200),
            ColumnSpec("NumCreditLines", KIND_NUMERIC, min_value=1, max_value=100),
            ColumnSpec("InterestRate", KIND_NUMERIC, min_value=0, max_value=40),
            ColumnSpec("LoanTerm", KIND_NUMERIC, min_value=0, max_value=600, allowed_numeric=LOAN_TERM_VALUES),
            ColumnSpec("DTIRatio", KIND_NUMERIC, min_value=0, max_value=1),
            ColumnSpec("Education", KIND_CATEGORICAL, allowed_values=EDUCATION_VALUES),
            ColumnSpec("EmploymentType", KIND_CATEGORICAL, allowed_values=EMPLOYMENT_VALUES),
            ColumnSpec("MaritalStatus", KIND_CATEGORICAL, allowed_values=MARITAL_VALUES),
            ColumnSpec("HasMortgage", KIND_CATEGORICAL, allowed_values=YES_NO_VALUES),
            ColumnSpec("HasDependents", KIND_CATEGORICAL, allowed_values=YES_NO_VALUES),
            ColumnSpec("LoanPurpose", KIND_CATEGORICAL, allowed_values=LOAN_PURPOSE_VALUES),
            ColumnSpec("HasCoSigner", KIND_CATEGORICAL, allowed_values=YES_NO_VALUES),
            ColumnSpec("Default", KIND_LABEL, allowed_numeric=frozenset({0.0, 1.0})),
        ),
    )


LOAN_CONTRACT = loan_contract()
