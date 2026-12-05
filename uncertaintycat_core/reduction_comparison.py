"""Replay a saved Morris reduction against its parent at paired operating points."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import operator
from typing import Annotated, Literal

import openturns as ot
from pydantic import Field, FiniteFloat

import uncertaintycat_core
from uncertaintycat_core.contracts import StrictModel
from uncertaintycat_core.design_budgets import MAXIMUM_MORRIS_DIMENSION
from uncertaintycat_core.errors import IncompatibleAnalysisError, UncertaintyCatError
from uncertaintycat_core.model import MAX_SOURCE_BYTES, ModelRuntime, compile_model
from uncertaintycat_core.predictions import PredictionMetrics, prediction_metrics

MAXIMUM_POINTS = 256
MAXIMUM_CSV_BYTES = 850_000
ThresholdOperator = Literal[">", ">=", "<", "<="]
InputIndex = Annotated[int, Field(ge=0, lt=MAXIMUM_MORRIS_DIMENSION)]
OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


class SampleDesign(StrictModel):
    kind: Literal["sample"]
    size: int = Field(ge=1, le=MAXIMUM_POINTS)
    seed: int = Field(ge=0, le=2_147_483_647)


class CsvDesign(StrictModel):
    kind: Literal["csv"]
    csv: str = Field(min_length=1, max_length=MAXIMUM_CSV_BYTES)


class EventConfig(StrictModel):
    operator: ThresholdOperator
    threshold: FiniteFloat


class ComparisonSettings(StrictModel):
    output_index: int = Field(ge=0)
    design: Annotated[SampleDesign | CsvDesign, Field(discriminator="kind")]
    absolute_tolerance: FiniteFloat | None = Field(default=None, ge=0)
    event: EventConfig | None = None


class SavedFunction(StrictModel):
    source: str = Field(min_length=1, max_length=MAX_SOURCE_BYTES)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class FixedInput(StrictModel):
    index: InputIndex
    name: str
    value: FiniteFloat


class ComparisonRequest(StrictModel):
    full: SavedFunction
    reduced: SavedFunction
    retained_indices: list[InputIndex] = Field(
        min_length=1, max_length=MAXIMUM_MORRIS_DIMENSION - 1
    )
    fixed_inputs: list[FixedInput] = Field(min_length=1, max_length=MAXIMUM_MORRIS_DIMENSION - 1)
    settings: ComparisonSettings


class PairedRow(StrictModel):
    inputs: list[FiniteFloat]
    full: FiniteFloat
    reduced: FiniteFloat
    residual: FiniteFloat


class ToleranceEvidence(StrictModel):
    absolute: FiniteFloat
    within: int
    outside: int


class EventEvidence(EventConfig):
    full_count: int
    reduced_count: int
    disagreed_count: int


class ComparisonResult(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    openturns_version: str
    uq_core_version: str
    full_sha256: str
    reduced_sha256: str
    points_sha256: str
    design_kind: Literal["sample", "csv"]
    seed: int | None
    input_names: list[str]
    retained_indices: list[InputIndex]
    fixed_inputs: list[FixedInput]
    output_index: int
    output_name: str
    rows: list[PairedRow]
    model_evaluations: int
    metrics: PredictionMetrics
    tolerance: ToleranceEvidence | None
    event: EventEvidence | None


def _read_points(content: str, input_names: list[str]) -> ot.Sample:
    if len(content.encode()) > MAXIMUM_CSV_BYTES:
        raise IncompatibleAnalysisError("The operating-points CSV must be 850 KB or smaller.")
    reader = csv.reader(io.StringIO(content.removeprefix("\ufeff"), newline=""), strict=True)
    try:
        header = next(reader, [])
        if len(set(input_names)) != len(input_names):
            raise IncompatibleAnalysisError(
                "The full model has duplicate input names. Use its sampled design for comparison."
            )
        if set(header) != set(input_names):
            header = [cell.strip() for cell in header]
        if len(header) != len(input_names) or set(header) != set(input_names):
            raise IncompatibleAnalysisError(
                "The CSV must contain exactly one column per full-model input, "
                "including fixed inputs."
            )
        columns = [header.index(name) for name in input_names]
        rows: list[list[float]] = []
        for row in reader:
            if not row:
                continue
            if len(rows) == MAXIMUM_POINTS:
                raise IncompatibleAnalysisError(f"Use at most {MAXIMUM_POINTS} operating points.")
            if len(row) != len(header):
                raise IncompatibleAnalysisError(
                    "Every operating point must contain all input values."
                )
            point = [float(row[index]) for index in columns]
            if not all(math.isfinite(value) for value in point):
                raise IncompatibleAnalysisError(
                    "Every operating point must use finite input values."
                )
            rows.append(point)
    except (csv.Error, ValueError) as exc:
        raise IncompatibleAnalysisError(
            "Use a well-formed CSV with finite numeric input values."
        ) from exc
    if not rows:
        raise IncompatibleAnalysisError("Provide at least one operating point after the header.")
    return ot.Sample(rows)


def _load_saved(saved: SavedFunction, label: str, seed: int) -> ModelRuntime:
    if hashlib.sha256(saved.source.encode()).hexdigest() != saved.sha256:
        raise IncompatibleAnalysisError(f"The {label} source does not match its saved model hash.")
    try:
        return compile_model(saved.source, seed=seed)
    except UncertaintyCatError as exc:
        raise IncompatibleAnalysisError(f"The {label} model could not be validated.") from exc


def _predict(runtime: ModelRuntime, target: int, points: ot.Sample, label: str) -> list[float]:
    try:
        values = [float(row[0]) for row in runtime.model.getMarginal(target)(points)]
    except Exception as exc:
        raise IncompatibleAnalysisError(
            f"The {label} model could not evaluate the selected output at these operating points."
        ) from exc
    if len(values) != points.getSize() or not all(math.isfinite(value) for value in values):
        raise IncompatibleAnalysisError(
            f"The {label} model must yield a finite prediction at every operating point."
        )
    return values


def compare_reduction(request: ComparisonRequest) -> ComparisonResult:
    """Sample the full input law once, or replay user-specified full input rows."""
    config = request.settings
    seed = config.design.seed if isinstance(config.design, SampleDesign) else 42
    full = _load_saved(request.full, "full", seed)
    reduced = _load_saved(request.reduced, "reduced", seed)
    retained = request.retained_indices
    input_names = [item.name for item in full.metadata.inputs]
    all_indices = list(range(len(input_names)))
    fixed_indices = [item.index for item in request.fixed_inputs]
    if (
        not full.problem.hasIndependentCopula()
        or len(all_indices) > MAXIMUM_MORRIS_DIMENSION
        or sorted([*retained, *fixed_indices]) != all_indices
        or [input_names[index] for index in retained]
        != [item.name for item in reduced.metadata.inputs]
        or [input_names[index] for index in fixed_indices]
        != [item.name for item in request.fixed_inputs]
        or full.metadata.output_dimension != reduced.metadata.output_dimension
    ):
        raise IncompatibleAnalysisError(
            "The saved models and reduction input mapping do not match."
        )
    target = config.output_index
    if target >= full.metadata.output_dimension:
        raise IncompatibleAnalysisError("The selected comparison output does not exist.")

    if isinstance(config.design, SampleDesign):
        ot.RandomGenerator.SetSeed(config.design.seed)
        points = full.problem.getSample(config.design.size)
    else:
        points = _read_points(config.design.csv, input_names)
    full_rows = [[float(value) for value in point] for point in points]
    if any(not math.isfinite(value) for point in full_rows for value in point):
        raise IncompatibleAnalysisError("The full model's input law did not yield finite points.")
    full_values = _predict(full, target, points, "full")
    reduced_values = _predict(reduced, target, points.getMarginal(retained), "reduced")
    residuals = [a - b for a, b in zip(full_values, reduced_values, strict=True)]
    metrics = prediction_metrics(residuals)
    size = points.getSize()
    tolerance = None
    if config.absolute_tolerance is not None:
        outside = sum(abs(value) > config.absolute_tolerance for value in residuals)
        tolerance = ToleranceEvidence(
            absolute=config.absolute_tolerance, within=size - outside, outside=outside
        )
    event = None
    if config.event is not None:
        comparison = OPERATORS[config.event.operator]
        threshold = config.event.threshold
        full_hits = [comparison(value, threshold) for value in full_values]
        reduced_hits = [comparison(value, threshold) for value in reduced_values]
        event = EventEvidence(
            operator=config.event.operator,
            threshold=threshold,
            full_count=sum(full_hits),
            reduced_count=sum(reduced_hits),
            disagreed_count=sum(a != b for a, b in zip(full_hits, reduced_hits, strict=True)),
        )
    fingerprint = json.dumps([input_names, full_rows], separators=(",", ":"), allow_nan=False)
    return ComparisonResult(
        openturns_version=ot.__version__,
        uq_core_version=uncertaintycat_core.__version__,
        full_sha256=request.full.sha256,
        reduced_sha256=request.reduced.sha256,
        points_sha256=hashlib.sha256(fingerprint.encode()).hexdigest(),
        design_kind=config.design.kind,
        seed=config.design.seed if isinstance(config.design, SampleDesign) else None,
        input_names=input_names,
        retained_indices=retained,
        fixed_inputs=request.fixed_inputs,
        output_index=target,
        output_name=full.metadata.outputs[target].name,
        rows=[
            PairedRow(inputs=point, full=a, reduced=b, residual=residual)
            for point, a, b, residual in zip(
                full_rows, full_values, reduced_values, residuals, strict=True
            )
        ],
        model_evaluations=2 * size,
        metrics=metrics,
        tolerance=tolerance,
        event=event,
    )
