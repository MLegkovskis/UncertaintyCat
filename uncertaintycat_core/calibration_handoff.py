"""Validate and derive a fixed-parameter OpenTURNS model from a retained fit."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Any, Literal
from uuid import UUID

import openturns as ot
from pydantic import Field, FiniteFloat

from uncertaintycat_core.contracts import AnalysisRequest, AnalysisResultEnvelope, StrictModel
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import compile_model
from uncertaintycat_core.plugins.calibration_nlls import MAX_OBSERVATION_ROWS, plugin


class HeldOutObservations(StrictModel):
    input_names: list[str] = Field(min_length=1, max_length=31)
    output_name: str = Field(min_length=1, max_length=200)
    inputs: list[Annotated[list[FiniteFloat], Field(min_length=1, max_length=31)]] = Field(
        min_length=1, max_length=MAX_OBSERVATION_ROWS
    )
    outputs: list[FiniteFloat] = Field(min_length=1, max_length=MAX_OBSERVATION_ROWS)


class CalibratedModelRequest(StrictModel):
    source: str
    calibration_task_id: UUID
    analysis: AnalysisRequest
    result: AnalysisResultEnvelope
    held_out: HeldOutObservations


class PredictionMetrics(StrictModel):
    rmse: FiniteFloat
    mae: FiniteFloat
    mean_residual: FiniteFloat
    max_absolute_residual: FiniteFloat


class PredictionRow(StrictModel):
    inputs: list[FiniteFloat]
    observed: FiniteFloat
    starting_prediction: FiniteFloat
    fitted_prediction: FiniteFloat


class FittedParameter(StrictModel):
    index: int
    name: str
    value: FiniteFloat


class CalibrationValidation(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    data_sha256: str
    input_names: list[str]
    output_name: str
    source_output_index: int
    openturns_version: str
    fixed_parameters: list[FittedParameter]
    reproduced_fit_rows: int
    operating_inputs: Literal["parent_marginal"] = "parent_marginal"
    rows: list[PredictionRow]
    starting: PredictionMetrics
    fitted: PredictionMetrics
    rows_outside_fit_ranges: int
    rows_at_fit_inputs: int


def _predict(function: ot.Function, inputs: list[list[float]]) -> list[float]:
    try:
        values = [float(row[0]) for row in function(ot.Sample(inputs))]
    except Exception as exc:
        raise IncompatibleAnalysisError(
            "The model could not predict a supplied observation. Check its input domain."
        ) from exc
    if len(values) != len(inputs) or not all(math.isfinite(value) for value in values):
        raise IncompatibleAnalysisError("Model predictions must contain one finite value per row.")
    return values


def _metrics(observed: list[float], predicted: list[float]) -> PredictionMetrics:
    values = [actual - estimate for actual, estimate in zip(observed, predicted, strict=True)]
    # Scaling avoids overflow when squaring otherwise representable residuals.
    scale = max(map(abs, values))
    if not math.isfinite(scale):
        raise IncompatibleAnalysisError("A validation residual exceeds the finite numerical range.")
    if scale == 0.0:
        return PredictionMetrics(rmse=0.0, mae=0.0, mean_residual=0.0, max_absolute_residual=0.0)
    normalized = [value / scale for value in values]
    count = len(normalized)
    return PredictionMetrics(
        rmse=scale * math.sqrt(math.fsum(value * value for value in normalized) / count),
        mae=scale * (math.fsum(map(abs, normalized)) / count),
        mean_residual=scale * (math.fsum(normalized) / count),
        max_absolute_residual=scale,
    )


def prepare_calibrated_model(request: CalibratedModelRequest) -> dict[str, Any]:
    """Reproduce the fit predictions and evaluate a separate holdout without refitting."""
    result = request.result
    if (
        (result.analysis_key, result.plugin_version, result.result_schema_version)
        != ("calibration_nlls", "1.0.0", "1.0.0")
        or request.analysis.analysis_key != result.analysis_key
        or request.analysis.plugin_version != result.plugin_version
        or result.model_hash != hashlib.sha256(request.source.encode()).hexdigest()
    ):
        raise IncompatibleAnalysisError(
            "This fit is incompatible with the retained source or schema."
        )

    config = plugin.parse_config(
        request.analysis.config, seed=result.seed, output_targets=request.analysis.output_targets
    )
    parent = compile_model(request.source, seed=result.seed)
    plugin.applicability_warnings(parent, config)
    target = config.output_targets[0] if config.output_targets else 0
    held_out = request.held_out
    if not config.observed_input_names:
        raise IncompatibleAnalysisError(
            "A fitted model needs at least one remaining operating input."
        )
    if (
        held_out.input_names != config.observed_input_names
        or held_out.output_name != config.observed_output_name
        or len(held_out.inputs) != len(held_out.outputs)
        or any(len(row) != len(held_out.input_names) for row in held_out.inputs)
    ):
        raise IncompatibleAnalysisError("Held-out observations must match the fit's named columns.")
    training_rows = {
        (*row, value)
        for row, value in zip(config.observed_inputs, config.observed_outputs, strict=True)
    }
    if any(
        (*row, value) in training_rows
        for row, value in zip(held_out.inputs, held_out.outputs, strict=True)
    ):
        raise IncompatibleAnalysisError(
            "Held-out observations include a row used in the fit. "
            "Remove matching input/output rows."
        )

    indices = config.parameter_indices
    names = [parent.metadata.inputs[index].name for index in indices]
    estimates = result.payload.tables.get("calibrated_parameters")
    training = result.payload.series.get("observed_vs_predicted_after")
    if (
        estimates is None
        or len(estimates.rows) != len(indices)
        or training is None
        or training.x != config.observed_outputs
        or len(training.y) != len(config.observed_outputs)
    ):
        raise IncompatibleAnalysisError(
            "The fit is missing complete parameter or prediction evidence."
        )
    parameters: list[FittedParameter] = []
    for index, name, row in zip(indices, names, estimates.rows, strict=True):
        if len(row) < 3 or row[0] != name or type(row[2]) not in (int, float):
            raise IncompatibleAnalysisError(
                "The parameter estimates do not match the fit configuration."
            )
        parameters.append(FittedParameter(index=index, name=name, value=row[2]))

    retained = [index for index in range(parent.metadata.input_dimension) if index not in indices]
    digest = hashlib.sha256(
        json.dumps(held_out.model_dump(), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    fitted_values = [parameter.value for parameter in parameters]
    source = f"""{request.source.rstrip()}

# UncertaintyCat calibration task {request.calibration_task_id}; holdout SHA-256 {digest}
import openturns as _uncertaintycat_ot
model = _uncertaintycat_ot.ParametricFunction(
    model.getMarginal({target}), {indices!r}, {fitted_values!r}
)
model.setOutputDescription([{config.observed_output_name!r}])
problem = problem.getMarginal({retained!r})
problem.setDescription({config.observed_input_names!r})
"""
    fitted = compile_model(source, seed=result.seed)
    fit_predictions = _predict(fitted.model, config.observed_inputs)
    if any(
        not isinstance(saved, (int, float))
        or not math.isclose(actual, saved, rel_tol=1e-9, abs_tol=1e-12)
        for actual, saved in zip(fit_predictions, training.y, strict=True)
    ):
        raise IncompatibleAnalysisError(
            "The fitted executable does not reproduce the retained predictions. "
            "Rerun calibration first."
        )

    start_model = ot.ParametricFunction(
        parent.model.getMarginal(target), indices, config.starting_values
    )
    starting_predictions = _predict(start_model, held_out.inputs)
    fitted_predictions = _predict(fitted.model, held_out.inputs)
    fit_points = {tuple(row) for row in config.observed_inputs}
    fit_ranges = [
        (min(values), max(values)) for values in zip(*config.observed_inputs, strict=True)
    ]
    validation = CalibrationValidation(
        data_sha256=digest,
        input_names=held_out.input_names,
        output_name=held_out.output_name,
        source_output_index=target,
        openturns_version=fitted.metadata.openturns_version,
        fixed_parameters=parameters,
        reproduced_fit_rows=len(fit_predictions),
        rows=[
            PredictionRow(
                inputs=row, observed=observed, starting_prediction=start, fitted_prediction=fit
            )
            for row, observed, start, fit in zip(
                held_out.inputs,
                held_out.outputs,
                starting_predictions,
                fitted_predictions,
                strict=True,
            )
        ],
        starting=_metrics(held_out.outputs, starting_predictions),
        fitted=_metrics(held_out.outputs, fitted_predictions),
        rows_outside_fit_ranges=sum(
            any(
                not lower <= value <= upper
                for value, (lower, upper) in zip(row, fit_ranges, strict=True)
            )
            for row in held_out.inputs
        ),
        rows_at_fit_inputs=sum(tuple(row) in fit_points for row in held_out.inputs),
    )
    return {
        "source": source,
        "metadata": fitted.metadata.model_dump(mode="json"),
        "assessment": fitted.assessment.model_dump(mode="json"),
        "validation": validation.model_dump(mode="json"),
    }
