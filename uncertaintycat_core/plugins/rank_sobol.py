"""First-order Sobol screening from a single independent Monte Carlo design."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Annotated

import numpy as np
import openturns as ot
from pydantic import Field

from uncertaintycat_core.contracts import AnalysisPayload, JsonScalar, StrictModel, TableData
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin, ApplicabilityIssue
from uncertaintycat_core.progress import report_progress

MAXIMUM_RANK_SOBOL_DIMENSION = 128
MINIMUM_RANK_SOBOL_SAMPLES = 64
DEFAULT_RANK_SOBOL_SAMPLES = 1_000
MAXIMUM_RANK_SOBOL_SAMPLES = 10_000
MAXIMUM_RANK_SOBOL_CELLS = 500_000


class RankSobolConfig(StrictModel):
    sample_size: int | None = Field(
        default=None, ge=MINIMUM_RANK_SOBOL_SAMPLES, le=MAXIMUM_RANK_SOBOL_SAMPLES, strict=True
    )
    seed: int = Field(default=42, ge=0, le=2_147_483_647, strict=True)
    output_targets: list[Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=list, max_length=1
    )


def _maximum_samples(runtime: ModelRuntime) -> int:
    columns = runtime.metadata.input_dimension + runtime.metadata.output_dimension
    return min(MAXIMUM_RANK_SOBOL_SAMPLES, MAXIMUM_RANK_SOBOL_CELLS // columns)


class RankSobolPlugin(AnalysisPlugin[RankSobolConfig]):
    key = "rank_sobol"
    version = "1.0.0"
    name = "Rank-based Sobol Screening"
    category = "Sensitivity"
    description = "Screen first-order effects by evaluating the model on one Monte Carlo sample."
    assumptions = (
        "Inputs must be independent and continuous. Results use one scalar, varying output.",
        "Point estimates measure each input's individual contribution to output variance. "
        "Use full Sobol analysis for total effects, interactions and confidence intervals.",
        "Small first-order effects can still accompany large interactions. "
        "Finite-sample estimates are retained as calculated.",
    )
    supports_dependent_inputs = False
    supports_multi_output = False
    config_model = RankSobolConfig

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[ApplicabilityIssue]:
        issues = super().model_incompatibility_reasons(runtime)
        if runtime.metadata.input_dimension > MAXIMUM_RANK_SOBOL_DIMENSION:
            issues.append(
                ("RANK_SOBOL_DIMENSION_LIMIT", "Rank-based Sobol supports up to 128 inputs.")
            )
        if not runtime.problem.isContinuous():
            issues.append(
                (
                    "CONTINUOUS_INPUTS_REQUIRED",
                    "Rank-based Sobol requires continuous input marginals.",
                )
            )
        if _maximum_samples(runtime) < MINIMUM_RANK_SOBOL_SAMPLES:
            issues.append(
                ("RANK_SOBOL_CELL_LIMIT", "The model exceeds the bounded rank-based Sobol sample.")
            )
        return issues

    def safe_model_config(self, runtime: ModelRuntime) -> dict[str, JsonScalar]:
        maximum = _maximum_samples(runtime)
        return {
            "default_sample_size": min(DEFAULT_RANK_SOBOL_SAMPLES, maximum),
            "maximum_sample_size": maximum,
        }

    def run(self, runtime: ModelRuntime, config: RankSobolConfig) -> tuple[AnalysisPayload, int]:
        issues = self.model_incompatibility_reasons(runtime)
        if issues:
            raise IncompatibleAnalysisError(issues[0][1])
        target = config.output_targets[0] if config.output_targets else 0
        if target >= runtime.metadata.output_dimension:
            raise IncompatibleAnalysisError("Choose one existing output for rank-based Sobol.")
        maximum = _maximum_samples(runtime)
        size = config.sample_size or min(DEFAULT_RANK_SOBOL_SAMPLES, maximum)
        if size > maximum:
            raise IncompatibleAnalysisError(
                f"This model allows at most {maximum:,} rank Sobol samples."
            )

        report_progress(
            "rank_sobol_sampling",
            24,
            f"Evaluating {size:,} independent points.",
            indeterminate=True,
        )
        inputs, outputs = runtime.sample_and_evaluate(size, config.seed)
        if not np.isfinite(inputs).all():
            raise IncompatibleAnalysisError("The input distribution produced a non-finite point.")
        output = ot.Sample(outputs[:, target : target + 1])
        variance = float(output.computeVariance()[0])
        if not isfinite(variance) or variance <= 0:
            raise IncompatibleAnalysisError(
                "Rank-based Sobol requires finite, positive output variance."
            )
        # The rank ratio is invariant to centering and scale. This avoids cancellation in
        # the upstream adjacent-product moment when the response has a large offset.
        standardised = (output - output.computeMean()) / sqrt(variance)
        report_progress(
            "rank_sobol_indices", 70, "Estimating first-order indices.", indeterminate=True
        )
        algorithm = ot.RankSobolSensitivityAlgorithm(ot.Sample(inputs), standardised)
        estimates = [float(value) for value in algorithm.getFirstOrderIndices()]
        if any(not isfinite(value) for value in estimates):
            raise IncompatibleAnalysisError("OpenTURNS returned a non-finite sensitivity estimate.")
        ordered = sorted(enumerate(estimates), key=lambda item: item[1], reverse=True)
        table = TableData(
            columns=["Input", "First Order"],
            rows=[[runtime.metadata.inputs[index].name, estimate] for index, estimate in ordered],
            row_count=len(estimates),
        )
        return AnalysisPayload(
            metrics={"model_evaluations": size, "output": runtime.metadata.outputs[target].name},
            tables={"indices": table},
            facts={
                "method": "OpenTURNS rank-based first-order Sobol",
                "highest_first_order_input": runtime.metadata.inputs[ordered[0][0]].name,
                "highest_first_order_estimate": ordered[0][1],
                "sampling_seed": config.seed,
                "sampling_design": "Independent Monte Carlo rows with equal weight",
            },
        ), size


plugin = RankSobolPlugin()
