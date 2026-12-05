"""Finite-sample confidence bounds for a population output quantile."""

from __future__ import annotations

from typing import Annotated, Literal

import openturns as ot
from pydantic import Field, model_validator

from uncertaintycat_core.contracts import AnalysisPayload, JsonScalar, SeriesData, StrictModel
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin, ApplicabilityIssue
from uncertaintycat_core.progress import report_progress

MAXIMUM_DIMENSION = 128
MAXIMUM_SAMPLES = 10_000
MAXIMUM_SAMPLE_CELLS = 500_000
Bound = Literal["upper", "lower", "two_sided"]


class QuantileConfidenceConfig(StrictModel):
    probability: float = Field(default=0.99, ge=0.0001, le=0.9999, strict=True)
    confidence: float = Field(default=0.95, ge=0.5, le=0.9999, strict=True)
    bound: Bound = "upper"
    sample_size: int | None = Field(default=None, ge=1, le=MAXIMUM_SAMPLES, strict=True)
    plan_only: bool = Field(default=False, strict=True)
    seed: int = Field(default=42, ge=0, le=2_147_483_647, strict=True)
    output_targets: list[Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=list, max_length=1
    )

    @model_validator(mode="after")
    def planning_uses_minimum(self) -> QuantileConfidenceConfig:
        if self.plan_only and self.sample_size is not None:
            raise ValueError("Sample planning computes the minimum without a fixed sample size.")
        return self


def _maximum_samples(runtime: ModelRuntime) -> int:
    dimensions = runtime.metadata.input_dimension + runtime.metadata.output_dimension
    return min(MAXIMUM_SAMPLES, MAXIMUM_SAMPLE_CELLS // dimensions)


class QuantileConfidencePlugin(AnalysisPlugin[QuantileConfidenceConfig]):
    key = "quantile_confidence"
    version = "1.0.0"
    name = "Output Quantile Confidence"
    category = "Propagation"
    description = (
        "Plan independent simulations or estimate confidence bounds for an output percentile."
    )
    assumptions = (
        "Rows are independent draws from the declared joint input distribution.",
        "Binomial coverage applies to the population quantile. "
        "It is exact for continuous responses and conservative at atoms.",
        "Coverage describes repeated sampling under this model. "
        "Model error and uncertain input distributions are outside this bound.",
    )
    supports_multi_output = False
    config_model = QuantileConfidenceConfig

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[ApplicabilityIssue]:
        if runtime.metadata.input_dimension > MAXIMUM_DIMENSION:
            return [("QUANTILE_DIMENSION_LIMIT", "Quantile confidence supports up to 128 inputs.")]
        if _maximum_samples(runtime) < 2:
            return [
                (
                    "QUANTILE_CELL_LIMIT",
                    "The model has too many outputs for the bounded quantile sample.",
                )
            ]
        return []

    def safe_model_config(self, runtime: ModelRuntime) -> dict[str, JsonScalar]:
        return {"maximum_sample_size": _maximum_samples(runtime)}

    def run(
        self, runtime: ModelRuntime, config: QuantileConfidenceConfig
    ) -> tuple[AnalysisPayload, int]:
        issues = self.model_incompatibility_reasons(runtime)
        if issues:
            raise IncompatibleAnalysisError(issues[0][1])
        target = config.output_targets[0] if config.output_targets else 0
        if target >= runtime.metadata.output_dimension:
            raise IncompatibleAnalysisError("Choose one existing output for quantile confidence.")

        calculator = ot.QuantileConfidence(config.probability, config.confidence)
        lower_bounded = config.bound == "lower"
        report_progress(
            "quantile_plan", 24, "Planning independent simulations.", indeterminate=True
        )
        minimum = (
            int(calculator.computeBilateralMinimumSampleSize())
            if config.bound == "two_sided"
            else int(calculator.computeUnilateralMinimumSampleSize(0, lower_bounded))
        )
        maximum = _maximum_samples(runtime)
        size = config.sample_size if config.sample_size is not None else minimum
        metrics: dict[str, JsonScalar] = {
            "output": runtime.metadata.outputs[target].name,
            "population_percentile": config.probability * 100,
            "requested_confidence_percent": config.confidence * 100,
            "minimum_independent_samples": minimum,
        }
        facts: dict[str, JsonScalar] = {
            "purpose": "Population quantile confidence from OpenTURNS order statistics",
            "bound_type": {"lower": "Lower", "upper": "Upper", "two_sided": "Two-sided"}[
                config.bound
            ],
            "bound_direction": config.bound,
            "maximum_analysis_samples": maximum,
            "output_index": target,
            "probability": config.probability,
            "confidence": config.confidence,
        }
        if config.plan_only:
            facts["minimum_fits_run_budget"] = minimum <= maximum
            facts["plan"] = (
                "Planning only. The standard model preflight ran; no analysis sample was evaluated."
            )
            return AnalysisPayload(metrics=metrics, facts=facts), 0
        if size < minimum:
            raise IncompatibleAnalysisError(
                f"This confidence bound requires at least {minimum:,} independent samples."
            )
        if size > maximum:
            raise IncompatibleAnalysisError(
                f"This model allows at most {maximum:,} quantile samples. "
                f"The requested bound needs at least {minimum:,}. Choose a feasible "
                "sample size, percentile or confidence level."
            )

        low: int | None
        high: int | None
        if config.bound == "two_sided":
            low, high = (int(rank) for rank in calculator.computeBilateralRank(size))
            if not 0 <= low <= high < size:
                # On 1.28 the binomial quantile search can return the out-of-sample
                # rank n. The minimum-size check guarantees coverage at the extrema.
                low, high = 0, size - 1
                facts["rank_strategy"] = "Sample extrema used for a finite two-sided bound."
            coverage = calculator.computeBilateralCoverage(size, low, high)
        else:
            rank = int(calculator.computeUnilateralRank(size, lower_bounded))
            low, high = (rank, None) if lower_bounded else (None, rank)
            coverage = calculator.computeUnilateralCoverage(size, rank, lower_bounded)
        if not config.confidence <= coverage <= 1:
            raise IncompatibleAnalysisError("OpenTURNS could not certify the requested coverage.")

        report_progress(
            "quantile_sampling", 42, f"Evaluating {size:,} independent samples.", indeterminate=True
        )
        _, outputs = runtime.sample_and_evaluate(size, config.seed)
        ordered = ot.Sample(outputs[:, target : target + 1]).sort()
        metrics["sample_size"] = size
        metrics["coverage_percent"] = coverage * 100
        if low is not None:
            metrics["lower_bound"] = float(ordered[low, 0])
            facts["lower_order_statistic"] = low + 1
        if high is not None:
            metrics["upper_bound"] = float(ordered[high, 0])
            facts["upper_order_statistic"] = high + 1
        facts["binomial_coverage"] = coverage
        facts["sampling_seed"] = config.seed
        facts["sampling_design"] = (
            "Independent Monte Carlo draws from the declared joint distribution"
        )

        # Thin only the display. Preserve the extreme and reported order statistics.
        indices = set(range(0, size, max(1, (size + 255) // 256))) | {size - 1}
        indices.update(rank for rank in (low, high) if rank is not None)
        ranks = sorted(indices)
        series = SeriesData(
            name="Selected order statistics",
            x=[float(ordered[rank, 0]) for rank in ranks],
            y=[(rank + 1) / size for rank in ranks],
            x_label=runtime.metadata.outputs[target].name,
            y_label="Cumulative sample fraction",
        )
        return AnalysisPayload(
            metrics=metrics, facts=facts, series={"quantile_scatter": series}
        ), size


plugin = QuantileConfidencePlugin()
