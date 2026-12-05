"""Distribution-aware screening through the official OTMorris module."""

from __future__ import annotations

import math

import openturns as ot
import otmorris
from pydantic import Field

from uncertaintycat_core.contracts import AnalysisPayload, StrictModel, TableData
from uncertaintycat_core.design_budgets import (
    DEFAULT_MORRIS_TRAJECTORIES,
    MAXIMUM_MORRIS_DIMENSION,
    MAXIMUM_MORRIS_TRAJECTORIES,
    maximum_morris_trajectories,
)
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin
from uncertaintycat_core.plugins.sobol import SobolPlugin
from uncertaintycat_core.progress import report_progress


class MorrisConfig(StrictModel):
    trajectories: int | None = Field(default=None, ge=4, le=MAXIMUM_MORRIS_TRAJECTORIES)
    levels: int = Field(default=6, ge=4, le=50)
    candidate_threshold_fraction: float = Field(default=0.05, ge=0, le=1)
    tail_probability: float = Field(default=1.0e-6, gt=0.0, lt=0.1)
    seed: int = Field(default=42, ge=0)
    output_targets: list[int] = Field(default_factory=list, max_length=1)


class MorrisPlugin(AnalysisPlugin[MorrisConfig]):
    key = "morris"
    version = "2.2.0"
    name = "Morris Screening"
    category = "Sensitivity"
    description = "Screen inputs using the pinned official OTMorris experiment and estimator."
    assumptions = (
        "Inputs must be independent.",
        "Elementary effects are computed along OTMorris trajectories in probability space.",
        "Unbounded marginals are evaluated over a declared central probability "
        "interval so grid endpoints remain finite.",
        "The candidate threshold is a user-adjustable screening rule, not proof of irrelevance.",
    )
    supports_dependent_inputs = False
    supports_multi_output = False
    config_model = MorrisConfig

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[tuple[str, str]]:
        issues = super().model_incompatibility_reasons(runtime)
        if runtime.metadata.input_dimension > MAXIMUM_MORRIS_DIMENSION:
            issues.append(
                ("MORRIS_DIMENSION_LIMIT", "The Morris workspace supports at most 128 inputs.")
            )
        return issues

    def safe_model_config(
        self, runtime: ModelRuntime
    ) -> dict[str, str | int | float | bool | None]:
        dimension = runtime.metadata.input_dimension
        if dimension > MAXIMUM_MORRIS_DIMENSION:
            return {}
        levels = MorrisConfig().levels
        maximum = maximum_morris_trajectories(dimension, levels)
        return {
            "default_levels": levels,
            "default_trajectories": min(DEFAULT_MORRIS_TRAJECTORIES, maximum),
            "maximum_trajectories_at_default_levels": maximum,
        }

    def applicability_warnings(self, runtime: ModelRuntime, config: MorrisConfig) -> list[str]:
        issues = self.model_incompatibility_reasons(runtime)
        if issues:
            raise IncompatibleAnalysisError(issues[0][1])
        if not SobolPlugin._is_independent(runtime.problem):
            raise IncompatibleAnalysisError(
                "OTMorris probability-space trajectories require independent inputs."
            )
        maximum = maximum_morris_trajectories(runtime.metadata.input_dimension, config.levels)
        if config.trajectories is not None and config.trajectories > maximum:
            raise IncompatibleAnalysisError(
                f"Use at most {maximum} Morris trajectories for this dimension and grid."
            )
        return []

    def run(self, runtime: ModelRuntime, config: MorrisConfig) -> tuple[AnalysisPayload, int]:
        self.applicability_warnings(runtime, config)
        target = config.output_targets[0] if config.output_targets else 0
        if target < 0 or target >= runtime.metadata.output_dimension:
            raise IncompatibleAnalysisError("The requested output target does not exist.")
        dimension = runtime.metadata.input_dimension
        trajectories = config.trajectories or min(
            DEFAULT_MORRIS_TRAJECTORIES, maximum_morris_trajectories(dimension, config.levels)
        )
        ot.RandomGenerator.SetSeed(config.seed)
        report_progress(
            "morris_design", 20, "Generating distinct Morris trajectories.", indeterminate=True
        )
        experiment = otmorris.MorrisExperimentGrid([config.levels] * dimension, trajectories)
        unit_sample = experiment.generate()
        marginals = [runtime.problem.getMarginal(column) for column in range(dimension)]
        physical_sample = ot.Sample(unit_sample.getSize(), dimension)
        for row_index, unit_point in enumerate(unit_sample):
            physical_sample[row_index] = ot.Point(
                [
                    marginal.computeQuantile(
                        config.tail_probability
                        + (1.0 - 2.0 * config.tail_probability) * float(unit_point[column])
                    )[0]
                    for column, marginal in enumerate(marginals)
                ]
            )
        report_progress(
            "morris_sample",
            55,
            "Evaluating the model along the Morris trajectories.",
            indeterminate=True,
        )
        output_sample = runtime.model.getMarginal(target)(physical_sample)
        if not all(math.isfinite(float(row[0])) for row in output_sample):
            raise IncompatibleAnalysisError(
                "The model produced a non-finite response on the Morris design. "
                "Review the input distributions or increase the tail-probability clipping."
            )
        report_progress("morris_effects", 80, "Computing elementary effects.", indeterminate=True)
        estimator = otmorris.Morris(
            unit_sample,
            output_sample,
            experiment.getBounds(),
        )
        signed = estimator.getMeanElementaryEffects()
        absolute = estimator.getMeanAbsoluteElementaryEffects()
        dispersion = estimator.getStandardDeviationElementaryEffects()
        names = [item.name for item in runtime.metadata.inputs]
        ranking = sorted(range(dimension), key=lambda index: float(absolute[index]), reverse=True)
        ranks = {index: rank + 1 for rank, index in enumerate(ranking)}
        largest = float(absolute[ranking[0]])
        threshold = config.candidate_threshold_fraction * largest
        rows: list[list[str | float | int | bool]] = [
            [
                name,
                float(signed[index]),
                float(absolute[index]),
                float(dispersion[index]),
                ranks[index],
                float(absolute[index]) >= threshold,
            ]
            for index, name in enumerate(names)
        ]
        evaluations = int(unit_sample.getSize())
        return AnalysisPayload(
            metrics={
                "trajectories": trajectories,
                "levels": config.levels,
                "model_evaluations": evaluations,
                "candidate_threshold_fraction": config.candidate_threshold_fraction,
                "candidate_threshold": threshold,
                "tail_probability": config.tail_probability,
            },
            tables={
                "effects": TableData(
                    columns=[
                        "Variable",
                        "Signed Mean Effect",
                        "Mean Absolute Effect",
                        "Effect Dispersion",
                        "Rank",
                        "Candidate Retained",
                    ],
                    rows=rows,
                    row_count=len(rows),
                )
            },
            facts={
                "output": runtime.metadata.outputs[target].name,
                "most_influential_input": names[ranking[0]],
                "largest_mean_absolute_effect": largest,
                "threshold_is_proof_of_irrelevance": False,
                "authority": f"otmorris {otmorris.__version__}",
                "probability_domain": (
                    f"[{config.tail_probability:g}, {1.0 - config.tail_probability:g}] per marginal"
                ),
            },
        ), evaluations


plugin = MorrisPlugin()
