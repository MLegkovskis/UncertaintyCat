"""OpenTURNS Saltelli Sobol analysis with explicit applicability checks."""

from __future__ import annotations

import openturns as ot
from pydantic import Field

from uncertaintycat_core.contracts import AnalysisPayload, MatrixData, StrictModel, TableData
from uncertaintycat_core.design_budgets import (
    DEFAULT_SOBOL_BASE_SIZE,
    MAXIMUM_DESIGN_DIMENSION,
    MAXIMUM_SOBOL_INTERACTION_DIMENSION,
    MINIMUM_SOBOL_BASE_SIZE,
    maximum_sobol_base_size,
)
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin


class SobolConfig(StrictModel):
    base_sample_size: int | None = Field(default=None, ge=MINIMUM_SOBOL_BASE_SIZE)
    seed: int = Field(default=42, ge=0)
    output_targets: list[int] = Field(default_factory=list, max_length=1)
    second_order: bool | None = False


class SobolPlugin(AnalysisPlugin[SobolConfig]):
    key = "sobol"
    version = "2.1.0"
    name = "Sobol Sensitivity Analysis"
    category = "Sensitivity"
    description = "Estimate first-, total-, and optional second-order variance contributions."
    assumptions = (
        "Input variables must be independent for the classical Sobol interpretation.",
        "The selected output must have non-zero variance.",
    )
    supports_dependent_inputs = False
    supports_multi_output = False
    resource_class = "heavy"
    config_model = SobolConfig

    @staticmethod
    def _is_independent(problem: ot.Distribution) -> bool:
        try:
            return bool(problem.hasIndependentCopula())
        except Exception:
            try:
                return isinstance(problem.getCopula(), ot.IndependentCopula)
            except Exception:
                return problem.getDimension() == 1

    def applicability_warnings(self, runtime: ModelRuntime, config: SobolConfig) -> list[str]:
        dimension = runtime.metadata.input_dimension
        reasons = self.model_incompatibility_reasons(runtime)
        if reasons:
            raise IncompatibleAnalysisError(reasons[0][1])
        if config.second_order and not 2 <= dimension <= MAXIMUM_SOBOL_INTERACTION_DIMENSION:
            raise IncompatibleAnalysisError(
                "Second-order Sobol indices require between 2 and 10 inputs in this workspace."
            )
        maximum = maximum_sobol_base_size(dimension, bool(config.second_order))
        if config.base_sample_size is not None and config.base_sample_size > maximum:
            raise IncompatibleAnalysisError(
                f"Use at most {maximum:,} Sobol base samples for this dimension and interaction "
                "setting, or reduce the number of inputs."
            )
        return []

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[tuple[str, str]]:
        issues = super().model_incompatibility_reasons(runtime)
        if not self._is_independent(runtime.problem):
            return issues or [
                (
                    "INDEPENDENT_INPUTS_REQUIRED",
                    "Classical Sobol analysis requires independent inputs.",
                )
            ]
        if runtime.metadata.input_dimension > MAXIMUM_DESIGN_DIMENSION:
            issues.append(
                (
                    "SOBOL_DIMENSION_LIMIT",
                    "Sobol analysis is limited to 64 inputs. Use screening to reduce the model.",
                )
            )
        return issues

    def safe_model_config(
        self, runtime: ModelRuntime
    ) -> dict[str, str | int | float | bool | None]:
        dimension = runtime.metadata.input_dimension
        if dimension > MAXIMUM_DESIGN_DIMENSION:
            return {}
        maximum = maximum_sobol_base_size(dimension, False)
        second_order = 2 <= dimension <= MAXIMUM_SOBOL_INTERACTION_DIMENSION
        return {
            "default_base_sample_size": min(DEFAULT_SOBOL_BASE_SIZE, maximum),
            "maximum_base_sample_size": maximum,
            "second_order_available": second_order,
            "maximum_second_order_base_sample_size": (
                maximum_sobol_base_size(dimension, True) if second_order else 0
            ),
        }

    def run(self, runtime: ModelRuntime, config: SobolConfig) -> tuple[AnalysisPayload, int]:
        self.applicability_warnings(runtime, config)
        target = config.output_targets[0] if config.output_targets else 0
        if target >= runtime.metadata.output_dimension:
            raise IncompatibleAnalysisError("The requested output target does not exist.")
        dimension = runtime.metadata.input_dimension
        compute_second_order = bool(config.second_order)
        base_sample_size = config.base_sample_size or min(
            DEFAULT_SOBOL_BASE_SIZE, maximum_sobol_base_size(dimension, compute_second_order)
        )
        ot.RandomGenerator.SetSeed(config.seed)
        experiment = ot.SobolIndicesExperiment(
            runtime.problem, base_sample_size, compute_second_order
        )
        input_design = experiment.generate()
        output_design = runtime.model.getMarginal(target)(input_design)
        if float(output_design.computeVariance()[0]) <= ot.SpecFunc.ScalarEpsilon:
            raise IncompatibleAnalysisError("Sobol analysis is undefined for a constant output.")
        algorithm = ot.SaltelliSensitivityAlgorithm(input_design, output_design, base_sample_size)
        first = algorithm.getFirstOrderIndices()
        total = algorithm.getTotalOrderIndices()
        first_interval = algorithm.getFirstOrderIndicesInterval()
        total_interval = algorithm.getTotalOrderIndicesInterval()
        names = [item.name for item in runtime.metadata.inputs]
        rows: list[list[float | str]] = []
        for index, name in enumerate(names):
            rows.append(
                [
                    name,
                    float(first[index]),
                    float(first_interval.getLowerBound()[index]),
                    float(first_interval.getUpperBound()[index]),
                    float(total[index]),
                    float(total_interval.getLowerBound()[index]),
                    float(total_interval.getUpperBound()[index]),
                    float(total[index] - first[index]),
                ]
            )
        matrices: dict[str, MatrixData] = {}
        if compute_second_order:
            second = algorithm.getSecondOrderIndices()
            matrix = [
                [float(second[i, j]) if i != j else 0.0 for j in range(dimension)]
                for i in range(dimension)
            ]
            matrices["second_order"] = MatrixData(
                row_labels=names, column_labels=names, values=matrix
            )
        top_index = max(range(dimension), key=lambda index: float(total[index]))
        evaluations = input_design.getSize()
        return (
            AnalysisPayload(
                metrics={
                    "base_sample_size": base_sample_size,
                    "model_evaluations": evaluations,
                    "sum_first_order": float(sum(first)),
                    "sum_total_order": float(sum(total)),
                },
                tables={
                    "indices": TableData(
                        columns=[
                            "Variable",
                            "First Order",
                            "First Lower",
                            "First Upper",
                            "Total Order",
                            "Total Lower",
                            "Total Upper",
                            "Interaction",
                        ],
                        rows=rows,
                        row_count=len(rows),
                    )
                },
                matrices=matrices,
                facts={
                    "output": runtime.metadata.outputs[target].name,
                    "most_influential_input": names[top_index],
                    "largest_total_order_index": float(total[top_index]),
                },
            ),
            evaluations,
        )


plugin = SobolPlugin()
