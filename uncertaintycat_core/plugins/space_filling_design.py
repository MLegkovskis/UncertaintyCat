"""Generate a bounded, reusable OpenTURNS input experiment."""

from __future__ import annotations

from math import isfinite
from typing import Literal

import openturns as ot
from pydantic import Field

from uncertaintycat_core.contracts import AnalysisPayload, JsonScalar, StrictModel, TableData
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin, ApplicabilityIssue
from uncertaintycat_core.progress import report_progress

MAXIMUM_DIMENSION = 128
MAXIMUM_CELLS = 16_384
MINIMUM_POINTS = 16
MAXIMUM_POINTS = 256


class SpaceFillingDesignConfig(StrictModel):
    method: Literal["lhs", "sobol"] = "lhs"
    sample_size: int = Field(default=128, ge=MINIMUM_POINTS, le=MAXIMUM_POINTS, strict=True)
    seed: int = Field(default=42, ge=0, le=2_147_483_647, strict=True)


def _maximum_points(dimension: int) -> int:
    return min(MAXIMUM_POINTS, MAXIMUM_CELLS // dimension)


class SpaceFillingDesignPlugin(AnalysisPlugin[SpaceFillingDesignConfig]):
    key = "space_filling_design"
    version = "1.0.0"
    name = "Space-filling Input Design"
    category = "Design"
    description = (
        "Create and export operating points using a randomized Latin hypercube "
        "or a shifted Sobol sequence."
    )
    assumptions = (
        "The design covers probability coordinates for continuous independent input marginals.",
        "Each row is an input point. "
        "Use separate IID sampling for inference that requires independent rows.",
    )
    supports_dependent_inputs = False
    resource_class = "lite"
    config_model = SpaceFillingDesignConfig

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[ApplicabilityIssue]:
        issues = super().model_incompatibility_reasons(runtime)
        if runtime.metadata.input_dimension > MAXIMUM_DIMENSION:
            issues.append(("DESIGN_DIMENSION_LIMIT", "Input design supports up to 128 inputs."))
        if not runtime.problem.isContinuous():
            issues.append(
                ("CONTINUOUS_INPUTS_REQUIRED", "Input design requires continuous input marginals.")
            )
        names = [item.name for item in runtime.metadata.inputs]
        if len(names) != len(set(names)):
            issues.append(
                ("UNIQUE_INPUT_NAMES_REQUIRED", "Input design requires unique input names.")
            )
        return issues

    def safe_model_config(self, runtime: ModelRuntime) -> dict[str, JsonScalar]:
        return {"maximum_sample_size": _maximum_points(runtime.metadata.input_dimension)}

    def run(
        self, runtime: ModelRuntime, config: SpaceFillingDesignConfig
    ) -> tuple[AnalysisPayload, int]:
        issues = self.model_incompatibility_reasons(runtime)
        if issues:
            raise IncompatibleAnalysisError(issues[0][1])
        dimension = runtime.metadata.input_dimension
        size = config.sample_size
        maximum = _maximum_points(dimension)
        if size > maximum:
            raise IncompatibleAnalysisError(f"This model allows at most {maximum:,} design points.")
        if config.method == "sobol" and size & (size - 1):
            raise IncompatibleAnalysisError("A shifted Sobol design needs a power-of-two size.")

        ot.RandomGenerator.SetSeed(config.seed)
        report_progress("input_design", 35, "Generating the input design.", indeterminate=True)
        facts: dict[str, JsonScalar] = {
            "purpose": "Reusable operating points in the model's physical input units",
            "sampling_seed": config.seed,
            "design_evaluations": "No design points evaluated after model preflight.",
        }
        if config.method == "lhs":
            design = ot.LHSExperiment(runtime.problem, size)
            design.setRandomShift(True)
            points = design.generate()
            method_name = "Randomized Latin hypercube"
        else:
            # OpenTURNS starts at index one by default. Align to a complete dyadic block
            # without setting global ResourceMap options or hand-rolling a digital shift.
            initial_index = ot.ResourceMap.GetAsUnsignedInteger("SobolSequence-InitialSeed")
            offset = (-initial_index) % size
            design = ot.LowDiscrepancyExperiment(
                ot.SobolSequence(dimension), runtime.problem, size + offset
            )
            design.setRandomize(True)
            points = design.generate()[offset:]
            method_name = "Randomly shifted Sobol"
            facts["first_sequence_index"] = initial_index + offset
            facts["randomization"] = "One uniform shift per probability coordinate, modulo one."

        rows = [[float(value) for value in point] for point in points]
        if any(not isfinite(value) for row in rows for value in row):
            raise IncompatibleAnalysisError(
                "The declared input distribution produced a non-finite point."
            )
        table = TableData(
            columns=[item.name for item in runtime.metadata.inputs], rows=rows, row_count=size
        )
        return AnalysisPayload(
            metrics={
                "design_method": method_name,
                "design_points": size,
                "input_dimensions": dimension,
            },
            tables={"input_design": table},
            facts=facts,
        ), 0


plugin = SpaceFillingDesignPlugin()
