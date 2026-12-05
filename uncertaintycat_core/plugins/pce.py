"""Least-squares polynomial chaos surrogate and validation."""

from __future__ import annotations

from dataclasses import dataclass

import openturns as ot
from pydantic import Field

from uncertaintycat_core.contracts import AnalysisPayload, SeriesData, StrictModel, TableData
from uncertaintycat_core.design_budgets import (
    DEFAULT_PCE_VALIDATION,
    MAXIMUM_DESIGN_DIMENSION,
    MAXIMUM_PCE_DESIGN_CELLS,
    MAXIMUM_PCE_TERMS,
    MAXIMUM_PCE_TRAINING,
    MAXIMUM_PCE_VALIDATION,
    MINIMUM_PCE_TRAINING,
    MINIMUM_PCE_VALIDATION,
    pce_term_count,
    starter_pce_degree,
    starter_pce_training,
)
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.plugins.base import AnalysisPlugin
from uncertaintycat_core.plugins.sobol import SobolPlugin


class PceConfig(StrictModel):
    degree: int | None = Field(default=None, ge=1, le=12)
    training_size: int | None = Field(
        default=None, ge=MINIMUM_PCE_TRAINING, le=MAXIMUM_PCE_TRAINING
    )
    validation_size: int = Field(
        default=DEFAULT_PCE_VALIDATION, ge=MINIMUM_PCE_VALIDATION, le=MAXIMUM_PCE_VALIDATION
    )
    sparse: bool = True
    seed: int = Field(default=42, ge=0)
    output_targets: list[int] = Field(default_factory=list, max_length=1)


class PcePlugin(AnalysisPlugin[PceConfig]):
    key = "pce"
    version = "2.1.0"
    name = "Polynomial Chaos Surrogate"
    category = "Surrogate"
    description = "Fit and independently validate a polynomial chaos metamodel."
    assumptions = (
        "The selected polynomial degree and training design can resolve the response.",
        "Validation Q2 should be checked before using the surrogate downstream.",
    )
    supports_dependent_inputs = False
    supports_multi_output = False
    resource_class = "heavy"
    config_model = PceConfig

    def applicability_warnings(self, runtime: ModelRuntime, config: PceConfig) -> list[str]:
        plan_pce(runtime, config)
        return []

    def model_incompatibility_reasons(self, runtime: ModelRuntime) -> list[tuple[str, str]]:
        issues = super().model_incompatibility_reasons(runtime)
        if not runtime.problem.isContinuous():
            issues.append(
                (
                    "CONTINUOUS_INPUTS_REQUIRED",
                    "Polynomial chaos requires continuous input marginals.",
                )
            )
        if runtime.metadata.input_dimension > MAXIMUM_DESIGN_DIMENSION:
            issues.append(
                (
                    "PCE_DIMENSION_LIMIT",
                    "Polynomial chaos is limited to 64 inputs. Use screening to reduce the model.",
                )
            )
        return issues

    def safe_model_config(
        self, runtime: ModelRuntime
    ) -> dict[str, str | int | float | bool | None]:
        dimension = runtime.metadata.input_dimension
        if dimension > MAXIMUM_DESIGN_DIMENSION:
            return {}
        degree = starter_pce_degree(dimension)
        return {
            "default_degree": degree,
            "default_training_size": starter_pce_training(pce_term_count(dimension, degree)),
            "default_validation_size": DEFAULT_PCE_VALIDATION,
            "maximum_basis_size": MAXIMUM_PCE_TERMS,
            "maximum_design_cells": MAXIMUM_PCE_DESIGN_CELLS,
        }

    def run(self, runtime: ModelRuntime, config: PceConfig) -> tuple[AnalysisPayload, int]:
        result, design = fit_pce(runtime, config)
        target = design.target
        ot.RandomGenerator.SetSeed(config.seed + 1)
        validation_x = runtime.problem.getSample(config.validation_size)
        observed_sample = runtime.model.getMarginal(target)(validation_x)
        predicted_sample = result.getMetaModel()(validation_x)
        if float(observed_sample.computeVariance()[0]) <= ot.SpecFunc.ScalarEpsilon:
            raise IncompatibleAnalysisError(
                "PCE hold-out Q2 is undefined because the validation output is constant."
            )
        validation = ot.MetaModelValidation(observed_sample, predicted_sample)
        q2 = float(validation.computeR2Score()[0])
        rmse = float(validation.computeMeanSquaredError()[0]) ** 0.5
        output_standard_deviation = float(observed_sample.computeStandardDeviation()[0])
        normalized_rmse = rmse / output_standard_deviation
        coefficients = [float(row[0]) for row in result.getCoefficients()]
        selected_indices = list(result.getIndices())
        coefficient_rows = sorted(
            [[int(selected_indices[i]), coefficients[i]] for i in range(len(coefficients))],
            key=lambda row: abs(float(row[1])),
            reverse=True,
        )[:100]
        metrics: dict[str, str | int | float | bool | None] = {
            "degree": design.degree,
            "training_size": design.training_size,
            "validation_size": config.validation_size,
            "basis_size": design.basis_size,
            "retained_terms": len(coefficients),
            "validation_q2": q2,
            "validation_rmse": rmse,
            "validation_normalized_rmse": normalized_rmse,
        }
        if not config.sparse:
            try:
                analytical_validation = ot.FunctionalChaosValidation(result)
                metrics["analytical_cross_validation_q2"] = float(
                    analytical_validation.computeR2Score()[0]
                )
            except Exception:
                # OpenTURNS documents restrictions for analytical validation.
                # Independent hold-out validation above remains authoritative.
                metrics["analytical_cross_validation_q2"] = None
        sobol = ot.FunctionalChaosSobolIndices(result)
        sobol_rows = [
            [
                runtime.metadata.inputs[index].name,
                float(sobol.getSobolIndex(index)),
                float(sobol.getSobolTotalIndex(index)),
            ]
            for index in range(runtime.metadata.input_dimension)
        ]
        return AnalysisPayload(
            metrics=metrics,
            tables={
                "coefficients": TableData(
                    columns=["Basis Index", "Coefficient"],
                    rows=coefficient_rows,
                    row_count=len(coefficients),
                    truncated=len(coefficients) > len(coefficient_rows),
                ),
                "pce_sobol_indices": TableData(
                    columns=["Input", "First Order", "Total Order"],
                    rows=sobol_rows,
                    row_count=len(sobol_rows),
                ),
            },
            series={
                "validation": SeriesData(
                    name="PCE validation",
                    x=[float(row[0]) for row in observed_sample],
                    y=[float(row[0]) for row in predicted_sample],
                    x_label="Observed",
                    y_label="Predicted",
                )
            },
            facts={
                "output": runtime.metadata.outputs[target].name,
                "sparse_selection": config.sparse,
            },
        ), design.training_size + config.validation_size


@dataclass(frozen=True)
class PceDesign:
    degree: int
    basis_size: int
    training_size: int
    target: int


def plan_pce(runtime: ModelRuntime, config: PceConfig) -> PceDesign:
    issues = plugin.model_incompatibility_reasons(runtime)
    if issues:
        raise IncompatibleAnalysisError(issues[0][1])
    if not SobolPlugin._is_independent(runtime.problem):
        raise IncompatibleAnalysisError("Polynomial chaos requires independent input marginals.")
    target = config.output_targets[0] if config.output_targets else 0
    if target < 0 or target >= runtime.metadata.output_dimension:
        raise IncompatibleAnalysisError("The requested output target does not exist.")
    dimension = runtime.metadata.input_dimension
    degree = config.degree or starter_pce_degree(dimension)
    terms = pce_term_count(dimension, degree)
    if terms > MAXIMUM_PCE_TERMS:
        raise IncompatibleAnalysisError(
            f"Degree {degree} across {dimension} inputs requires {terms:,} candidate terms. "
            f"Reduce the degree or inputs to stay within {MAXIMUM_PCE_TERMS} terms."
        )
    training = config.training_size or starter_pce_training(terms)
    maximum_training = min(MAXIMUM_PCE_TRAINING, MAXIMUM_PCE_DESIGN_CELLS // terms)
    if training > maximum_training:
        raise IncompatibleAnalysisError(
            f"This basis allows at most {maximum_training:,} training evaluations. "
            "Reduce the training budget or the polynomial degree."
        )
    if not config.sparse and training <= terms:
        raise IncompatibleAnalysisError(
            f"Dense PCE needs more than {terms:,} training points for this basis. "
            "Increase the budget, reduce the degree, or use sparse selection."
        )
    return PceDesign(degree, terms, training, target)


def fit_pce(runtime: ModelRuntime, config: PceConfig) -> tuple[ot.FunctionalChaosResult, PceDesign]:
    """Fit the exact PCE persisted by Surrogate Studio."""
    design = plan_pce(runtime, config)
    ot.RandomGenerator.SetSeed(config.seed)
    basis = build_pce_basis(runtime.problem)
    enumeration = basis.getEnumerateFunction()
    basis_size = enumeration.getBasisSizeFromTotalDegree(design.degree)
    if basis_size != design.basis_size:
        raise IncompatibleAnalysisError(
            "The OpenTURNS basis size differs from the admitted design."
        )
    strategy = ot.FixedStrategy(basis, basis_size)
    training_x = runtime.problem.getSample(design.training_size)
    training_y = runtime.model.getMarginal(design.target)(training_x)
    projection = (
        ot.LeastSquaresStrategy(training_x, training_y, ot.LeastSquaresMetaModelSelectionFactory())
        if config.sparse
        else ot.LeastSquaresStrategy(training_x, training_y)
    )
    try:
        algorithm = ot.FunctionalChaosAlgorithm(
            training_x, training_y, runtime.problem, strategy, projection
        )
        algorithm.run()
        return algorithm.getResult(), design
    except Exception as exc:
        raise IncompatibleAnalysisError(
            f"PCE construction failed for this distribution and configuration: {exc}"
        ) from exc


def build_pce_basis(distribution: ot.Distribution) -> ot.OrthogonalProductPolynomialFactory:
    """Build the marginal-product basis shared by PCE-backed analyses."""
    collection = ot.PolynomialFamilyCollection(distribution.getDimension())
    for index in range(distribution.getDimension()):
        collection[index] = ot.UniVariateDistributionPolynomialFactory(
            distribution.getMarginal(index)
        )
    return ot.OrthogonalProductPolynomialFactory(collection)


plugin = PcePlugin()
