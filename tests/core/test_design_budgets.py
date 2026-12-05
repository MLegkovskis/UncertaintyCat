from __future__ import annotations

from itertools import combinations_with_replacement

import openturns as ot
import pytest

from uncertaintycat_core.contracts import AnalysisRequest
from uncertaintycat_core.design_budgets import pce_term_count, sobol_design_multiplier
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime, compile_model
from uncertaintycat_core.plugins.pce import PceConfig, plan_pce
from uncertaintycat_core.plugins.sobol import SobolConfig
from uncertaintycat_core.plugins.sobol import plugin as sobol_plugin
from uncertaintycat_core.runner import run_analysis

pytestmark = pytest.mark.scientific


def _normal_model(dimension: int, expression: str) -> ModelRuntime:
    return compile_model(
        f"""
import openturns as ot
names = ['x' + str(index) for index in range({dimension})]
model = ot.SymbolicFunction(names, [{expression!r}])
problem = ot.Normal({dimension})
problem.setDescription(names)
"""
    )


@pytest.mark.parametrize(
    ("dimension", "second_order"), [(1, False), (2, True), (3, True), (64, False)]
)
def test_sobol_design_matches_open_turns_generated_rows(dimension: int, second_order: bool) -> None:
    ot.RandomGenerator.SetSeed(42)
    design = ot.SobolIndicesExperiment(ot.Normal(dimension), 64, second_order).generate()
    assert design.getSize() == 64 * sobol_design_multiplier(dimension, second_order)


def test_sobol_budget_admits_largest_default_and_rejects_first_excess_before_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _normal_model(64, "x0 + x1")
    result = run_analysis(runtime, AnalysisRequest(analysis_key="sobol"))
    assert result.runtime.model_evaluations == 31_218
    assert result.payload.metrics["base_sample_size"] == 473
    assert result.payload.matrices == {}
    monkeypatch.setattr(runtime, "model", object())
    with pytest.raises(IncompatibleAnalysisError, match="at most 473"):
        sobol_plugin.run(runtime, SobolConfig(base_sample_size=474))


def test_sobol_interaction_scope_and_dimension_are_enforced() -> None:
    for dimension in (1, 11):
        runtime = _normal_model(dimension, "x0")
        with pytest.raises(IncompatibleAnalysisError, match="between 2 and 10"):
            sobol_plugin.run(runtime, SobolConfig(second_order=True))
    runtime = _normal_model(65, "x0")
    assert (
        next(r for r in runtime.assessment.recommendations if r.capability == "sobol").status
        == "incompatible"
    )
    with pytest.raises(IncompatibleAnalysisError, match="limited to 64"):
        sobol_plugin.run(runtime, SobolConfig())


def test_sobol_two_input_interaction_matches_analytical_variance() -> None:
    runtime = _normal_model(2, "x0 + x1 + x0*x1")
    request = AnalysisRequest(
        analysis_key="sobol", config={"base_sample_size": 4096, "second_order": True}
    )
    result = run_analysis(runtime, request, seed=41)
    assert result.payload == run_analysis(runtime, request, seed=41).payload
    assert result.runtime.model_evaluations == 16_384
    for row in result.payload.tables["indices"].rows:
        assert row[1] == pytest.approx(1 / 3, abs=0.05)
        assert row[4] == pytest.approx(2 / 3, abs=0.05)
    assert result.payload.matrices["second_order"].values[0][1] == pytest.approx(1 / 3, abs=0.05)


@pytest.mark.parametrize(("dimension", "degree"), [(1, 12), (3, 5), (8, 3), (20, 2), (64, 1)])
def test_pce_terms_match_explicit_multi_index_enumeration(dimension: int, degree: int) -> None:
    enumerated_terms = sum(
        1
        for order in range(degree + 1)
        for _ in combinations_with_replacement(range(dimension), order)
    )
    assert pce_term_count(dimension, degree) == enumerated_terms
    assert (
        ot.LinearEnumerateFunction(dimension).getBasisSizeFromTotalDegree(degree)
        == enumerated_terms
    )


def test_pce_default_at_maximum_dimension_and_first_oversize_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    maximum = _normal_model(64, "x0 + x1")
    result = run_analysis(maximum, AnalysisRequest(analysis_key="pce"))
    assert result.payload.metrics["degree"] == 1
    assert result.payload.metrics["basis_size"] == 65
    assert result.runtime.model_evaluations == 512
    assert result.payload.metrics["validation_q2"] == pytest.approx(1)

    admitted = _normal_model(12, "x0")
    assert plan_pce(admitted, PceConfig(degree=3, training_size=2304)).basis_size == 455
    with pytest.raises(IncompatibleAnalysisError, match="at most 2,304"):
        plan_pce(admitted, PceConfig(degree=3, training_size=2305))
    with pytest.raises(IncompatibleAnalysisError, match="more than 455"):
        plan_pce(admitted, PceConfig(degree=3, training_size=455, sparse=False))

    rejected = _normal_model(13, "x0")
    monkeypatch.setattr(rejected, "model", object())
    with pytest.raises(IncompatibleAnalysisError, match="560 candidate terms"):
        run_analysis(rejected, AnalysisRequest(analysis_key="pce", config={"degree": 3}))
    oversized = _normal_model(65, "x0")
    assert (
        next(r for r in oversized.assessment.recommendations if r.capability == "pce").status
        == "incompatible"
    )
    with pytest.raises(IncompatibleAnalysisError, match="limited to 64"):
        run_analysis(oversized, AnalysisRequest(analysis_key="pce"))


@pytest.mark.parametrize("sparse", [False, True])
def test_pce_recovers_known_polynomial_and_sobol_variance(sparse: bool) -> None:
    runtime = _normal_model(8, "x0 + x1^2")
    req = AnalysisRequest(
        analysis_key="pce",
        config={"degree": 2, "training_size": 130, "validation_size": 70, "sparse": sparse},
    )
    result = run_analysis(runtime, req, seed=58)
    assert result.payload == run_analysis(runtime, req, seed=58).payload
    assert result.runtime.model_evaluations == 200
    assert result.payload.metrics["validation_q2"] == pytest.approx(1)
    assert result.payload.metrics["validation_rmse"] == pytest.approx(0, abs=1e-10)
    rows = result.payload.tables["pce_sobol_indices"].rows
    assert [row[1] for row in rows] == pytest.approx([1 / 3, 2 / 3] + [0] * 6)
