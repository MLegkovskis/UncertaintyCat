import csv
import hashlib
import io
import json
from math import comb, floor

import openturns as ot
import pytest

from uncertaintycat_core import AnalysisRequest, compile_model, run_analysis
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime
from uncertaintycat_core.reduction_comparison import ComparisonRequest, compare_reduction

UNIFORM_SOURCE = """import openturns as ot
model = ot.SymbolicFunction(["x", "y"], ["(x + 2) / 5", "y"])
problem = ot.JointDistribution([ot.Uniform(-2, 3), ot.Uniform(2, 6)])
problem.setDescription(["x", "y"])
"""


def _wide_model(dimension: int) -> ModelRuntime:
    names = [f"x{index}" for index in range(dimension)]
    return compile_model(
        f"import openturns as ot\nmodel = ot.SymbolicFunction({names!r}, ['x0'])\n"
        f"problem = ot.JointDistribution([ot.Uniform(0, 1)] * {dimension})\n"
    )


@pytest.mark.parametrize("side", ["upper", "lower", "two_sided"])
def test_quantile_ranks_and_coverage_against_independent_binomial_sum(side: str) -> None:
    runtime = compile_model(UNIFORM_SOURCE)
    probability, confidence, size = 0.9, 0.9, 128
    request = AnalysisRequest(
        analysis_key="quantile_confidence",
        config={
            "probability": probability,
            "confidence": confidence,
            "sample_size": size,
            "bound": side,
        },
        output_targets=[1],
    )
    result = run_analysis(runtime, request, seed=137)
    facts = result.payload.facts
    assert result.runtime.model_evaluations == size
    assert result.payload.metrics["output"] == runtime.metadata.outputs[1].name
    low_rank = facts.get("lower_order_statistic")
    high_rank = facts.get("upper_order_statistic")
    lower = int(str(low_rank)) if low_rank is not None else 0
    upper = int(str(high_rank)) if high_rank is not None else size + 1
    assert (lower > 0) == (side != "upper")
    assert (upper <= size) == (side != "lower")
    coverage = sum(
        comb(size, count) * probability**count * (1 - probability) ** (size - count)
        for count in range(lower, upper)
    )
    assert coverage >= confidence
    assert facts["binomial_coverage"] == pytest.approx(coverage, abs=2e-13)

    ot.RandomGenerator.SetSeed(137)
    ordered = sorted(row[1] for row in runtime.problem.getSample(size))
    if lower:
        assert result.payload.metrics["lower_bound"] == ordered[lower - 1]
    if upper <= size:
        assert result.payload.metrics["upper_bound"] == ordered[upper - 1]
    assert run_analysis(compile_model(UNIFORM_SOURCE), request, seed=137).payload == result.payload


def test_quantile_minimum_plan_rejects_insufficient_samples_and_can_exceed_run_budget() -> None:
    runtime = compile_model(UNIFORM_SOURCE)
    key = "quantile_confidence"
    planned = run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"plan_only": True}))
    minimum = 299
    # For the sample maximum to cover p99, all n values fall below p99 with probability .99**n.
    assert 1 - 0.99 ** (minimum - 1) < 0.95 <= 1 - 0.99**minimum
    assert planned.payload.metrics["minimum_independent_samples"] == minimum
    assert planned.runtime.model_evaluations == 0
    assert "upper_bound" not in planned.payload.metrics
    with pytest.raises(IncompatibleAnalysisError, match="at least 299"):
        run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 298}))

    hard_tail = {"probability": 0.9999, "confidence": 0.9999}
    large = run_analysis(
        runtime, AnalysisRequest(analysis_key=key, config={**hard_tail, "plan_only": True})
    )
    assert large.payload.metrics["minimum_independent_samples"] == 92_099
    assert large.payload.facts["minimum_fits_run_budget"] is False
    with pytest.raises(IncompatibleAnalysisError, match="at most 10,000"):
        run_analysis(runtime, AnalysisRequest(analysis_key=key, config=hard_tail))
    assert not runtime._sample_cache


def test_two_sided_quantile_certifies_finite_bounds_at_upstream_rank_boundary() -> None:
    runtime = compile_model(UNIFORM_SOURCE)
    result = run_analysis(
        runtime,
        AnalysisRequest(
            analysis_key="quantile_confidence",
            config={"probability": 0.5, "confidence": 0.8, "sample_size": 5, "bound": "two_sided"},
        ),
    )
    facts = result.payload.facts
    assert facts["lower_order_statistic"] == 1
    assert facts["upper_order_statistic"] == 5
    assert facts["binomial_coverage"] == pytest.approx(1 - 2 * 0.5**5)
    assert "Sample extrema" in str(facts["rank_strategy"])


def test_quantile_resource_boundary_and_default_at_128_inputs() -> None:
    runtime = _wide_model(128)
    key = "quantile_confidence"
    assert 3_875 * 129 <= 500_000 < 3_876 * 129
    assessment = next(item for item in runtime.assessment.recommendations if item.capability == key)
    assert assessment.safe_config["maximum_sample_size"] == 3_875
    assert run_analysis(runtime, AnalysisRequest(analysis_key=key)).runtime.model_evaluations == 299
    admitted = run_analysis(
        runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 3875})
    )
    assert admitted.runtime.model_evaluations == 3_875
    assert len(admitted.payload.series["quantile_scatter"].x) <= 259
    with pytest.raises(IncompatibleAnalysisError, match="at most 3,875"):
        run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 3876}))
    with pytest.raises(IncompatibleAnalysisError, match="up to 128 inputs"):
        run_analysis(_wide_model(129), AnalysisRequest(analysis_key=key))


def test_quantile_accepts_dependent_inputs_and_discrete_responses() -> None:
    runtime = compile_model("""import openturns as ot
correlation = ot.CorrelationMatrix(2)
correlation[1, 0] = 0.5
problem = ot.Normal([0., 0.], [1., 1.], correlation)
model = ot.SymbolicFunction(["x", "y"], ["0"])
""")
    result = run_analysis(runtime, AnalysisRequest(analysis_key="quantile_confidence"))
    assert runtime.metadata.dependent_inputs
    assert result.payload.metrics["upper_bound"] == 0
    assert result.payload.facts["binomial_coverage"] == pytest.approx(1 - 0.99**299)
    json.dumps(result.model_dump(mode="json"), allow_nan=False)


@pytest.mark.parametrize(("method", "size"), [("lhs", 97), ("sobol", 128)])
def test_design_stratifies_known_marginals_and_repeats_its_seed(method: str, size: int) -> None:
    runtime = compile_model(UNIFORM_SOURCE)
    request = AnalysisRequest(
        analysis_key="space_filling_design", config={"method": method, "sample_size": size}
    )
    result = run_analysis(runtime, request, seed=137)
    table = result.payload.tables["input_design"]
    assert table.row_count == len(table.rows) == size
    assert table.columns == ["x", "y"]
    assert result.runtime.model_evaluations == 0
    assert not runtime._sample_cache
    x_bins = {floor((float(str(row[0])) + 2) / 5 * size) for row in table.rows}
    y_bins = {floor((float(str(row[1])) - 2) / 4 * size) for row in table.rows}
    assert x_bins == y_bins == set(range(size))
    assert run_analysis(runtime, request, seed=137).payload == result.payload
    assert run_analysis(runtime, request, seed=138).payload.tables["input_design"] != table
    json.dumps(result.model_dump(mode="json"), allow_nan=False)


def test_design_resource_boundary_and_default_at_128_inputs() -> None:
    runtime = _wide_model(128)
    key = "space_filling_design"
    assert 128 * 128 <= 16_384 < 129 * 128
    assessment = next(item for item in runtime.assessment.recommendations if item.capability == key)
    assert assessment.safe_config["maximum_sample_size"] == 128
    for config in ({}, {"method": "sobol"}):
        table = run_analysis(
            runtime, AnalysisRequest(analysis_key=key, config=config)
        ).payload.tables["input_design"]
        assert sum(map(len, table.rows)) == 16_384
    with pytest.raises(IncompatibleAnalysisError, match="at most 128 design points"):
        run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 129}))
    with pytest.raises(IncompatibleAnalysisError, match="power-of-two"):
        run_analysis(
            runtime,
            AnalysisRequest(analysis_key=key, config={"method": "sobol", "sample_size": 127}),
        )
    with pytest.raises(IncompatibleAnalysisError, match="up to 128 inputs"):
        run_analysis(_wide_model(129), AnalysisRequest(analysis_key=key))


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            """import openturns as ot
model = ot.SymbolicFunction(["x"], ["x"])
problem = ot.Bernoulli(0.5)
""",
            "continuous input",
        ),
        (
            """import openturns as ot
model = ot.SymbolicFunction(["x", "y"], ["x + y"])
correlation = ot.CorrelationMatrix(2)
correlation[1, 0] = 0.5
problem = ot.Normal([0., 0.], [1., 1.], correlation)
""",
            "independent inputs",
        ),
    ],
)
def test_design_assessment_and_execution_reject_unsupported_marginals(
    source: str, message: str
) -> None:
    runtime = compile_model(source)
    key = "space_filling_design"
    assessment = next(item for item in runtime.assessment.recommendations if item.capability == key)
    assert assessment.status == "incompatible"
    assert message in assessment.compatibility_warnings[0]
    with pytest.raises(IncompatibleAnalysisError, match=message):
        run_analysis(runtime, AnalysisRequest(analysis_key=key))


def test_design_csv_replays_the_exact_coordinates_in_a_saved_reduction_comparison() -> None:
    runtime = compile_model(UNIFORM_SOURCE)
    config = {"method": "sobol", "sample_size": 64}
    table = run_analysis(
        runtime, AnalysisRequest(analysis_key="space_filling_design", config=config)
    ).payload.tables["input_design"]
    output = io.StringIO()
    csv.writer(output).writerows([table.columns, *table.rows])
    reduced = """import openturns as ot
model = ot.SymbolicFunction(["x"], ["(x + 2) / 5", "4"])
problem = ot.Uniform(-2, 3)
problem.setDescription(["x"])
"""
    result = compare_reduction(
        ComparisonRequest.model_validate(
            {
                "full": {"source": UNIFORM_SOURCE, "sha256": runtime.metadata.source_hash},
                "reduced": {
                    "source": reduced,
                    "sha256": hashlib.sha256(reduced.encode()).hexdigest(),
                },
                "retained_indices": [0],
                "fixed_inputs": [{"index": 1, "name": "y", "value": 4.0}],
                "settings": {
                    "output_index": 0,
                    "design": {"kind": "csv", "csv": output.getvalue()},
                },
            }
        )
    )
    assert [row.inputs for row in result.rows] == table.rows
    assert all(row.residual == 0 for row in result.rows)
