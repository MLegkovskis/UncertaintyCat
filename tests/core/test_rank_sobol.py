import json

import pytest

from uncertaintycat_core import AnalysisRequest, compile_model, run_analysis
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.model import ModelRuntime


def _model(dimension: int, outputs: list[str]) -> ModelRuntime:
    names = [f"x{index}" for index in range(1, dimension + 1)]
    return compile_model(
        f"import openturns as ot\nmodel = ot.SymbolicFunction({names!r}, {outputs!r})\n"
        f"problem = ot.Normal({dimension})\nproblem.setDescription({names!r})\n"
    )


def test_rank_sobol_recovers_first_order_variance_on_twenty_inputs() -> None:
    runtime = _model(20, ["x5", "1e9 + 2*x1 + x2 + 2*x1*x3"])
    request = AnalysisRequest(
        analysis_key="rank_sobol", output_targets=[1], config={"sample_size": 8_000}
    )
    result = run_analysis(runtime, request, seed=2026)
    estimates = dict(result.payload.tables["indices"].rows)
    # The three uncorrelated terms have variance 4, 1 and 4. The pure interaction
    # changes x3's total effect, while its first-order contribution is exactly zero.
    assert estimates["x1"] == pytest.approx(4 / 9, abs=0.025)
    assert estimates["x2"] == pytest.approx(1 / 9, abs=0.025)
    assert estimates["x3"] == pytest.approx(0, abs=0.035)
    assert estimates["x5"] == pytest.approx(0, abs=0.035)
    assert len(estimates) == 20
    assert result.runtime.model_evaluations == 8_000
    assert result.payload.facts["highest_first_order_input"] == "x1"
    assert result.payload.metrics["output"] == runtime.metadata.outputs[1].name
    assert run_analysis(runtime, request, seed=2026).payload == result.payload
    json.dumps(result.model_dump(mode="json"), allow_nan=False)


def test_rank_sobol_budget_and_ui_default_at_128_inputs() -> None:
    runtime = _model(128, ["x1 + x2"])
    key = "rank_sobol"
    assert 3_875 * (128 + 1) <= 500_000 < 3_876 * (128 + 1)
    assessment = next(item for item in runtime.assessment.recommendations if item.capability == key)
    assert assessment.safe_config == {"default_sample_size": 1_000, "maximum_sample_size": 3_875}
    default = run_analysis(runtime, AnalysisRequest(analysis_key=key))
    assert default.runtime.model_evaluations == 1_000
    largest = run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 3875}))
    assert largest.runtime.model_evaluations == 3_875
    assert len(largest.payload.tables["indices"].rows) == 128
    with pytest.raises(IncompatibleAnalysisError, match="at most 3,875"):
        run_analysis(runtime, AnalysisRequest(analysis_key=key, config={"sample_size": 3876}))
    assert (3876, 42) not in runtime._sample_cache


def test_rank_sobol_rejects_the_first_unsupported_dimension_and_constant_output() -> None:
    request = AnalysisRequest(analysis_key="rank_sobol")
    wide = _model(129, ["x1"])
    recommendation = next(
        i for i in wide.assessment.recommendations if i.capability == "rank_sobol"
    )
    assert recommendation.status == "incompatible"
    with pytest.raises(IncompatibleAnalysisError, match="up to 128 inputs"):
        run_analysis(wide, request)
    with pytest.raises(IncompatibleAnalysisError, match="positive output variance"):
        run_analysis(_model(1, ["1"]), request)


@pytest.mark.parametrize(
    ("law", "reason"),
    [
        ("ot.JointDistribution([ot.Bernoulli(0.5), ot.Uniform()])", "continuous input"),
        ("ot.Normal([0., 0.], [1., 1.], correlation)", "independent inputs"),
    ],
)
def test_rank_sobol_assessment_and_core_enforce_independent_continuous_inputs(
    law: str, reason: str
) -> None:
    runtime = compile_model(
        "import openturns as ot\nmodel=ot.SymbolicFunction(['x','y'],['x+y'])\n"
        "correlation=ot.CorrelationMatrix(2)\ncorrelation[1,0]=0.5\n"
        f"problem={law}\n"
    )
    recommendation = next(
        i for i in runtime.assessment.recommendations if i.capability == "rank_sobol"
    )
    assert recommendation.status == "incompatible"
    assert reason in recommendation.compatibility_warnings[0]
    with pytest.raises(IncompatibleAnalysisError, match=reason):
        run_analysis(runtime, AnalysisRequest(analysis_key="rank_sobol"))
