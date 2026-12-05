from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from services.compute.main import app
from uncertaintycat_core import compile_model, run_analysis
from uncertaintycat_core.calibration_handoff import (
    CalibratedModelRequest,
    HeldOutObservations,
    prepare_calibrated_model,
)
from uncertaintycat_core.contracts import AnalysisRequest
from uncertaintycat_core.errors import IncompatibleAnalysisError

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "apps/web/public/showcase"


def observations(filename: str) -> HeldOutObservations:
    with (DATA / filename).open() as handle:
        rows = list(csv.DictReader(handle))
    return HeldOutObservations(
        input_names=["x"],
        output_name="y",
        inputs=[[float(row["x"])] for row in rows],
        outputs=[float(row["y"]) for row in rows],
    )


@pytest.fixture(scope="module")
def retained_fit() -> CalibratedModelRequest:
    training = observations("calibration-fit.csv")
    source = (ROOT / "examples/Calibration_Exponential.py").read_text()
    analysis = AnalysisRequest(
        analysis_key="calibration_nlls",
        plugin_version="1.0.0",
        output_targets=[0],
        config={
            "parameter_indices": [0, 1, 2],
            "starting_values": [1.0, 1.0, 1.0],
            "observed_input_names": training.input_names,
            "observed_output_name": training.output_name,
            "observed_inputs": training.inputs,
            "observed_outputs": training.outputs,
        },
    )
    return CalibratedModelRequest(
        source=source,
        calibration_task_id=UUID(int=1),
        analysis=analysis,
        result=run_analysis(compile_model(source), analysis),
        held_out=observations("calibration-holdout.csv"),
    )


def test_derive_calibration_and_run_propagation_and_reliability(
    retained_fit: CalibratedModelRequest, tmp_path: Path
) -> None:
    request = retained_fit.model_dump(mode="json")
    response = TestClient(app).post("/v1/calibration/derive", json=request)
    assert response.status_code == 200, response.json()
    result = response.json()
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request))
    cli = subprocess.run(
        [sys.executable, "-m", "services.compute.cli", "derive-calibration", str(request_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    envelope = json.loads(cli.stdout)
    assert envelope["status"] == 200
    assert envelope["body"]["validation"] == result["validation"]
    assert envelope["body"]["source"] == result["source"]
    assert result["metadata"]["source_hash"] != retained_fit.result.model_hash
    assert "observation" not in cli.stderr

    model = compile_model(result["source"])
    assert model.metadata.input_dimension == model.metadata.output_dimension == 1
    assert model.metadata.inputs[0].name == "x"
    assert model.problem == compile_model(retained_fit.source).problem.getMarginal([3])
    validation = result["validation"]
    assert validation["reproduced_fit_rows"] == 10
    assert validation["rows_outside_fit_ranges"] == validation["rows_at_fit_inputs"] == 0
    a, b, c = [item["value"] for item in validation["fixed_parameters"]]
    errors = []
    for row in validation["rows"]:
        predicted = a + b * math.exp(c * row["inputs"][0])
        assert row["fitted_prediction"] == pytest.approx(predicted, rel=1e-12)
        errors.append(row["observed"] - predicted)
    assert validation["fitted"]["rmse"] == pytest.approx(math.sqrt(sum(e**2 for e in errors) / 8))
    assert validation["fitted"]["rmse"] < 0.1

    propagation = run_analysis(
        model, AnalysisRequest(analysis_key="monte_carlo", config={"sample_size": 20_000}), seed=42
    )
    expected_mean = a + b * (math.exp(c * 9.5) - math.exp(c * 0.5)) / (9 * c)
    assert propagation.payload.metrics["y.mean"] == pytest.approx(expected_mean, abs=0.6)
    threshold = 60.0
    reliability = run_analysis(
        model,
        AnalysisRequest(
            analysis_key="reliability",
            config={
                "method": "MONTE_CARLO",
                "threshold": threshold,
                "operator": ">",
                "target_coefficient_of_variation": 0.01,
            },
            output_targets=[0],
        ),
    )
    expected_probability = (9.5 - math.log((threshold - a) / b) / c) / 9
    assert reliability.payload.metrics["event_probability"] == pytest.approx(
        expected_probability, abs=0.01
    )


def test_rejects_fitting_observations_and_predictions_that_do_not_reproduce(
    retained_fit: CalibratedModelRequest,
) -> None:
    contaminated = retained_fit.model_copy(update={"held_out": observations("calibration-fit.csv")})
    with pytest.raises(IncompatibleAnalysisError, match="row used in the fit"):
        prepare_calibrated_model(contaminated)

    inconsistent = retained_fit.model_copy(deep=True)
    inconsistent.result.payload.series["observed_vs_predicted_after"].y[0] = -100.0
    with pytest.raises(IncompatibleAnalysisError, match="does not reproduce"):
        prepare_calibrated_model(inconsistent)


def test_matches_parameter_order_selected_output_and_retained_dependence() -> None:
    source = """import openturns as ot
model = ot.SymbolicFunction(["a", "x", "b", "z"], ["x + z", "a + b*x + z"])
model.setOutputDescription(["other", "signal"])
correlation = ot.CorrelationMatrix(4)
correlation[1, 3] = 0.65
problem = ot.JointDistribution([ot.Normal()] * 4, ot.NormalCopula(correlation))
problem.setDescription(["a", "x", "b", "z"])
"""
    parent = compile_model(source)
    points = [[-2.0, 0.5], [-1.0, 1.5], [0.0, -0.5], [1.0, 0.25], [2.0, -0.3]]
    analysis = AnalysisRequest(
        analysis_key="calibration_nlls",
        plugin_version="1.0.0",
        output_targets=[1],
        config={
            "parameter_indices": [2, 0],
            "starting_values": [1.0, 0.0],
            "observed_input_names": ["x", "z"],
            "observed_output_name": "signal",
            "observed_inputs": points,
            "observed_outputs": [2.4 + 1.6 * x + z + 0.01 * x * x for x, z in points],
        },
    )
    request = CalibratedModelRequest(
        source=source,
        calibration_task_id=UUID(int=2),
        analysis=analysis,
        result=run_analysis(parent, analysis),
        held_out=HeldOutObservations(
            input_names=["x", "z"],
            output_name="signal",
            inputs=[[0.5, 0.0]],
            outputs=[3.2],
        ),
    )
    prepared = prepare_calibrated_model(request)
    reduced = compile_model(prepared["source"])
    assert reduced.problem == parent.problem.getMarginal([1, 3])
    assert reduced.metadata.dependent_inputs
    assert [output.name for output in reduced.metadata.outputs] == ["signal"]
    assert [item["name"] for item in prepared["validation"]["fixed_parameters"]] == ["b", "a"]
    assert prepared["validation"]["rows"][0]["fitted_prediction"] == pytest.approx(3.2, abs=0.03)
