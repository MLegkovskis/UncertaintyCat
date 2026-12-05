from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.compute.main import app
from uncertaintycat_core.errors import IncompatibleAnalysisError
from uncertaintycat_core.reduction_comparison import (
    ComparisonRequest,
    SavedFunction,
    compare_reduction,
)

FULL_SOURCE = """import openturns as ot
model = ot.SymbolicFunction(["x", "u", "z"], ["x + 2*u + z", "x*z + u^2"])
model.setOutputDescription(["linear", "quadratic"])
problem = ot.JointDistribution([ot.Uniform(-2, 2)] * 3)
problem.setDescription(["x", "u", "z"])
"""
REDUCED_SOURCE = (
    FULL_SOURCE
    + """
model = ot.ParametricFunction(model, [1], [0.0])
problem = problem.getMarginal([0, 2])
problem.setDescription(["x", "z"])
"""
)


def saved(source: str) -> SavedFunction:
    return SavedFunction(source=source, sha256=hashlib.sha256(source.encode()).hexdigest())


def settings(**overrides: object) -> dict[str, object]:
    return {
        "design": {"kind": "csv", "csv": 'z,"u",x\n1,0,1\n1,1,1\n-1,-1,2\n'},
        "output_index": 0,
        "absolute_tolerance": 1.0,
        "event": {"operator": ">", "threshold": 2.0},
        **overrides,
    }


def request_data(**config: object) -> dict[str, object]:
    return {
        "full": saved(FULL_SOURCE).model_dump(),
        "reduced": saved(REDUCED_SOURCE).model_dump(),
        "retained_indices": [0, 2],
        "fixed_inputs": [{"index": 1, "name": "u", "value": 0.0}],
        "settings": settings(**config),
    }


def test_csv_comparison_replays_both_models_and_serializes_identically(tmp_path: Path) -> None:
    request = request_data()
    response = TestClient(app).post("/v1/reduction/compare", json=request)
    assert response.status_code == 200, response.json()
    result = response.json()["result"]
    assert result["output_name"] == "linear"
    assert result["input_names"] == ["x", "u", "z"]
    assert [(row["inputs"], row["full"], row["reduced"]) for row in result["rows"]] == [
        ([1.0, 0.0, 1.0], 2.0, 2.0),
        ([1.0, 1.0, 1.0], 4.0, 2.0),
        ([2.0, -1.0, -1.0], -1.0, 1.0),
    ]
    assert result["metrics"]["rmse"] == pytest.approx(math.sqrt(8 / 3))
    assert result["metrics"]["mae"] == pytest.approx(4 / 3)
    assert result["metrics"]["max_absolute_residual"] == 2
    assert result["tolerance"] == {"absolute": 1, "within": 1, "outside": 2}
    assert result["event"] == {
        "operator": ">",
        "threshold": 2,
        "full_count": 1,
        "reduced_count": 0,
        "disagreed_count": 1,
    }
    assert result["model_evaluations"] == 6
    assert result["seed"] is None
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps(request))
    cli = subprocess.run(
        [sys.executable, "-m", "services.compute.cli", "compare-reduction", str(request_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(cli.stdout) == {"status": 200, "body": {"result": result}}
    assert cli.stderr == ""


def test_seeded_design_is_repeatable_and_projects_only_retained_inputs() -> None:
    request = ComparisonRequest.model_validate(
        request_data(output_index=1, design={"kind": "sample", "size": 47, "seed": 19})
    )
    first = compare_reduction(request)
    assert first == compare_reduction(request)
    assert first.output_name == "quadratic"
    assert first.model_evaluations == 94
    for row in first.rows:
        x, u, z = row.inputs
        assert row.full == pytest.approx(x * z + u**2, abs=1e-12)
        assert row.reduced == pytest.approx(x * z, abs=1e-12)
        assert row.residual == pytest.approx(u**2, abs=1e-12)

    inclusive = compare_reduction(
        ComparisonRequest.model_validate(request_data(event={"operator": ">=", "threshold": 2.0}))
    )
    assert inclusive.event is not None
    assert inclusive.event.full_count == inclusive.event.reduced_count == 2
    assert inclusive.event.disagreed_count == 0


@pytest.mark.parametrize("point_count", [128, 256])
def test_default_and_maximum_pair_counts_at_128_inputs(point_count: int) -> None:
    names = [f"x{i}" for i in range(128)]
    parent_source = f"""import openturns as ot
model = ot.SymbolicFunction({names!r}, ["x0 + x127"])
problem = ot.JointDistribution([ot.Uniform(-1, 1)] * 128)
problem.setDescription({names!r})
"""
    retained = list(range(127))
    child_source = (
        parent_source
        + f"""
model = ot.ParametricFunction(model, [127], [0.0])
problem = problem.getMarginal({retained!r})
problem.setDescription({names[:127]!r})
"""
    )
    request = ComparisonRequest.model_validate(
        {
            "full": saved(parent_source),
            "reduced": saved(child_source),
            "retained_indices": retained,
            "fixed_inputs": [{"index": 127, "name": "x127", "value": 0}],
            "settings": settings(design={"kind": "sample", "size": point_count, "seed": 42}),
        }
    )
    result = compare_reduction(request)
    assert len(result.rows) == point_count
    assert result.model_evaluations == len(result.rows) + len(result.rows)
    assert result.metrics.rmse == pytest.approx(
        math.sqrt(sum(row.inputs[-1] ** 2 for row in result.rows) / point_count)
    )


def test_rejects_first_excess_point_and_malformed_designs() -> None:
    with pytest.raises(ValidationError):
        ComparisonRequest.model_validate(
            request_data(design={"kind": "sample", "size": 257, "seed": 1})
        )
    oversized = "x,u,z\n" + "0,1,0\n" * 257
    with pytest.raises(IncompatibleAnalysisError, match="at most 256"):
        compare_reduction(
            ComparisonRequest.model_validate(request_data(design={"kind": "csv", "csv": oversized}))
        )
    with pytest.raises(IncompatibleAnalysisError, match="every|each|column"):
        compare_reduction(
            ComparisonRequest.model_validate(
                request_data(design={"kind": "csv", "csv": "x,z\n0,1"})
            )
        )

    invalid_mapping = {**request_data(), "retained_indices": [0, 1]}
    with pytest.raises(IncompatibleAnalysisError, match="input mapping"):
        compare_reduction(ComparisonRequest.model_validate(invalid_mapping))
    wrong_hash = {**request_data(), "reduced": {"source": REDUCED_SOURCE, "sha256": "0" * 64}}
    with pytest.raises(IncompatibleAnalysisError, match="saved model hash"):
        compare_reduction(ComparisonRequest.model_validate(wrong_hash))
