"""One-shot JSON protocol used inside a disposable Cloudflare Sandbox."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from services.compute.contracts import ExecuteRequest, ValidationRequest, invalid_request_body
from uncertaintycat_core import analysis_catalog, compile_model, run_analysis
from uncertaintycat_core.errors import UncertaintyCatError


def _response(status: int, body: dict[str, Any] | list[dict[str, Any]]) -> None:
    print(json.dumps({"status": status, "body": body}, allow_nan=False, separators=(",", ":")))


def _progress(phase: str, percent: int, message: str, indeterminate: bool) -> None:
    """Stream bounded, source-free progress to the Worker on stderr."""

    event = {
        "phase": phase,
        "percent": percent,
        "message": message,
        "indeterminate": indeterminate,
    }
    print(
        "UNCERTAINTYCAT_PROGRESS " + json.dumps(event, allow_nan=False, separators=(",", ":")),
        file=sys.stderr,
        flush=True,
    )


def _payload(path: str | None) -> Any:
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    operation = sys.argv[1] if len(sys.argv) > 1 else ""
    path = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        if operation == "catalog":
            _response(200, [entry.model_dump(mode="json") for entry in analysis_catalog()])
            return 0
        if operation == "validate":
            validation_request = ValidationRequest.model_validate(_payload(path))
            runtime = compile_model(
                validation_request.source,
                validation_sample_size=validation_request.validation_sample_size,
                seed=validation_request.seed,
            )
            _response(
                200,
                {
                    "metadata": runtime.metadata.model_dump(mode="json"),
                    "assessment": runtime.assessment.model_dump(mode="json"),
                },
            )
            return 0
        if operation == "execute":
            execute_request = ExecuteRequest.model_validate(_payload(path))
            _progress("model_loading", 6, "Loading and validating the immutable model.", True)
            runtime = compile_model(execute_request.source, seed=execute_request.seed)
            result = run_analysis(
                runtime,
                execute_request.analysis,
                seed=execute_request.seed,
                run_id=execute_request.run_id,
                progress_callback=_progress,
            )
            _response(200, {"result": result.model_dump(mode="json")})
            return 0
        if operation == "inspect-data":
            from uncertaintycat_core.data_lab import DatasetContent, inspect_dataset

            request = DatasetContent.model_validate(_payload(path))
            _response(200, {"dataset": inspect_dataset(request)})
            return 0
        if operation == "derive-calibration":
            from uncertaintycat_core.calibration_handoff import (
                CalibratedModelRequest,
                prepare_calibrated_model,
            )

            calibration_request = CalibratedModelRequest.model_validate(_payload(path))
            _response(200, prepare_calibrated_model(calibration_request))
            return 0
        if operation == "compare-reduction":
            from uncertaintycat_core.reduction_comparison import (
                ComparisonRequest,
                compare_reduction,
            )

            comparison_request = ComparisonRequest.model_validate(_payload(path))
            _response(
                200, {"result": compare_reduction(comparison_request).model_dump(mode="json")}
            )
            return 0
        if operation == "fit-data":
            from uncertaintycat_core.data_lab import DistributionFitRequest, fit_distributions

            request = DistributionFitRequest.model_validate(_payload(path))
            _response(200, {"fit": fit_distributions(request)})
            return 0
        if operation == "fit-data-surrogate":
            from uncertaintycat_core.data_surrogate import DataSurrogateRequest, fit_data_surrogate

            request = DataSurrogateRequest.model_validate(_payload(path))
            _response(200, {"surrogate": fit_data_surrogate(request)})
            return 0
        if operation == "serialize-surrogate":
            from uncertaintycat_core.surrogate import (
                SurrogateSerializationRequest,
                serialize_surrogate,
            )

            surrogate_request = SurrogateSerializationRequest.model_validate(_payload(path))
            _response(200, {"surrogate": serialize_surrogate(surrogate_request)})
            return 0
        if operation == "execute-surrogate":
            from uncertaintycat_core.surrogate import (
                PromotedSurrogateExecutionRequest,
                execute_promoted_surrogate,
            )

            execution_request = PromotedSurrogateExecutionRequest.model_validate(_payload(path))
            _progress("surrogate_loading", 8, "Loading the promoted surrogate artifact.", True)
            _response(200, execute_promoted_surrogate(execution_request))
            return 0
        _response(
            400, {"error": {"code": "invalid_operation", "message": "Unknown compute operation."}}
        )
    except (ValidationError, json.JSONDecodeError):
        _response(422, invalid_request_body())
    except UncertaintyCatError as exc:
        status = (
            422 if exc.code in {"invalid_model", "unsafe_model", "incompatible_analysis"} else 400
        )
        _response(
            status,
            {"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
        )
    except Exception:
        _response(
            500,
            {
                "error": {
                    "code": "compute_internal_error",
                    "message": "The isolated compute process failed unexpectedly.",
                }
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
