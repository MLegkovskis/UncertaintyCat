"""Finite error summaries for paired scalar predictions."""

from __future__ import annotations

import math

from pydantic import FiniteFloat

from uncertaintycat_core.contracts import StrictModel
from uncertaintycat_core.errors import IncompatibleAnalysisError


class PredictionMetrics(StrictModel):
    rmse: FiniteFloat
    mae: FiniteFloat
    mean_residual: FiniteFloat
    max_absolute_residual: FiniteFloat


def prediction_metrics(residuals: list[float]) -> PredictionMetrics:
    # Scaling avoids overflow when squaring otherwise representable residuals.
    if not all(math.isfinite(value) for value in residuals):
        raise IncompatibleAnalysisError("A prediction error exceeds the finite numerical range.")
    scale = max(map(abs, residuals))
    if scale == 0.0:
        return PredictionMetrics(rmse=0.0, mae=0.0, mean_residual=0.0, max_absolute_residual=0.0)
    normalized = [value / scale for value in residuals]
    count = len(normalized)
    return PredictionMetrics(
        rmse=scale * math.sqrt(math.fsum(value * value for value in normalized) / count),
        mae=scale * (math.fsum(map(abs, normalized)) / count),
        mean_residual=scale * (math.fsum(normalized) / count),
        max_absolute_residual=scale,
    )
