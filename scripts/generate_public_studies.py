"""Regenerate the static, synthetic homepage evidence with the pinned OpenTURNS runtime."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any
from uuid import UUID

import matplotlib.pyplot as plt  # type: ignore[import-not-found]
import openturns as ot
from matplotlib.lines import Line2D  # type: ignore[import-not-found]
from matplotlib.ticker import FuncFormatter  # type: ignore[import-not-found]

from uncertaintycat_core import compile_model, run_analysis
from uncertaintycat_core.calibration_handoff import (
    CalibratedModelRequest,
    HeldOutObservations,
    prepare_calibrated_model,
)
from uncertaintycat_core.contracts import AnalysisRequest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "apps/web/public/showcase"
DARK = "#0f2035"
GRID = "#2e435b"
TEXT = "#d7e6f0"
SUBTLE = "#a7bdd0"
TEAL = "#69e0ce"
AMBER = "#ffbe75"


def write_json(filename: str, data: dict[str, Any]) -> None:
    (OUTPUT / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def style_axis(axis: Any, xlabel: str, ylabel: str) -> None:
    axis.set_facecolor(DARK)
    axis.set_xlabel(xlabel, color=TEXT, labelpad=10)
    axis.set_ylabel(ylabel, color=TEXT, labelpad=10)
    axis.tick_params(colors=SUBTLE, length=0, pad=7)
    axis.grid(color=GRID, linewidth=0.55, alpha=0.85)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color(GRID)


def binomial_interval(count: int, size: int) -> tuple[float, float]:
    lower = (
        float(ot.Beta(count, size - count + 1, 0, 1).computeQuantile(0.025)[0]) if count else 0.0
    )
    upper = (
        float(ot.Beta(count + 1, size - count, 0, 1).computeQuantile(0.975)[0])
        if count < size
        else 1.0
    )
    return lower, upper


def beam_study() -> None:
    beam = ot.SymbolicFunction(["F", "L", "E", "I"], ["1000*F*L^3/(3*E*I)"])
    problem = ot.JointDistribution(
        [
            ot.LogNormalMuSigma(3500, 600, 0).getDistribution(),
            ot.Uniform(1.74, 1.86),
            ot.Uniform(66e9, 74e9),
            ot.LogNormalMuSigma(4.4e-6, 3e-7, 0).getDistribution(),
        ]
    )
    size, seed, limit = 20_000, 42, 30
    ot.RandomGenerator.SetSeed(seed)
    outputs = sorted(float(row[0]) for row in beam(problem.getSample(size)))
    thresholds = ot.RegularGrid(16.0, 0.5, 53).getValues()
    curve = []
    for threshold in thresholds:
        count = size - bisect_right(outputs, threshold)
        lower, upper = binomial_interval(count, size)
        curve.append(
            {
                "threshold_mm": threshold,
                "exceedance_count": count,
                "probability": count / size,
                "lower_95": lower,
                "upper_95": upper,
            }
        )
    at_limit = next(row for row in curve if row["threshold_mm"] == limit)
    write_json(
        "beam-reliability.json",
        {
            "schema_version": "1.0.0",
            "title": "Cantilever beam deflection exceedance",
            "synthetic": True,
            "openturns_version": ot.__version__,
            "method": "Independent Monte Carlo; pointwise 95% Clopper–Pearson binomial intervals",
            "seed": seed,
            "model_evaluations": size,
            "limit_mm": limit,
            "event": "tip deflection > 30 mm",
            "model": "Linear-elastic cantilever with an end load, delta = F L³ / (3 E I)",
            "input_assumptions": [
                {"name": "end load F", "distribution": "LogNormal", "mean_N": 3500, "sd_N": 600},
                {"name": "span L", "distribution": "Uniform", "min_m": 1.74, "max_m": 1.86},
                {
                    "name": "elastic modulus E",
                    "distribution": "Uniform",
                    "min_Pa": 66e9,
                    "max_Pa": 74e9,
                },
                {
                    "name": "second moment of area I",
                    "distribution": "LogNormal",
                    "mean_m4": 4.4e-6,
                    "sd_m4": 3e-7,
                },
            ],
            "at_limit": at_limit,
            "curve": curve,
        },
    )
    figure, axis = plt.subplots(figsize=(6.6, 4.0), facecolor=DARK)
    figure.subplots_adjust(left=0.16, right=0.965, bottom=0.18, top=0.92)
    style_axis(axis, "Deflection threshold (mm)", "Probability of exceedance")
    x = [row["threshold_mm"] for row in curve]
    axis.set_yscale("log")
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:.1%}" if value < 0.01 else f"{value:.0%}")
    )
    axis.set(xlim=(16, 40), ylim=(0.00075, 1.0))
    axis.fill_between(
        x,
        [row["lower_95"] for row in curve],
        [row["upper_95"] for row in curve],
        color=TEAL,
        alpha=0.22,
    )
    axis.plot(x, [row["probability"] for row in curve], color=TEAL, linewidth=2.6)
    axis.axvspan(limit, 40, color=AMBER, alpha=0.065)
    axis.axvline(limit, color=AMBER, linestyle=(0, (4, 4)), linewidth=1.4)
    axis.scatter(
        [limit],
        [at_limit["probability"]],
        s=56,
        edgecolor=DARK,
        linewidth=1.5,
        color=AMBER,
        zorder=5,
    )
    axis.text(limit + 0.55, 0.48, "30 mm limit", color=AMBER, va="center", fontweight=600)
    figure.savefig(OUTPUT / "beam-exceedance.webp", dpi=150, pil_kwargs={"quality": 88})
    plt.close(figure)


def calibration_study() -> None:
    source = (ROOT / "examples/Calibration_Exponential.py").read_text()
    fit_x = [0.5 + index for index in range(10)]
    holdout_x = [0.8, 2.0, 3.0, 4.8, 6.0, 7.0, 8.2, 9.0]
    noise_sd = 0.05
    for inputs, seed, filename in [
        (fit_x, 0, "calibration-fit.csv"),
        (holdout_x, 2026, "calibration-holdout.csv"),
    ]:
        ot.RandomGenerator.SetSeed(seed)
        noise = ot.Normal(0.0, noise_sd).getSample(len(inputs))
        with (OUTPUT / filename).open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["x", "y"])
            writer.writerows(
                (x, 2.8 + 1.2 * math.exp(0.5 * x) + noise[index, 0])
                for index, x in enumerate(inputs)
            )
    with (OUTPUT / "calibration-fit.csv").open() as handle:
        fit_y = [float(row["y"]) for row in csv.DictReader(handle)]
    with (OUTPUT / "calibration-holdout.csv").open() as handle:
        holdout_y = [float(row["y"]) for row in csv.DictReader(handle)]
    analysis = AnalysisRequest(
        analysis_key="calibration_nlls",
        plugin_version="1.0.0",
        output_targets=[0],
        config={
            "parameter_indices": [0, 1, 2],
            "starting_values": [1.0, 1.0, 1.0],
            "observed_input_names": ["x"],
            "observed_output_name": "y",
            "observed_inputs": [[x] for x in fit_x],
            "observed_outputs": fit_y,
        },
    )
    result = run_analysis(compile_model(source), analysis)
    prepared = prepare_calibrated_model(
        CalibratedModelRequest(
            source=source,
            calibration_task_id=UUID(int=0),
            analysis=analysis,
            result=result,
            held_out=HeldOutObservations(
                input_names=["x"],
                output_name="y",
                inputs=[[x] for x in holdout_x],
                outputs=holdout_y,
            ),
        )
    )
    validation = prepared["validation"]
    runtime = compile_model(prepared["source"])
    grid = ot.RegularGrid(0.5, 0.05, 181).getValues()
    fitted = runtime.model(ot.Sample([[x] for x in grid]))
    residuals = [row["observed"] - row["fitted_prediction"] for row in validation["rows"]]
    write_json(
        "exponential-calibration.json",
        {
            "schema_version": "1.0.0",
            "title": "Exponential model: from calibration to held-out prediction",
            "synthetic": True,
            "model": "y = a + b exp(c x)",
            "true_parameters": {"a": 2.8, "b": 1.2, "c": 0.5},
            "method": "OpenTURNS nonlinear least squares and fixed-parameter held-out prediction",
            "observation_noise_sd": noise_sd,
            "fit_observation_seed": 0,
            "holdout_observation_seed": 2026,
            "fit_rmse": result.payload.metrics["rmse_after"],
            "fit_rows": [{"x": x, "observed": y} for x, y in zip(fit_x, fit_y, strict=True)],
            "validation": validation,
            "fitted_curve": [
                {"x": x, "predicted": estimate[0]} for x, estimate in zip(grid, fitted, strict=True)
            ],
            "operating_input": "x ~ Uniform(0.5, 9.5); fitted parameters fixed",
        },
    )
    figure, (main, errors) = plt.subplots(
        2,
        1,
        figsize=(6.6, 4.55),
        height_ratios=[2.45, 1],
        sharex=True,
        facecolor=DARK,
    )
    figure.subplots_adjust(left=0.15, right=0.965, bottom=0.14, top=0.95, hspace=0.22)
    style_axis(main, "", "Response y")
    style_axis(errors, "Operating input x", "Residual")
    main.plot(list(grid), [row[0] for row in fitted], color=TEAL, lw=2.4)
    main.scatter(
        fit_x,
        fit_y,
        s=38,
        facecolor=DARK,
        edgecolor=TEAL,
        lw=1.25,
        label="Fit observation",
        zorder=3,
    )
    main.scatter(
        holdout_x, holdout_y, s=35, color=AMBER, marker="D", label="Held-out observation", zorder=4
    )
    main.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=9)
    errors.axhline(0, color=SUBTLE, linewidth=0.9)
    errors.vlines(holdout_x, 0, residuals, color=AMBER, alpha=0.7, linewidth=1.2)
    errors.scatter(holdout_x, residuals, s=24, color=AMBER, marker="D", zorder=5)
    figure.savefig(OUTPUT / "calibration-holdout.webp", dpi=150, pil_kwargs={"quality": 88})
    plt.close(figure)


def sobol_study() -> None:
    coefficients = [0, 0.35, 0.65, 1, 1.25, 1.6, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20]
    names = [f"x{index}" for index in range(1, 21)]
    model = ot.SymbolicFunction(
        names,
        [
            "*".join(
                f"((abs(4*{name}-2)+{a})/(1+{a}))"
                for name, a in zip(names, coefficients, strict=True)
            )
        ],
    )
    problem = ot.JointDistribution([ot.Uniform(0, 1)] * len(names))
    size, seed, bootstrap_size = 2_048, 42, 100
    ot.RandomGenerator.SetSeed(seed)
    design = ot.SobolIndicesExperiment(problem, size, False).generate()
    estimator = ot.SaltelliSensitivityAlgorithm(design, model(design), size)
    estimator.setConfidenceLevel(0.95)
    estimator.setBootstrapSize(bootstrap_size)
    first = estimator.getFirstOrderIndices()
    total = estimator.getTotalOrderIndices()
    first_interval = estimator.getFirstOrderIndicesInterval()
    total_interval = estimator.getTotalOrderIndicesInterval()
    rows = [
        {
            "input": name,
            "coefficient": coefficients[i],
            "first": float(first[i]),
            "first_lower_95": float(first_interval.getLowerBound()[i]),
            "first_upper_95": float(first_interval.getUpperBound()[i]),
            "total": float(total[i]),
            "total_lower_95": float(total_interval.getLowerBound()[i]),
            "total_upper_95": float(total_interval.getUpperBound()[i]),
        }
        for i, name in enumerate(names)
    ]
    rows.sort(key=lambda row: float(row["total"]), reverse=True)
    write_json(
        "sobol-20-input.json",
        {
            "schema_version": "1.0.0",
            "title": "Sobol sensitivity in a 20-input benchmark",
            "synthetic": True,
            "openturns_version": ot.__version__,
            "model": "Sobol G-function. The response is the product of twenty factors, "
            "each equal to (|4 xᵢ − 2| + aᵢ) / (1 + aᵢ).",
            "inputs": "All twenty inputs follow independent Uniform(0, 1) distributions.",
            "method": "Saltelli first- and total-order indices from a Monte Carlo design",
            "confidence_method": "Pointwise 95% OpenTURNS bootstrap intervals",
            "bootstrap_replicates": bootstrap_size,
            "base_sample_size": size,
            "model_evaluations": design.getSize(),
            "seed": seed,
            "indices": rows,
        },
    )
    maximum = max(float(row[key]) for row in rows for key in ("first_upper_95", "total_upper_95"))
    limit = math.ceil(20 * maximum) / 20
    lower = min(float(row[key]) for row in rows for key in ("first_lower_95", "total_lower_95"))
    minimum = math.floor(20 * lower) / 20
    legend = [
        Line2D([], [], marker="o", color=TEAL, label="First-order effect", linewidth=1.4),
        Line2D([], [], marker="D", color=AMBER, label="Total effect", linewidth=1.4),
    ]

    def draw(axis: Any, group: list[dict[str, float | str | int]], number: int) -> None:
        style_axis(axis, "Share of output variance", "")
        axis.grid(False, axis="y")
        axis.set(xlim=(minimum, limit), ylim=(len(group) - 0.44, -0.62))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
        axis.axvline(0, color=SUBTLE, alpha=0.6, lw=0.9)
        axis.set_yticks(range(len(group)), [str(row["input"]) for row in group])
        for i, row in enumerate(group):
            if i % 2 == 0:
                axis.axhspan(i - 0.45, i + 0.45, color="white", alpha=0.045, linewidth=0)
            axis.hlines(
                i - 0.13, row["first_lower_95"], row["first_upper_95"], color=TEAL, alpha=0.65
            )
            axis.hlines(
                i + 0.13, row["total_lower_95"], row["total_upper_95"], color=AMBER, alpha=0.65
            )
            axis.scatter(row["first"], i - 0.13, color=TEAL, s=24, zorder=3)
            axis.scatter(row["total"], i + 0.13, marker="D", color=AMBER, s=20, zorder=3)
        axis.set_title(
            f"Ranks {number}–{number + len(group) - 1}",
            loc="left",
            color=TEXT,
            fontsize=9,
            fontweight="semibold",
            pad=9,
        )

    for mobile in (False, True):
        if mobile:
            figure, axes = plt.subplots(2, 1, figsize=(4.65, 8.45), facecolor=DARK)
            figure.subplots_adjust(left=0.13, right=0.92, bottom=0.07, top=0.9, hspace=0.5)
        else:
            figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.15), facecolor=DARK)
            figure.subplots_adjust(left=0.075, right=0.965, bottom=0.18, top=0.79, wspace=0.22)
        for index, axis in enumerate(axes):
            draw(axis, rows[10 * index : 10 * (index + 1)], 10 * index + 1)
        figure.legend(
            handles=legend, loc="upper center", ncol=2, frameon=False, labelcolor=TEXT, fontsize=10
        )
        filename = "sobol-20-input-mobile.webp" if mobile else "sobol-20-input.webp"
        figure.savefig(OUTPUT / filename, dpi=150, pil_kwargs={"quality": 88})
        plt.close(figure)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": True})
    beam_study()
    calibration_study()
    sobol_study()
