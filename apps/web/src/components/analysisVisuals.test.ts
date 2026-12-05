import { describe, expect, it } from "vitest";

import {
  ANALYSIS_VISUALIZATION_STRATEGY,
  parityDomain,
  sobolConfidenceRows,
  TABLE_CHART_DEFINITIONS,
} from "./analysisVisuals";
import { wrapChartLabel } from "./ResultView";

const CATALOG_ANALYSES = [
  "ancova",
  "calibration_nlls",
  "convergence",
  "correlation",
  "eda",
  "fast",
  "gpr",
  "hsic",
  "monte_carlo",
  "morris",
  "pce",
  "quantile_confidence",
  "rank_sobol",
  "reliability",
  "sobol",
  "space_filling_design",
  "target_hsic",
  "taylor",
].sort();

describe("analysis visualization strategy", () => {
  it("declares meaningful visual evidence for every registered analysis", () => {
    expect(Object.keys(ANALYSIS_VISUALIZATION_STRATEGY).sort()).toEqual(
      CATALOG_ANALYSES,
    );
    expect(ANALYSIS_VISUALIZATION_STRATEGY.fast).toContain("bar chart");
    expect(ANALYSIS_VISUALIZATION_STRATEGY.monte_carlo).toContain("histogram");
  });

  it("keeps every table-driven chart bounded and fully specified", () => {
    for (const [analysis, definitions] of Object.entries(
      TABLE_CHART_DEFINITIONS,
    )) {
      expect(CATALOG_ANALYSES).toContain(analysis);
      expect(definitions.length).toBeGreaterThan(0);
      for (const definition of definitions) {
        expect(definition.table).not.toBe("");
        expect(definition.title).not.toBe("");
        if (definition.kind === "bar") {
          expect(definition.values.length).toBeGreaterThan(0);
          expect(new Set(definition.values).size).toBe(
            definition.values.length,
          );
        } else {
          expect(new Set([definition.label, definition.x, definition.y]).size).toBe(
            3,
          );
        }
      }
    }
  });

  it("wraps long engineering labels without dropping any variable text", () => {
    expect(wrapChartLabel("Zv (Downstream)"))
      .toBe("Zv (Downstream)");
    expect(wrapChartLabel("Long calibrated engineering parameter"))
      .toBe("Long calibrated\nengineering\nparameter");
  });

  it("uses one plotted domain for observed and predicted values", () => {
    expect(parityDomain([[10, 20], [15, 25]])).toEqual([9.25, 25.75]);
    expect(parityDomain([[0, 0]])).toEqual([-1e-12, 1e-12]);
    expect(parityDomain([])).toBeUndefined();
  });

  it("plots the retained Sobol intervals including values outside the theoretical range", () => {
    const table = {
      columns: ["Variable", "First Order", "First Lower", "First Upper", "Total Order", "Total Lower", "Total Upper"],
      rows: [["Factor A", -0.03, -0.08, 0.02, 0.96, 0.9, 1.02]],
      row_count: 1,
      truncated: false,
    };
    expect(sobolConfidenceRows(table)).toEqual([{
      input: "Factor A",
      first: { estimate: -0.03, lower: -0.08, upper: 0.02 },
      total: { estimate: 0.96, lower: 0.9, upper: 1.02 },
    }]);
    expect(sobolConfidenceRows({ ...table, rows: [["Factor B", null, 0, 0.1, 0.7, 0.6, 0.8]] }))
      .toEqual([]);
  });
});
