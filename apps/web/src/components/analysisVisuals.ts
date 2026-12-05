import type { TableData } from "@uncertaintycat/contracts";

export type TableBarChartDefinition = {
  kind: "bar";
  table: string;
  title: string;
  category: string;
  values: string[];
  stacked?: boolean;
};

export type TableScatterChartDefinition = {
  kind: "scatter";
  table: string;
  title: string;
  label: string;
  x: string;
  y: string;
};

export type TableChartDefinition =
  | TableBarChartDefinition
  | TableScatterChartDefinition;

export function parityDomain(points: readonly (readonly [number, number])[]) {
  let minimum = Infinity;
  let maximum = -Infinity;
  for (const [observed, predicted] of points) {
    minimum = Math.min(minimum, observed, predicted);
    maximum = Math.max(maximum, observed, predicted);
  }
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) return undefined;
  const padding = (maximum - minimum) * 0.05 || Math.max(Math.abs(minimum) * 0.05, 1e-12);
  const lower = minimum - padding;
  const upper = maximum + padding;
  return [Number.isFinite(lower) ? lower : minimum, Number.isFinite(upper) ? upper : maximum] as const;
}

export function sobolConfidenceRows(table: TableData) {
  const columns = ["Variable", "First Order", "First Lower", "First Upper", "Total Order", "Total Lower", "Total Upper"];
  const indices = columns.map((name) => tableColumnIndex(table, name));
  if (indices.some((index) => index < 0)) return [];
  return table.rows.flatMap((row) => {
    const values = indices.slice(1).map((index) => finiteTableNumber(row[index]));
    const [first, firstLower, firstUpper, total, totalLower, totalUpper] = values;
    if (first === undefined || firstLower === undefined || firstUpper === undefined ||
        total === undefined || totalLower === undefined || totalUpper === undefined) return [];
    return [{
      input: String(row[indices[0]!] ?? "Input"),
      first: { estimate: first, lower: firstLower, upper: firstUpper },
      total: { estimate: total, lower: totalLower, upper: totalUpper },
    }];
  });
}

export const TABLE_CHART_DEFINITIONS: Readonly<
  Record<string, readonly TableChartDefinition[]>
> = {
  rank_sobol: [
    {
      kind: "bar",
      table: "indices",
      title: "First-order Sobol estimates",
      category: "Input",
      values: ["First Order"],
    },
  ],
  ancova: [
    {
      kind: "bar",
      table: "indices",
      title: "ANCOVA contribution decomposition",
      category: "Input",
      values: [
        "ANCOVA Contribution",
        "Physical Contribution",
        "Correlation Contribution",
      ],
    },
  ],
  calibration_nlls: [
    {
      kind: "bar",
      table: "calibrated_parameters",
      title: "Starting and calibrated parameter values",
      category: "Parameter",
      values: ["Starting Value", "Calibrated Value"],
    },
  ],
  fast: [
    {
      kind: "bar",
      table: "indices",
      title: "FAST first-order and total-order indices",
      category: "Variable",
      values: ["First Order", "Total Order"],
    },
    {
      kind: "bar",
      table: "indices",
      title: "FAST total-order decomposition",
      category: "Variable",
      values: ["First Order", "Interaction"],
      stacked: true,
    },
  ],
  hsic: [
    {
      kind: "bar",
      table: "indices",
      title: "Global HSIC dependence ranking",
      category: "Variable",
      values: ["Normalized HSIC"],
    },
  ],
  morris: [
    {
      kind: "scatter",
      table: "effects",
      title: "Morris effect magnitude and dispersion",
      label: "Variable",
      x: "Mean Absolute Effect",
      y: "Effect Dispersion",
    },
  ],
  pce: [
    {
      kind: "bar",
      table: "pce_sobol_indices",
      title: "PCE-derived Sobol indices",
      category: "Input",
      values: ["First Order", "Total Order"],
    },
  ],
  reliability: [
    {
      kind: "bar",
      table: "design_point",
      title: "FORM/SORM design-point importance factors",
      category: "Variable",
      values: ["Importance Factor"],
    },
  ],
  sobol: [
    {
      kind: "bar",
      table: "indices",
      title: "Sobol first-order and total-order indices",
      category: "Variable",
      values: ["First Order", "Total Order"],
    },
  ],
  target_hsic: [
    {
      kind: "bar",
      table: "target_indices",
      title: "Target-domain HSIC association ranking",
      category: "Input",
      values: ["Target R2-HSIC"],
    },
  ],
  taylor: [
    {
      kind: "bar",
      table: "indices",
      title: "Taylor importance factors",
      category: "Variable",
      values: ["Taylor Importance Factor"],
    },
  ],
};

export const ANALYSIS_VISUALIZATION_STRATEGY = {
  ancova: "table chart and validation scatter",
  calibration_nlls: "parameter chart, in-sample prediction scatter, and correlation heatmap",
  convergence: "estimate line with shaded confidence band",
  correlation: "coefficient heatmaps",
  eda: "correlation heatmaps",
  fast: "sensitivity bar charts",
  gpr: "validation scatter",
  hsic: "dependence-ranking bar chart",
  monte_carlo: "output histogram",
  morris: "effect scatter",
  pce: "validation scatter and sensitivity bar chart",
  quantile_confidence: "ordered output values with confidence bound markers",
  rank_sobol: "first-order sensitivity bar chart",
  reliability: "importance bar chart or probability convergence series",
  sobol: "index confidence intervals and optional interaction heatmap",
  space_filling_design: "input design projection scatter",
  target_hsic: "target-association bar chart",
  taylor: "importance bar chart",
} as const;

export function tableColumnIndex(table: TableData, column: string) {
  return table.columns.indexOf(column);
}

export function finiteTableNumber(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  return value;
}
