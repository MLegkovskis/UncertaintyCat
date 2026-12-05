import { z } from "zod";

export const MAX_COMPARISON_POINTS = 256;
export const MAX_COMPARISON_CSV_BYTES = 850_000;
export const COMPARISON_SCHEMA_VERSION = "1.0.0";
const MAX_INPUTS = 128;
const inputIndex = z.number().int().nonnegative().lt(MAX_INPUTS);
const sha256 = z.string().regex(/^[a-f0-9]{64}$/);
const pointCount = z.number().int().nonnegative().max(MAX_COMPARISON_POINTS);
const seed = z.number().int().nonnegative().max(2_147_483_647);
const eventSettings = z.strictObject({
  operator: z.enum([">", ">=", "<", "<="]),
  threshold: z.number(),
});

export const fixedInputSchema = z.object({ index: inputIndex, name: z.string(), value: z.number() });

export const comparisonSettingsSchema = z.strictObject({
  output_index: z.number().int().nonnegative(),
  design: z.discriminatedUnion("kind", [
    z.strictObject({ kind: z.literal("sample"), size: pointCount.positive(), seed }),
    z.strictObject({ kind: z.literal("csv"), csv: z.string().min(1).max(MAX_COMPARISON_CSV_BYTES) }),
  ]),
  absolute_tolerance: z.number().nonnegative().nullable().default(null),
  event: eventSettings.nullable().default(null),
});

export const comparisonResultSchema = z.strictObject({
  schema_version: z.literal(COMPARISON_SCHEMA_VERSION),
  openturns_version: z.string().min(1),
  uq_core_version: z.string().min(1),
  full_sha256: sha256,
  reduced_sha256: sha256,
  points_sha256: sha256,
  design_kind: z.enum(["sample", "csv"]),
  seed: seed.nullable(),
  input_names: z.array(z.string()).min(2).max(MAX_INPUTS),
  retained_indices: z.array(inputIndex).min(1).max(MAX_INPUTS - 1),
  fixed_inputs: z.array(fixedInputSchema).min(1).max(MAX_INPUTS - 1),
  output_index: z.number().int().nonnegative(),
  output_name: z.string().min(1),
  rows: z.array(z.strictObject({
    inputs: z.array(z.number()).min(2).max(MAX_INPUTS),
    full: z.number(),
    reduced: z.number(),
    residual: z.number(),
  })).min(1).max(MAX_COMPARISON_POINTS),
  model_evaluations: z.number().int().positive().max(MAX_COMPARISON_POINTS * 2),
  metrics: z.strictObject({
    rmse: z.number().nonnegative(),
    mae: z.number().nonnegative(),
    mean_residual: z.number(),
    max_absolute_residual: z.number().nonnegative(),
  }),
  tolerance: z.strictObject({
    absolute: z.number().nonnegative(),
    within: pointCount,
    outside: pointCount,
  }).nullable(),
  event: eventSettings.extend({
    full_count: pointCount,
    reduced_count: pointCount,
    disagreed_count: pointCount,
  }).nullable(),
}).refine((result) => result.model_evaluations === 2 * result.rows.length &&
  result.rows.every((row) => row.inputs.length === result.input_names.length),
"Paired evaluations must match the retained design.");

export const morrisReductionSchema = z.object({
  type: z.literal("morris_parametric_reduction"),
  parentModelVersionId: z.string().min(1),
  morrisRunId: z.string().min(1),
  morrisPluginVersion: z.string().min(1),
  fixedVariables: z.array(fixedInputSchema).min(1).max(MAX_INPUTS - 1),
  retainedIndices: z.array(inputIndex).min(1).max(MAX_INPUTS - 1),
  retainedVariables: z.array(z.string()).min(1).max(MAX_INPUTS - 1),
  userConfirmed: z.literal(true),
});

export type FixedInput = z.infer<typeof fixedInputSchema>;
export type ComparisonSettings = z.input<typeof comparisonSettingsSchema>;
export type ComparisonResult = z.infer<typeof comparisonResultSchema>;

export interface ModelComparison {
  id: string;
  fullModelVersionId: string;
  reducedModelVersionId: string;
  createdAt: string;
  result: ComparisonResult;
}

export interface ComparisonSummary extends Omit<ModelComparison, "result"> {
  outputName: string;
  points: number;
  rmse: number;
  outsideTolerance: number | null;
  eventDisagreements: number | null;
}

export interface ProjectModelEvidence {
  calibrations: Array<{
    modelVersionId: string;
    runId: string;
    points: number;
    rmse: number;
  }>;
  reductions: ComparisonSummary[];
  surrogates: Array<{
    id: string;
    sourceModelVersionId: string;
    method: "pce" | "gpr";
    status: "draft" | "validated" | "promoted" | "rejected";
    outputIndex: number | null;
    score: number | null;
    normalizedRmse: number | null;
    overrideReason: string | null;
    createdAt: string;
  }>;
  empiricalSurrogates: Array<{
    id: string;
    datasetName: string;
    datasetId: string;
    outputName: string;
    points: number;
    score: number;
    normalizedRmse: number;
    createdAt: string;
  }>;
}
