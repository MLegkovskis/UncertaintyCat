import { z } from "zod";

import type { ModelMetadata } from "./index";

export const QUANTILE_CONFIDENCE_DEFAULTS = { probability: 0.99, confidence: 0.95, bound: "upper", plan_only: false } as const;
export const INPUT_DESIGN_DEFAULTS = { method: "lhs", sample_size: 128 } as const;
export const MINIMUM_INPUT_DESIGN_POINTS = 16;
const MAXIMUM_INPUT_DIMENSION = 128;
const MAXIMUM_DESIGN_POINTS = 256;
const MAXIMUM_DESIGN_CELLS = 16_384;
const MAXIMUM_QUANTILE_SAMPLES = 10_000;
const MAXIMUM_QUANTILE_CELLS = 500_000;

const quantileConfigSchema = z.strictObject({
  probability: z.number().min(0.0001).max(0.9999).default(QUANTILE_CONFIDENCE_DEFAULTS.probability),
  confidence: z.number().min(0.5).max(0.9999).default(QUANTILE_CONFIDENCE_DEFAULTS.confidence),
  bound: z.enum(["upper", "lower", "two_sided"]).default(QUANTILE_CONFIDENCE_DEFAULTS.bound),
  plan_only: z.boolean().default(QUANTILE_CONFIDENCE_DEFAULTS.plan_only),
  sample_size: z.number().int().min(1).max(MAXIMUM_QUANTILE_SAMPLES).nullable().default(null),
});

const inputDesignConfigSchema = z.strictObject({
  method: z.enum(["lhs", "sobol"]).default(INPUT_DESIGN_DEFAULTS.method),
  sample_size: z.number().int().min(MINIMUM_INPUT_DESIGN_POINTS).max(MAXIMUM_DESIGN_POINTS).default(INPUT_DESIGN_DEFAULTS.sample_size),
});

export type QuantileConfidenceConfig = z.infer<typeof quantileConfigSchema>;
export type InputDesignConfig = z.infer<typeof inputDesignConfigSchema>;
type ExperimentalAnalysisKey = "quantile_confidence" | "space_filling_design";

export function isExperimentAnalysis(key: string): key is ExperimentalAnalysisKey {
  return key === "quantile_confidence" || key === "space_filling_design";
}

export function quantileSampleLimit(inputs: number, outputs: number) {
  return Math.min(MAXIMUM_QUANTILE_SAMPLES, Math.floor(MAXIMUM_QUANTILE_CELLS / (inputs + outputs)));
}

export function inputDesignPointLimit(inputs: number) {
  return Math.min(MAXIMUM_DESIGN_POINTS, Math.floor(MAXIMUM_DESIGN_CELLS / inputs));
}

export function experimentModelError(key: ExperimentalAnalysisKey, model: ModelMetadata, useSurrogate: boolean) {
  if (useSurrogate) return "Use the direct model for this analysis.";
  const dimension = model.input_dimension;
  if (key === "quantile_confidence") {
    if (dimension > MAXIMUM_INPUT_DIMENSION) return "Quantile confidence supports up to 128 inputs.";
    if (quantileSampleLimit(dimension, model.output_dimension) < 2)
      return "The model has too many outputs for the bounded quantile sample.";
    return;
  }
  if (model.dependent_inputs) return "Input design requires independent inputs.";
  if (dimension > MAXIMUM_INPUT_DIMENSION) return "Input design supports up to 128 inputs.";
  if (model.inputs.some(({ kind }) => kind === "discrete" || kind === "mixed"))
    return "Input design requires continuous input marginals.";
  if (new Set(model.inputs.map(({ name }) => name)).size !== dimension)
    return "Input design requires unique input names.";
}

export function experimentConfigurationError(
  key: ExperimentalAnalysisKey,
  config: Record<string, unknown>,
  inputs: number,
  outputs: number,
  outputTargets: readonly number[] = [],
) {
  if (key === "space_filling_design") {
    if (outputTargets.length) return "Input design takes no output target.";
    const parsed = inputDesignConfigSchema.safeParse(config);
    if (!parsed.success) return "Choose a design method and a whole-point budget from 16 to 256.";
    const size = parsed.data.sample_size;
    const maximum = inputDesignPointLimit(inputs);
    if (size > maximum) return `This model allows at most ${maximum.toLocaleString()} design points.`;
    if (parsed.data.method === "sobol" && (size & (size - 1)) !== 0)
      return "A shifted Sobol design needs a power-of-two size.";
    return;
  }
  if (outputTargets.length > 1 || (outputTargets[0] ?? 0) >= outputs)
    return "Choose one existing output for quantile confidence.";
  const parsed = quantileConfigSchema.safeParse(config);
  if (!parsed.success) return "Choose a percentile between 0.01 and 99.99, confidence between 50% and 99.99%, and a valid sample budget.";
  const size = parsed.data.sample_size;
  if (size == null) return;
  if (parsed.data.plan_only) return "Sample planning computes the minimum without a fixed sample size.";
  const maximum = quantileSampleLimit(inputs, outputs);
  if (size > maximum) return `This model allows at most ${maximum.toLocaleString()} quantile samples.`;
}
