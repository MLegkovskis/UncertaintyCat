import { z } from "zod";

import type { ModelMetadata } from "./index";

const MAXIMUM_INPUTS = 128;
const MAXIMUM_CELLS = 500_000;
const MINIMUM_SAMPLES = 64;
const MAXIMUM_SAMPLES = 10_000;
const rankSobolConfig = z.strictObject({
  sample_size: z.number().int().min(MINIMUM_SAMPLES).max(MAXIMUM_SAMPLES).nullable().optional(),
});

type SampleDimensions = Pick<ModelMetadata, "input_dimension" | "output_dimension">;

export function rankSobolSampleLimit(model?: SampleDimensions) {
  const columns = model ? model.input_dimension + model.output_dimension : 1;
  return Math.min(MAXIMUM_SAMPLES, Math.floor(MAXIMUM_CELLS / columns));
}

export function rankSobolModelError(model: ModelMetadata, useSurrogate: boolean) {
  if (useSurrogate) return "Use the direct model for rank-based Sobol.";
  if (model.dependent_inputs) return "Rank-based Sobol requires independent inputs.";
  if (model.input_dimension > MAXIMUM_INPUTS) return "Rank-based Sobol supports up to 128 inputs.";
  if (model.inputs.some(({ kind }) => kind === "discrete" || kind === "mixed"))
    return "Rank-based Sobol requires continuous input marginals.";
  if (rankSobolSampleLimit(model) < MINIMUM_SAMPLES)
    return "The model exceeds the bounded rank-based Sobol sample.";
}

export function rankSobolConfigurationError(config: Record<string, unknown>, model: ModelMetadata, outputs: number[]) {
  if (outputs.length > 1 || (outputs[0] ?? 0) >= model.output_dimension)
    return "Choose one existing output for rank-based Sobol.";
  const parsed = rankSobolConfig.safeParse(config);
  if (!parsed.success) return "Choose a whole rank-based Sobol sample size from 64 to 10,000.";
  const maximum = rankSobolSampleLimit(model);
  if (parsed.data.sample_size != null && parsed.data.sample_size > maximum)
    return `This model allows at most ${maximum.toLocaleString("en-GB")} rank Sobol samples.`;
}
