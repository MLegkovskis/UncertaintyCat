import { z } from "zod";

const MAX_ROWS = 250;
const MAX_OPERATING_INPUTS = 31;
const finiteRow = z.array(z.number()).min(1).max(MAX_OPERATING_INPUTS);

export const heldOutObservationsSchema = z.strictObject({
  input_names: z.array(z.string().min(1)).min(1).max(MAX_OPERATING_INPUTS),
  output_name: z.string().min(1).max(200),
  inputs: z.array(finiteRow).min(1).max(MAX_ROWS),
  outputs: z.array(z.number()).min(1).max(MAX_ROWS),
}).refine(
  (data) => data.inputs.length === data.outputs.length &&
    data.inputs.every((row) => row.length === data.input_names.length),
  "Every held-out observation must match the named columns.",
);

export const createCalibratedModelSchema = z.strictObject({
  displayName: z.string().trim().min(1).max(120),
  heldOut: heldOutObservationsSchema,
  confirmed: z.literal(true),
});

const predictionMetrics = z.strictObject({
  rmse: z.number().nonnegative(),
  mae: z.number().nonnegative(),
  mean_residual: z.number(),
  max_absolute_residual: z.number().nonnegative(),
});

export const calibrationValidationSchema = z.strictObject({
  schema_version: z.literal("1.0.0"),
  data_sha256: z.string().regex(/^[a-f0-9]{64}$/),
  input_names: z.array(z.string().min(1)).min(1).max(MAX_OPERATING_INPUTS),
  output_name: z.string().min(1),
  source_output_index: z.number().int().nonnegative(),
  openturns_version: z.string().min(1),
  fixed_parameters: z.array(z.strictObject({
    index: z.number().int().nonnegative(),
    name: z.string().min(1),
    value: z.number(),
  })).min(1).max(8),
  reproduced_fit_rows: z.number().int().positive().max(MAX_ROWS),
  operating_inputs: z.literal("parent_marginal"),
  rows: z.array(z.strictObject({
    inputs: finiteRow,
    observed: z.number(),
    starting_prediction: z.number(),
    fitted_prediction: z.number(),
  })).min(1).max(MAX_ROWS),
  starting: predictionMetrics,
  fitted: predictionMetrics,
  rows_outside_fit_ranges: z.number().int().nonnegative().max(MAX_ROWS),
  rows_at_fit_inputs: z.number().int().nonnegative().max(MAX_ROWS),
});

export type CreateCalibratedModel = z.infer<typeof createCalibratedModelSchema>;
export type CalibrationValidation = z.infer<typeof calibrationValidationSchema>;
