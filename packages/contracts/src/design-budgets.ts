import { z } from "zod";

export const MAXIMUM_DESIGN_DIMENSION = 64;
export const MAXIMUM_SOBOL_INTERACTION_DIMENSION = 10;
export const MINIMUM_SOBOL_BASE_SIZE = 64;
const DEFAULT_SOBOL_BASE_SIZE = 1_024;
const MAXIMUM_SOBOL_EVALUATIONS = 50_000;
const MAXIMUM_SOBOL_INPUT_CELLS = 2_000_000;
const MAXIMUM_PCE_TERMS = 512;
const MAXIMUM_PCE_DESIGN_CELLS = 1_048_576;
export const MINIMUM_PCE_TRAINING = 30;
const MAXIMUM_PCE_TRAINING = 10_000;
export const MINIMUM_PCE_VALIDATION = 20;
export const DEFAULT_PCE_VALIDATION = 256;
export const MAXIMUM_PCE_VALIDATION = 2_000;

const scalarAnalysisFields = {
  seed: z.number().int().nonnegative().optional(),
  output_targets: z.array(z.number().int().nonnegative()).max(1).optional(),
};

const sobolConfig = z.object({
  base_sample_size: z.number().int().min(MINIMUM_SOBOL_BASE_SIZE).nullable().optional(),
  second_order: z.boolean().nullable().optional(),
  ...scalarAnalysisFields,
}).strict();

const pceConfig = z.object({
  degree: z.number().int().min(1).max(12).nullable().optional(),
  training_size: z.number().int().min(MINIMUM_PCE_TRAINING).max(MAXIMUM_PCE_TRAINING).nullable().optional(),
  validation_size: z.number().int().min(MINIMUM_PCE_VALIDATION).max(MAXIMUM_PCE_VALIDATION).optional(),
  sparse: z.boolean().optional(),
  ...scalarAnalysisFields,
}).strict();

const formatCount = new Intl.NumberFormat("en-GB").format;

export function sobolBudget(dimension: number, secondOrder: boolean, requested?: number) {
  // OpenTURNS reuses the mixed design blocks for second-order indices in two dimensions.
  const multiplier = 2 + dimension + (secondOrder && dimension !== 2 ? dimension : 0);
  const maximum = Math.floor(
    Math.min(MAXIMUM_SOBOL_EVALUATIONS, Math.floor(MAXIMUM_SOBOL_INPUT_CELLS / dimension)) / multiplier,
  );
  const baseSize = requested ?? Math.min(DEFAULT_SOBOL_BASE_SIZE, maximum);
  return { baseSize, maximum, evaluations: multiplier * baseSize };
}

export function pceBudget(dimension: number, degree: number) {
  // Count total-degree monomials, including the constant. OpenTURNS builds the basis.
  let terms = 1;
  for (let i = 1; i <= degree; i += 1) terms = Math.round((terms * (dimension + i)) / i);
  return {
    terms,
    maximumTerms: MAXIMUM_PCE_TERMS,
    suggestedTraining: Math.max(256, 2 * terms),
    maximumTraining: Math.min(MAXIMUM_PCE_TRAINING, Math.floor(MAXIMUM_PCE_DESIGN_CELLS / terms)),
  };
}

export function starterPceDegree(dimension: number) {
  return [3, 2, 1].find((degree) => pceBudget(dimension, degree).terms <= MAXIMUM_PCE_TERMS) ?? 1;
}

export function designConfigurationError(
  method: "pce" | "sobol",
  config: Record<string, unknown>,
  dimension: number,
): string | undefined {
  if (dimension > MAXIMUM_DESIGN_DIMENSION)
    return `${method === "pce" ? "Polynomial chaos" : "Sobol analysis"} is limited to 64 inputs. Use screening to reduce the model.`;
  if (method === "sobol") {
    const parsed = sobolConfig.safeParse(config);
    if (!parsed.success) return "Choose a whole Sobol base sample size of at least 64.";
    const secondOrder = parsed.data.second_order === true;
    if (secondOrder && (dimension < 2 || dimension > MAXIMUM_SOBOL_INTERACTION_DIMENSION))
      return "Second-order Sobol indices require between 2 and 10 inputs in this workspace.";
    const { baseSize, maximum } = sobolBudget(dimension, secondOrder, parsed.data.base_sample_size ?? undefined);
    if (baseSize > maximum)
      return `Use at most ${formatCount(maximum)} Sobol base samples for this dimension and interaction setting, or reduce the number of inputs.`;
    return undefined;
  }
  const parsed = pceConfig.safeParse(config);
  if (!parsed.success) return "Choose a PCE degree from 1 to 12, 30–10,000 training points and 20–2,000 validation points.";
  const degree = parsed.data.degree ?? starterPceDegree(dimension);
  const { terms, maximumTerms, suggestedTraining, maximumTraining } = pceBudget(dimension, degree);
  if (terms > maximumTerms)
    return `Degree ${degree} across ${dimension} inputs requires ${formatCount(terms)} candidate terms. Reduce the degree or inputs to stay within ${formatCount(maximumTerms)} terms.`;
  const training = parsed.data.training_size ?? suggestedTraining;
  if (training > maximumTraining)
    return `This basis allows at most ${formatCount(maximumTraining)} training evaluations. Reduce the training budget or the polynomial degree.`;
  if (parsed.data.sparse === false && training <= terms)
    return `Dense PCE needs more than ${formatCount(terms)} training points for this basis. Increase the budget, reduce the degree, or use sparse selection.`;
}
