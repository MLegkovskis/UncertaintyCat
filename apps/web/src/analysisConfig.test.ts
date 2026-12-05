import {
  boundedSubsetConfigSchema,
  designConfigurationError,
  experimentConfigurationError,
  experimentModelError,
  INPUT_DESIGN_DEFAULTS,
  inputDesignPointLimit,
  morrisBudget,
  pceBudget,
  QUANTILE_CONFIDENCE_DEFAULTS,
  quantileSampleLimit,
  rankSobolConfigurationError,
  rankSobolModelError,
  rankSobolSampleLimit,
  sobolBudget,
  starterPceDegree,
  type ModelMetadata,
} from "@uncertaintycat/contracts";
import { describe, expect, it } from "vitest";

import { ANALYSIS_DEFAULTS, analysisConfig } from "./analysisConfig";

const failureEvent = { threshold: 0, operator: ">" } as const;
const targetRegion = {
  threshold: 0,
  operator: ">=",
  permutations: ANALYSIS_DEFAULTS.targetHsicPermutations,
} as const;
const subset = {
  ...failureEvent,
  method: "SUBSET_SAMPLING",
  maximum_evaluations: ANALYSIS_DEFAULTS.reliabilityEvaluations,
  subset_sample_size: ANALYSIS_DEFAULTS.subsetSampleSize,
} as const;

function assessedLimits(capability: "hsic" | "target_hsic", maximum: number) {
  return {
    assessment: {
      recommendations: [{
        capability,
        status: "available" as const,
        priority: 1,
        rationale_codes: [],
        compatibility_warnings: [],
        safe_config: { maximum_sample_size: maximum, permutations: 100 },
      }],
    },
  };
}

describe("analysis request defaults", () => {
  it("bounds rank-based Sobol at 128 inputs while preserving the first-order default", () => {
    const metadata = {
      input_dimension: 128,
      output_dimension: 1,
      dependent_inputs: false,
      inputs: [{ kind: "continuous" }],
    } as ModelMetadata;
    expect(rankSobolSampleLimit(metadata)).toBe(3875);
    expect(analysisConfig("rank_sobol", 1000, { metadata }, subset, targetRegion)).toEqual({ sample_size: 1000 });
    expect(analysisConfig("rank_sobol", 20_000, { metadata }, subset, targetRegion)).toEqual({ sample_size: 3875 });
    expect(rankSobolConfigurationError({ sample_size: 3875 }, metadata, [0])).toBeUndefined();
    expect(rankSobolConfigurationError({ sample_size: 3876 }, metadata, [0])).toContain("3,875");
    expect(rankSobolConfigurationError({}, metadata, [1])).toContain("existing output");
    expect(rankSobolModelError({ ...metadata, input_dimension: 129 }, false)).toContain("up to 128 inputs");
    expect(rankSobolModelError({ ...metadata, dependent_inputs: true }, false)).toContain("independent inputs");
  });

  it("bounds quantile samples at the maximum dimension while admitting automatic planning", () => {
    expect(QUANTILE_CONFIDENCE_DEFAULTS).toMatchObject({ probability: 0.99, confidence: 0.95, bound: "upper" });
    expect(quantileSampleLimit(128, 1)).toBe(3875);
    expect(experimentConfigurationError("quantile_confidence", QUANTILE_CONFIDENCE_DEFAULTS, 128, 1)).toBeUndefined();
    expect(experimentConfigurationError("quantile_confidence", { sample_size: 3875 }, 128, 1)).toBeUndefined();
    expect(experimentConfigurationError("quantile_confidence", { sample_size: 3876 }, 128, 1)).toContain("3,875");
    expect(experimentConfigurationError("quantile_confidence", { plan_only: true, sample_size: 299 }, 128, 1)).toContain("without a fixed sample size");
    expect(experimentConfigurationError("quantile_confidence", {}, 128, 2, [1])).toBeUndefined();
    expect(experimentConfigurationError("quantile_confidence", {}, 128, 2, [2])).toContain("existing output");
  });

  it("keeps the LHS and shifted Sobol design defaults usable at 128 inputs", () => {
    expect(inputDesignPointLimit(1)).toBe(256);
    expect(inputDesignPointLimit(128)).toBe(128);
    expect(experimentConfigurationError("space_filling_design", INPUT_DESIGN_DEFAULTS, 128, 1)).toBeUndefined();
    expect(experimentConfigurationError("space_filling_design", { ...INPUT_DESIGN_DEFAULTS, method: "sobol" }, 128, 1)).toBeUndefined();
    expect(experimentConfigurationError("space_filling_design", { sample_size: 129 }, 128, 1)).toContain("at most 128");
    expect(experimentConfigurationError("space_filling_design", { method: "sobol", sample_size: 127 }, 128, 1)).toContain("power-of-two");
    expect(experimentConfigurationError("space_filling_design", {}, 128, 1, [0])).toContain("no output target");
    const model = { input_dimension: 128, output_dimension: 1, dependent_inputs: true } as ModelMetadata;
    expect(experimentModelError("space_filling_design", model, false)).toContain("independent inputs");
    expect(experimentModelError("quantile_confidence", model, false)).toBeUndefined();
    expect(experimentModelError("quantile_confidence", model, true)).toContain("direct model");
  });

  it("matches feasible Morris grids at one input and at the maximum dimension", () => {
    expect(morrisBudget(1, 6)).toEqual({ maximum: 9, trajectories: 9, evaluations: 18 });
    expect(designConfigurationError("morris", { trajectories: 10 }, 1)).toMatch(/at most 9/);
    expect(morrisBudget(2, 4).maximum).toBe(18);
    expect(morrisBudget(128, 6)).toEqual({ maximum: 30, trajectories: 10, evaluations: 1290 });
    expect(designConfigurationError("morris", { trajectories: 31 }, 128)).toMatch(/at most 30/);
    expect(designConfigurationError("morris", {}, 129)).toMatch(/at most 128 inputs/);
  });

  it("shows the exact Sobol evaluation count and bounds the maximum-dimensional default", () => {
    expect(sobolBudget(2, true, 1000).evaluations).toBe(4_000);
    expect(sobolBudget(3, true, 1000).evaluations).toBe(8_000);
    expect(sobolBudget(64, false)).toEqual({ baseSize: 473, maximum: 473, evaluations: 31_218 });
    expect(designConfigurationError("sobol", { base_sample_size: 474 }, 64)).toMatch(/at most 473/);
    expect(designConfigurationError("sobol", { second_order: true }, 11)).toMatch(/between 2 and 10/);
    expect(analysisConfig("sobol", 20_000, {}, subset, targetRegion)).toEqual({ second_order: false });
  });

  it("chooses a bounded PCE starting design and rejects excess terms or dense undersampling", () => {
    expect(starterPceDegree(3)).toBe(3);
    expect(starterPceDegree(20)).toBe(2);
    expect(starterPceDegree(64)).toBe(1);
    expect(pceBudget(64, 1)).toMatchObject({ terms: 65, suggestedTraining: 256 });
    expect(designConfigurationError("pce", {}, 64)).toBeUndefined();
    expect(designConfigurationError("pce", { degree: 3 }, 13)).toMatch(/560 candidate terms/);
    expect(designConfigurationError("pce", { degree: 3, training_size: 2305 }, 12)).toMatch(/at most 2,304/);
    expect(designConfigurationError("pce", { degree: 3, training_size: 455, sparse: false }, 12)).toMatch(/more than 455/);
  });

  it("caps HSIC at the validated sample limit", () => {
    const config = analysisConfig("hsic", 1_000, assessedLimits("hsic", 400), subset, targetRegion);
    expect(config).toEqual({ sample_size: 400, permutations: 100 });
    expect(400 ** 2 * 9 * 104).toBeLessThanOrEqual(150_000_000);
    expect(401 ** 2 * 9 * 104).toBeGreaterThan(150_000_000);
  });

  it("keeps target HSIC defaults safe at twenty inputs", () => {
    const config = analysisConfig("target_hsic", ANALYSIS_DEFAULTS.sampleSize, assessedLimits("target_hsic", 250), subset, targetRegion);
    expect(config).toEqual({ ...targetRegion, sample_size: 250 });
    expect(250 ** 2 * 21 * 104).toBeLessThanOrEqual(150_000_000);
  });

  it("uses the bounded subset defaults at twenty inputs", () => {
    const value = boundedSubsetConfigSchema.parse(
      analysisConfig("reliability", ANALYSIS_DEFAULTS.sampleSize, {}, subset, targetRegion),
    );
    expect(value.maximum_evaluations).toBe(20_000);
    expect(value.subset_sample_size).toBe(2_000);
    expect(value.maximum_evaluations / value.subset_sample_size).toBe(10);
    expect(boundedSubsetConfigSchema.safeParse({ ...value, maximum_evaluations: 50_001 }).success).toBe(false);
  });
});
