import {
  boundedSubsetConfigSchema,
  designConfigurationError,
  morrisBudget,
  pceBudget,
  sobolBudget,
  starterPceDegree,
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
