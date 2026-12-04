import { boundedSubsetConfigSchema } from "@uncertaintycat/contracts";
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
