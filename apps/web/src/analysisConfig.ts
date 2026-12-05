import { isExperimentAnalysis, rankSobolSampleLimit, type ModelAssessment, type ModelMetadata } from "@uncertaintycat/contracts";

export const ANALYSIS_DEFAULTS = {
  sampleSize: 1_000,
  targetHsicPermutations: 100,
  reliabilityEvaluations: 20_000,
  subsetSampleSize: 2_000,
} as const;

export type ReliabilityMethod =
  | "FORM"
  | "SORM"
  | "MONTE_CARLO"
  | "DIRECTIONAL_SAMPLING"
  | "SUBSET_SAMPLING";

export type ReliabilityConfig = {
  method: ReliabilityMethod;
  threshold: number;
  operator: ">" | ">=" | "<" | "<=";
  maximum_evaluations: number;
  target_coefficient_of_variation?: number;
  subset_sample_size?: number;
};

export type TargetHsicConfig = {
  threshold: number;
  operator: "<=" | ">=";
  permutations: number;
};

export function usesSharedSampleSize(key: string) {
  return key !== "sobol" && key !== "reliability" && !isExperimentAnalysis(key);
}

export function analysisConfig(
  key: string,
  sampleSize: number,
  model: {
    assessment?: Pick<ModelAssessment, "recommendations"> | null;
    metadata?: Pick<ModelMetadata, "input_dimension" | "output_dimension">;
  },
  reliability: ReliabilityConfig,
  targetHsic: TargetHsicConfig,
  sobol: { base_sample_size?: number; second_order: boolean } = { second_order: false },
): Record<string, unknown> {
  switch (key) {
    case "ancova":
      return {
        training_size: Math.max(64, Math.min(sampleSize, 10_000)),
        validation_size: Math.max(
          64,
          Math.min(Math.ceil(sampleSize / 2), 2_000),
        ),
        ancova_sample_size: Math.max(128, Math.min(sampleSize * 2, 20_000)),
      };
    case "sobol":
      return sobol;
    case "rank_sobol":
      return { sample_size: Math.min(sampleSize, rankSobolSampleLimit(model.metadata)) };
    case "taylor":
      return { validation_size: Math.max(64, Math.min(sampleSize, 5_000)) };
    case "reliability":
      return reliability;
    case "target_hsic": {
      const maximum = Number(
        model.assessment?.recommendations.find(
          (recommendation) => recommendation.capability === "target_hsic",
        )?.safe_config?.maximum_sample_size ?? 250,
      );
      return {
        sample_size: Math.max(50, Math.min(sampleSize, maximum)),
        ...targetHsic,
      };
    }
    case "hsic": {
      const recommendation = model.assessment?.recommendations.find(
        (candidate) => candidate.capability === "hsic",
      );
      const maximum = Number(
        recommendation?.safe_config?.maximum_sample_size ?? 250,
      );
      return {
        sample_size: Math.max(30, Math.min(sampleSize, maximum)),
        permutations: Number(recommendation?.safe_config?.permutations ?? 100),
      };
    }
    case "fast":
      return { sample_size: Math.max(65, sampleSize) };
    default:
      return { sample_size: sampleSize };
  }
}
