import { describe, expect, it } from "vitest";

import { aiRuntime, createAiLanguageModel, modelUnderstandingCacheVersion, openAiOptions } from "./ai-provider";
import type { Env } from "./env";

describe("OpenAI Responses configuration", () => {
  it("uses the same Terra model for both bounded AI features", () => {
    const env = { OPENAI_API_KEY: "unit-test-key" } as Env;
    expect(aiRuntime(env)).toMatchObject({
      provider: "openai",
      configured: true,
      models: {
        modelUnderstanding: { modelId: "gpt-6.1-terra" },
        reportChat: { modelId: "gpt-6.1-terra" },
      },
    });
    expect(createAiLanguageModel(env).modelId).toBe("gpt-6.1-terra");
    expect(aiRuntime({} as Env).configured).toBe(false);
  });

  it("scopes cached briefs to the immutable model version", () => {
    expect(modelUnderstandingCacheVersion("model-a", "3.0.0")).toBe("3.0.0:openai:gpt-6.1-terra:model-a");
    expect(modelUnderstandingCacheVersion("model-a", "3.0.0")).not.toBe(
      modelUnderstandingCacheVersion("model-b", "3.0.0"),
    );
  });

  it("disables provider storage and parallel tool calls", () => {
    expect(openAiOptions.openai).toMatchObject({
      store: false,
      parallelToolCalls: false,
      strictJsonSchema: true,
    });
  });
});
