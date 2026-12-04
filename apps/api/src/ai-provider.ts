import { createOpenAI, type OpenAIResponsesProviderOptions } from "@ai-sdk/openai";

import type { Env } from "./env";

export const OPENAI_MODEL = "gpt-6.1-terra";
const model = { modelId: OPENAI_MODEL, label: "OpenAI · GPT-6.1 Terra" };

export const openAiOptions = {
  openai: {
    store: false,
    reasoningEffort: "none",
    parallelToolCalls: false,
    strictJsonSchema: true,
  } satisfies OpenAIResponsesProviderOptions,
};

export function aiRuntime(env: Env) {
  return {
    provider: "openai" as const,
    models: { modelUnderstanding: model, reportChat: model },
    configured: Boolean(env.OPENAI_API_KEY?.trim()),
  };
}

export function createAiLanguageModel(env: Env) {
  const apiKey = env.OPENAI_API_KEY?.trim();
  if (!apiKey) throw new Error("OPENAI_API_KEY is not configured.");
  return createOpenAI({ apiKey, baseURL: "https://api.openai.com/v1" }).responses(OPENAI_MODEL);
}

export function modelUnderstandingCacheVersion(modelVersionId: string, promptVersion: string) {
  return `${promptVersion}:openai:${OPENAI_MODEL}:${modelVersionId}`;
}
