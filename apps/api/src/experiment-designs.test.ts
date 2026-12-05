import { expect, it, vi } from "vitest";

import type { Env } from "./env";

vi.mock("@cloudflare/sandbox", () => ({ getSandbox: vi.fn(), Sandbox: class {} }));
vi.mock("./sandbox", () => ({ IsolatedComputeSandbox: class {} }));
const { app } = await import("./index");

it.each([
  { analysisKey: "quantile_confidence", config: { sample_size: 3876 }, code: "invalid_analysis_design" },
  { analysisKey: "quantile_confidence", outputTargets: [1], code: "invalid_analysis_design" },
  { analysisKey: "space_filling_design", config: { sample_size: 129 }, code: "invalid_analysis_design" },
  { analysisKey: "space_filling_design", config: { method: "sobol", sample_size: 127 }, code: "invalid_analysis_design" },
  { analysisKey: "space_filling_design", dependent: true, code: "analysis_incompatible" },
  { analysisKey: "quantile_confidence", surrogate: true, code: "analysis_incompatible" },
  { analysisKey: "rank_sobol", config: { sample_size: 3876 }, code: "invalid_analysis_design" },
  { analysisKey: "rank_sobol", dependent: true, code: "analysis_incompatible" },
  { analysisKey: "rank_sobol", surrogate: true, code: "analysis_incompatible" },
])("rejects inadmissible $analysisKey before queue and accounting", async (scenario) => {
  const first = vi.fn().mockResolvedValue({
    id: "model",
    project_id: "project",
    assessment_json: null,
    metadata_json: JSON.stringify({
      input_dimension: 128,
      output_dimension: 1,
      dependent_inputs: scenario.dependent ?? false,
      inputs: Array.from({ length: 128 }, (_, index) => ({ name: `x${index}`, kind: "continuous" })),
    }),
  });
  const bind = vi.fn().mockReturnValue({ first });
  const prepare = vi.fn().mockReturnValue({ bind });
  const send = vi.fn();
  const env = {
    DB: { prepare }, RUN_QUEUE: { send }, BETTER_AUTH_URL: "http://127.0.0.1:8787", DEV_AUTH_BYPASS: "true",
  } as unknown as Env;
  const response = await app.request("/api/v1/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      modelVersionId: "model",
      ...(scenario.surrogate ? { surrogateModelId: "surrogate" } : {}),
      analyses: [{ analysisKey: scenario.analysisKey, config: scenario.config, outputTargets: scenario.outputTargets }],
    }),
  }, env);
  expect(response.status).toBe(422);
  expect(await response.json()).toMatchObject({ error: { code: scenario.code } });
  expect(prepare).toHaveBeenCalledTimes(1);
  expect(prepare.mock.calls[0]![0]).toContain("p.owner_id = ?");
  expect(send).not.toHaveBeenCalled();
});
