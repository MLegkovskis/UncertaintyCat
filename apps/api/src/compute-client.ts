import { getSandbox } from "@cloudflare/sandbox";

import { parseProgressLine } from "./compute-progress";
import type { Env } from "./env";

type ComputeOperation =
  | "validate"
  | "execute"
  | "inspect-data"
  | "fit-data"
  | "fit-data-surrogate"
  | "derive-calibration"
  | "compare-reduction"
  | "serialize-surrogate"
  | "execute-surrogate";

interface SandboxEnvelope {
  status: number;
  body: unknown;
}

export interface ComputeProgress {
  phase: string;
  percent: number;
  message: string;
  indeterminate: boolean;
}

interface ComputeFetchOptions {
  onProgress?: (progress: ComputeProgress) => void;
}

export class ComputeImageUnavailable extends Error {
  constructor() {
    super("The numerical service is updating. Please try again shortly.");
  }
}

function operationFor(path: string): ComputeOperation {
  switch (path) {
    case "/v1/validate": return "validate";
    case "/v1/execute": return "execute";
    case "/v1/data/inspect": return "inspect-data";
    case "/v1/data/fit": return "fit-data";
    case "/v1/data/surrogate": return "fit-data-surrogate";
    case "/v1/calibration/derive": return "derive-calibration";
    case "/v1/reduction/compare": return "compare-reduction";
    case "/v1/surrogates/serialize": return "serialize-surrogate";
    case "/v1/surrogates/execute": return "execute-surrogate";
    default: throw new Error("Unsupported compute path.");
  }
}

function executionRunId(init?: RequestInit): string | null {
  if (!init?.body) return null;
  try {
    const runId = (JSON.parse(String(init.body)) as { run_id?: unknown })
      .run_id;
    return typeof runId === "string" && /^[0-9a-f-]{36}$/i.test(runId)
      ? runId
      : null;
  } catch {
    return null;
  }
}

async function sandboxFetch(
  env: Env,
  path: string,
  init?: RequestInit,
  options: ComputeFetchOptions = {},
): Promise<Response> {
  if (!env.SANDBOX)
    throw new Error("Cloudflare Sandbox binding is unavailable.");
  const tag = env.COMPUTE_IMAGE_TAG;
  if (tag && !/^[a-f0-9]{64}$/.test(tag)) throw new Error("Invalid compute image fingerprint.");
  const operation = operationFor(path);
  const runId = ["execute", "execute-surrogate"].includes(operation)
    ? executionRunId(init)
    : null;
  const sandbox = getSandbox(
    env.SANDBOX,
    runId ? `uq-run-${runId}` : `uq-${crypto.randomUUID()}`,
    {
      enableDefaultSession: false,
    },
  );
  const inputPath = `/workspace/request-${crypto.randomUUID()}.json`;
  const started = Date.now();
  let executingAt: number | undefined;
  let responseStatus: number | undefined;
  let completed = false;
  try {
    if (init?.body) await sandbox.writeFile(inputPath, String(init.body));
    const imageCheck = tag
      ? `[ "$(cat /app/.compute-image 2>/dev/null)" = '${tag}' ] || exit 75; `
      : "";
    const command = imageCheck +
      `cd /app && /app/.venv/bin/python -m services.compute.cli ${operation}` +
      (init?.body ? ` ${inputPath}` : "");
    let stderrBuffer = "";
    executingAt = Date.now();
    const result = await sandbox.exec(command, {
      timeout: 180_000,
      stream: Boolean(options.onProgress),
      onOutput: (stream, data) => {
        if (stream !== "stderr" || !options.onProgress) return;
        stderrBuffer += data;
        const lines = stderrBuffer.split("\n");
        stderrBuffer = lines.pop() ?? "";
        for (const line of lines) {
          const progress = parseProgressLine(line.trim());
          if (progress) options.onProgress(progress);
        }
      },
    });
    if (stderrBuffer && options.onProgress) {
      const progress = parseProgressLine(stderrBuffer.trim());
      if (progress) options.onProgress(progress);
    }
    if (!result.success) {
      if (tag && result.exitCode === 75) throw new ComputeImageUnavailable();
      console.error(
        JSON.stringify({
          event: "isolated_compute_failed",
          operation,
          exitCode: result.exitCode,
          stderrBytes: new TextEncoder().encode(result.stderr).byteLength,
        }),
      );
      throw new Error(
        `Isolated compute exited with status ${result.exitCode}.`,
      );
    }
    const envelope = JSON.parse(result.stdout) as SandboxEnvelope;
    if (
      !Number.isInteger(envelope.status) ||
      envelope.status < 100 ||
      envelope.status > 599
    ) {
      throw new Error("Isolated compute returned an invalid response status.");
    }
    responseStatus = envelope.status;
    completed = true;
    return Response.json(envelope.body, { status: envelope.status });
  } finally {
    const responseAt = Date.now();
    if (!runId || !completed) await sandbox.destroy().catch(() => undefined);
    const finished = Date.now();
    console.info(JSON.stringify({
      event: "sandbox_compute_timing",
      operation,
      status: responseStatus ?? null,
      setup_ms: (executingAt ?? responseAt) - started,
      command_round_trip_ms: executingAt === undefined ? null : responseAt - executingAt,
      cleanup_ms: finished - responseAt,
      total_ms: finished - started,
    }));
  }
}

export async function computeFetch(
  env: Env,
  path: string,
  init?: RequestInit,
  options: ComputeFetchOptions = {},
): Promise<Response> {
  if (env.SANDBOX) return sandboxFetch(env, path, init, options);
  if (!env.COMPUTE_SERVICE_URL)
    throw new Error("No compute backend is configured.");
  options.onProgress?.({
    phase: "openturns",
    percent: 20,
    message: "OpenTURNS computation is active.",
    indeterminate: true,
  });
  return fetch(`${env.COMPUTE_SERVICE_URL}${path}`, {
    ...init,
    headers: {
      ...init?.headers,
      ...(env.UNCERTAINTYCAT_INTERNAL_TOKEN
        ? { Authorization: `Bearer ${env.UNCERTAINTYCAT_INTERNAL_TOKEN}` }
        : {}),
    },
  });
}

export async function destroyRunSandbox(
  env: Env,
  runId: string,
): Promise<void> {
  if (!env.SANDBOX) return;
  const sandbox = getSandbox(env.SANDBOX, `uq-run-${runId}`, {
    enableDefaultSession: false,
  });
  await sandbox.destroy().catch(() => undefined);
}
