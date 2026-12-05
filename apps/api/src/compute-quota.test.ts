import { readFileSync, readdirSync } from "node:fs";

import { convertV4MiniflareOptions, Miniflare } from "miniflare";
import { expect, it, vi } from "vitest";

import type { Env } from "./env";

vi.mock("@cloudflare/sandbox", () => ({ getSandbox: vi.fn(), Sandbox: class {} }));
vi.mock("./sandbox", () => ({ IsolatedComputeSandbox: class {} }));
const { app } = await import("./index");

it("exempts only the configured owner and still records and queues its compute tasks", async () => {
  const runtime = new Miniflare(convertV4MiniflareOptions({
    modules: true,
    script: "export default { fetch() { return new Response('ok') } }",
    compatibilityDate: "2026-09-15",
    d1Databases: { DB: "compute-quota-test" },
  }));
  try {
    const db = await runtime.getD1Database("DB");
    const directory = new URL("../migrations/", import.meta.url);
    for (const name of readdirSync(directory).filter((file) => file.endsWith(".sql")).sort()) {
      for (const statement of readFileSync(new URL(name, directory), "utf8").split(/;\s*(?:\r?\n|$)/)) {
        if (statement.trim()) await db.prepare(statement.trim()).run();
      }
    }
    const now = new Date().toISOString();
    await db.batch([
      db.prepare("INSERT INTO projects (id, owner_id, name, created_at, updated_at) VALUES ('project', 'dev-user', 'Fixture', ?, ?)").bind(now, now),
      db.prepare(`INSERT INTO model_versions (id, project_id, version, source_kind, source_key, source_hash, metadata_json, created_at)
                  VALUES ('model', 'project', 1, 'example', 'key', 'hash', '{}', ?)`).bind(now),
      db.prepare(`INSERT INTO usage_ledger (id, owner_id, kind, units, reference_id, created_at)
                  VALUES ('usage', 'dev-user', 'compute_job', 20, 'fixture', ?)`).bind(now),
    ]);
    const send = vi.fn();
    const env = { DB: db, DEV_AUTH_BYPASS: "true", BETTER_AUTH_URL: "http://127.0.0.1:8787", RUN_QUEUE: { send } } as unknown as Env;
    const submit = (exemptOwner?: string) => app.request("/api/v1/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelVersionId: "model", analyses: [{ analysisKey: "monte_carlo" }], idempotencyKey: "test-run" }),
    }, { ...env, COMPUTE_QUOTA_EXEMPT_OWNER_ID: exemptOwner });

    for (const exemptOwner of [undefined, "someone-else"]) {
      const response = await submit(exemptOwner);
      expect(response.status).toBe(429);
      await expect(response.json()).resolves.toMatchObject({ error: { code: "compute_quota_exceeded" } });
    }
    expect(send).not.toHaveBeenCalled();
    const allowed = await submit("dev-user");
    expect(allowed.status).toBe(202);
    await expect(allowed.json()).resolves.toMatchObject({ run: { status: "queued", modelVersionId: "model" } });
    expect((await submit("dev-user")).status).toBe(200);
    expect(send).toHaveBeenCalledTimes(1);
    expect(await db.prepare("SELECT SUM(units) AS units FROM usage_ledger WHERE owner_id = 'dev-user'").first()).toEqual({ units: 21 });
  } finally {
    await runtime.dispose();
  }
}, 30_000);
