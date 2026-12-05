import { readFileSync, readdirSync } from "node:fs";

import { convertV4MiniflareOptions, Miniflare } from "miniflare";
import { expect, it, vi } from "vitest";

import type { OperatorOverview } from "@uncertaintycat/contracts";
import type { Env } from "./env";

vi.mock("@cloudflare/sandbox", () => ({ getSandbox: vi.fn(), Sandbox: class {} }));
vi.mock("./sandbox", () => ({ IsolatedComputeSandbox: class {} }));
const { app } = await import("./index");

it("reports signup cohorts and distinct study activity from all retained rows with private diagnostics", async () => {
  const runtime = new Miniflare(convertV4MiniflareOptions({
    modules: true,
    script: "export default { fetch() { return new Response('ok') } }",
    compatibilityDate: "2026-09-15",
    d1Databases: { DB: "operator-overview-test" },
  }));
  try {
    const db = await runtime.getD1Database("DB");
    const directory = new URL("../migrations/", import.meta.url);
    for (const name of readdirSync(directory).filter((file) => file.endsWith(".sql")).sort()) {
      for (const statement of readFileSync(new URL(name, directory), "utf8").split(/;\s*(?:\r?\n|$)/)) {
        if (statement.trim()) await db.prepare(statement.trim()).run();
      }
    }
    const now = Date.now();
    const recent = new Date(now - 3_600_000).toISOString();
    const earlier = new Date(now - 8 * 3_600_000).toISOString();
    const yesterday = new Date(now - 25 * 3_600_000).toISOString();
    const old = new Date(now - 40 * 86_400_000).toISOString();
    const future = new Date(now + 86_400_000).toISOString();
    const privateError = "fixture-private-model-excerpt";
    await db.batch([
      db.prepare("INSERT INTO user (id, name, email, createdAt, updatedAt) VALUES ('new', 'New', 'new@example.com', ?, ?)").bind(now - 4 * 3_600_000, now - 4 * 3_600_000),
      db.prepare("INSERT INTO user (id, name, email, createdAt, updatedAt) VALUES ('inactive', 'Inactive', 'inactive@example.com', ?, ?)").bind(now - 2 * 3_600_000, now - 2 * 3_600_000),
      db.prepare("INSERT INTO user (id, name, email, createdAt, updatedAt) VALUES ('old', 'Old', 'old@example.com', ?, ?)").bind(now - 40 * 86_400_000, now - 40 * 86_400_000),
      db.prepare("INSERT INTO user (id, name, email, createdAt, updatedAt) VALUES ('legacy', 'Legacy', 'legacy@example.com', ?, ?)").bind(Math.floor(now / 1000) - 12 * 3600, Math.floor(now / 1000) - 12 * 3600),
      db.prepare("INSERT INTO projects (id, owner_id, name, created_at, updated_at) VALUES ('p-new', 'new', 'New project', ?, ?)").bind(recent, recent),
      db.prepare("INSERT INTO projects (id, owner_id, name, created_at, updated_at) VALUES ('p-old', 'old', 'Old project', ?, ?)").bind(yesterday, yesterday),
      db.prepare("INSERT INTO projects (id, owner_id, name, created_at, updated_at) VALUES ('p-legacy', 'legacy', 'Legacy project', ?, ?)").bind(old, old),
      db.prepare("INSERT INTO datasets (id, project_id, owner_id, name, source_kind, object_key, sha256, row_count, column_metadata_json, created_at) VALUES ('dataset', 'p-legacy', 'legacy', 'Dataset', 'csv', 'private', 'hash', 3, '[]', ?)").bind(earlier),
      db.prepare("INSERT INTO datasets (id, project_id, owner_id, name, source_kind, object_key, sha256, row_count, column_metadata_json, created_at) VALUES ('future', 'p-old', 'old', 'Future', 'csv', 'private', 'hash', 3, '[]', ?)").bind(future),
    ]);
    await db.prepare("INSERT INTO model_versions (id, project_id, version, source_kind, source_key, source_hash, metadata_json, display_name, created_at) VALUES ('model', 'p-new', 1, 'example', 'example', 'hash', '{}', 'Model', ?)")
      .bind(recent).run();
    await db.batch(Array.from({ length: 102 }, (_, index) => db.prepare(
      "INSERT INTO runs (id, owner_id, project_id, model_version_id, status, seed, accuracy_profile, created_at) VALUES (?, 'new', 'p-new', 'model', ?, 1, 'standard', ?)",
    ).bind(`run-${index}`, index === 0 ? "failed" : "succeeded", index === 1 ? earlier : recent)));

    await db.batch([
      db.prepare("INSERT INTO analysis_tasks (id, run_id, analysis_key, status, config_json, output_targets_json, error_json, created_at, completed_at) VALUES ('task', 'run-0', 'sobol', 'failed', '{}', '[]', ?, ?, ?)")
        .bind(JSON.stringify({ code: "compute_failed", message: privateError }), recent, recent),
      db.prepare("INSERT INTO reports (id, run_id, title, status, created_at, updated_at) VALUES ('report', 'run-0', 'Report', 'failed', ?, ?)").bind(recent, recent),
    ]);

    const env = { DB: db, BETTER_AUTH_URL: "http://127.0.0.1:8787", DEV_AUTH_BYPASS: "true", OPERATOR_EMAILS: "developer@localhost" } as unknown as Env;
    const overview = async (query: string): Promise<OperatorOverview> => {
      const response = await app.request(`/api/v1/operator/overview?${query}`, undefined, env);
      expect(response.status).toBe(200);
      expect(response.headers.get("Cache-Control")).toContain("no-store");
      return response.json();
    };
    const result = await overview("hours=24");
    expect(result.summary).toMatchObject({ users: 4, newUsers: 3, activeBuilders: 2, activatedNewUsers: 2, newProjects: 1, runs: 102 });
    expect(result.activityUnit).toBe("hour");
    expect(result.activity).toHaveLength(25);
    expect(result.activity).toContainEqual({ bucketStart: `${recent.slice(0, 13)}:00:00.000Z`, signups: 0, activeBuilders: 1, projects: 1, models: 1, datasets: 0, runs: 101 });
    expect(result.activity.reduce((sum, hour) => sum + hour.runs, 0)).toBe(102);
    expect(result.activity.reduce((sum, hour) => sum + hour.activeBuilders, 0)).toBe(3);
    expect(result.activity.reduce((sum, hour) => sum + hour.signups, 0)).toBe(3);
    expect(result.activity.reduce((sum, hour) => sum + hour.datasets, 0)).toBe(1);
    expect(result.recentRuns).toHaveLength(100);
    const safeError = "The compute service returned an error.";
    expect(result.issues).toEqual([expect.objectContaining({ code: "compute_failed", message: safeError })]);
    expect(result.users).toEqual(expect.arrayContaining([
      expect.objectContaining({ id: "old", periodProjectCount: 0, periodDatasetCount: 0, lastActivityAt: yesterday }),
      expect.objectContaining({ id: "inactive", lastActivityAt: null }),
    ]));

    const [joined, active, week] = await Promise.all([
      overview("hours=24&accounts=new"), overview("hours=24&accounts=active"), overview("hours=168&accounts=all"),
    ]);
    expect(joined.matchedAccounts).toBe(3);
    expect(joined.users.map(({ id }) => id)).toEqual(["inactive", "new", "legacy"]);
    expect(active.matchedAccounts).toBe(2);
    expect(active.users).toMatchObject([
      { id: "new", periodProjectCount: 1, periodModelCount: 1, periodRunCount: 102, periodFailedRunCount: 1, lastActivityAt: recent },
      { id: "legacy", periodDatasetCount: 1, lastActivityAt: earlier },
    ]);
    expect(week.activityUnit).toBe("day");
    expect(week.activity).toHaveLength(8);
    expect(week.summary).toMatchObject({ activeBuilders: 3, activatedNewUsers: 2, newProjects: 2 });

    for (const path of ["/api/v1/operator/projects/p-new?run=run-0", "/api/v1/operator/reports/report"]) {
      const detail = await app.request(path, undefined, env);
      expect(detail.status).toBe(200);
      const body = await detail.text();
      expect(body).not.toContain(privateError);
      expect(body).toContain(safeError);
    }
    expect(JSON.stringify(result)).not.toContain(privateError);
  } finally {
    await runtime.dispose();
  }
}, 30_000);
