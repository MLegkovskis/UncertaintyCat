import { generateKeyPairSync, sign } from "node:crypto";
import { readFileSync } from "node:fs";

import { convertV4MiniflareOptions, Miniflare } from "miniflare";
import { describe, expect, it, vi } from "vitest";

import type { Env } from "./env";

vi.mock("@cloudflare/sandbox", () => ({
  getSandbox: vi.fn(),
  Sandbox: class {},
}));
vi.mock("./sandbox", () => ({ IsolatedComputeSandbox: class {} }));

const { app } = await import("./index");

const unauthenticatedEnv = {
  DB: {},
  BETTER_AUTH_URL: "https://uncertaintycat.test",
  BETTER_AUTH_SECRET: "test-fixture-secret-for-signing-isolated-auth-sessions",
} as unknown as Env;

function cookies(response: Response) {
  return response.headers.getSetCookie().map((value) => value.split(";", 1)[0]).join("; ");
}

describe("authenticated application boundary", () => {
  it("checks the Better Auth session backend independently of Cloudflare discovery", async () => {
    const response = await app.request("/api/auth/ok", undefined, {
      ...unauthenticatedEnv,
      CLOUDFLARE_ACCESS_CLIENT_ID: "test-client",
      CLOUDFLARE_ACCESS_CLIENT_SECRET: "test-secret",
      CLOUDFLARE_ACCESS_ISSUER: "https://example.com/oidc",
    });
    expect(response.status).toBe(200);
  });

  it("signs in and revokes an operator with a signed Cloudflare OIDC profile", async () => {
    const miniflare = new Miniflare(
      convertV4MiniflareOptions({
        modules: true,
        script: "export default { fetch() { return new Response('ok') } }",
        compatibilityDate: "2026-09-15",
        d1Databases: { DB: "auth-integration-test" },
      }),
    );
    try {
      const db = await miniflare.getD1Database("DB");
      const migration = (name: string) =>
        readFileSync(new URL(`../migrations/${name}`, import.meta.url), "utf8");
      for (const name of [
        "0001_initial.sql",
        "0002_auth_account_issuer.sql",
        "0008_auth_account_issuer_compat.sql",
      ]) {
        // D1's exec() expects each statement on one line; migrations deliberately
        // use readable multi-line SQL, so apply statements through prepared D1.
        for (const statement of migration(name).split(/;\s*(?:\r?\n|$)/)) {
          if (statement.trim()) await db.prepare(statement.trim()).run();
        }
      }
      const issuer = "https://callback.identity.example.test/oidc";
      const discoveryUrl = `${issuer}/.well-known/openid-configuration`;
      const keys = generateKeyPairSync("rsa", { modulusLength: 2048 });
      const jwk = { ...keys.publicKey.export({ format: "jwk" }), kid: "fixture", alg: "RS256", use: "sig" };
      let nonce: string | null = null;
      let exchange = "";
      const discovery = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
        const url = input instanceof Request ? input.url : String(input);
        if (url === `${issuer}/jwks`) return Response.json({ keys: [jwk] });
        if (url === `${issuer}/token`) {
          exchange = init?.body ? String(init.body) : input instanceof Request ? await input.text() : "";
          const encode = (part: unknown) => Buffer.from(JSON.stringify(part)).toString("base64url");
          const now = Math.floor(Date.now() / 1000);
          const claims = encode({ iss: issuer, aud: "test-client", sub: "cloudflare-fixture-user",
            iat: now, exp: now + 300, nonce, email: "operator@example.test", name: "Test Operator" });
          const payload = `${encode({ alg: "RS256", kid: "fixture" })}.${claims}`;
          const token = `${payload}.${sign("RSA-SHA256", Buffer.from(payload), keys.privateKey).toString("base64url")}`;
          return Response.json({ id_token: token, access_token: "fixture-provider-token", token_type: "Bearer", expires_in: 300 });
        }
        if (url === `${issuer}/userinfo`)
          return Response.json({ sub: "cloudflare-fixture-user", email: "operator@example.test", name: "Test Operator" });
        if (url !== discoveryUrl) throw new Error(`Unexpected identity-provider request: ${url}`);
        return Response.json({
          issuer,
          authorization_endpoint: `${issuer}/authorize`,
          token_endpoint: `${issuer}/token`,
          userinfo_endpoint: `${issuer}/userinfo`,
          jwks_uri: `${issuer}/jwks`,
          response_types_supported: ["code"],
          subject_types_supported: ["public"],
          id_token_signing_alg_values_supported: ["RS256"],
          code_challenge_methods_supported: ["S256"],
        });
      });
      try {
        const env = {
          ...unauthenticatedEnv,
          DB: db,
          CLOUDFLARE_ACCESS_CLIENT_ID: "test-client",
          CLOUDFLARE_ACCESS_CLIENT_SECRET: "test-secret",
          CLOUDFLARE_ACCESS_ISSUER: issuer,
          OPERATOR_EMAILS: "operator@example.test",
        } as Env;
        const returnUrl = "https://uncertaintycat.test/operator/projects/project-id?run=fixture-run";
        const signIn = (callbackURL: string) => app.request(
          "https://uncertaintycat.test/api/auth/sign-in/social",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Origin: "https://uncertaintycat.test",
            },
            body: JSON.stringify({
              provider: "cloudflare",
              callbackURL,
            }),
          },
          env,
        );
        const untrustedReturn = await signIn("https://other-origin.test/operator");
        expect(untrustedReturn.status).toBe(403);
        expect(untrustedReturn.headers.get("set-cookie")).toBeNull();
        await expect(untrustedReturn.json()).resolves.toMatchObject({ code: "INVALID_CALLBACK_URL" });
        const response = await signIn(returnUrl);
        expect(response.status).toBe(200);
        const result = (await response.json()) as { url?: string };
        expect(result.url).toBeDefined();
        const authorizeUrl = new URL(result.url!);
        expect(authorizeUrl.origin).toBe("https://callback.identity.example.test");
        expect(authorizeUrl.pathname).toBe("/oidc/authorize");
        expect(authorizeUrl.searchParams.get("client_id")).toBe("test-client");
        expect(authorizeUrl.searchParams.get("redirect_uri")).toBe(
          "https://uncertaintycat.test/api/auth/callback/cloudflare",
        );
        expect(authorizeUrl.searchParams.get("code_challenge_method")).toBe("S256");
        const state = authorizeUrl.searchParams.get("state");
        expect(state).toBeTruthy();
        nonce = authorizeUrl.searchParams.get("nonce");
        expect(nonce).toBeTruthy();
        expect(discovery).toHaveBeenCalled();
        expect(response.headers.get("cache-control")).toContain("no-store");

        const callback = await app.request(
          `https://uncertaintycat.test/api/auth/callback/cloudflare?${new URLSearchParams({ code: "fixture", state: state! })}`,
          { headers: { Cookie: cookies(response) } }, env,
        );
        expect(callback.status).toBe(302);
        expect(callback.headers.get("location")).toBe(returnUrl);
        expect(new URLSearchParams(exchange).get("code_verifier")).toBeTruthy();
        const sessionCookie = callback.headers.getSetCookie().find((cookie) => cookie.includes("session_token="));
        expect(sessionCookie).toMatch(/;\s*HttpOnly\b/i);
        expect(sessionCookie).toMatch(/;\s*Secure\b/i);
        const userCookie = cookies(callback);
        const providerCallsAfterLogin = discovery.mock.calls.length;
        const session = () => app.request("https://uncertaintycat.test/api/v1/session", { headers: { Cookie: userCookie } }, env);
        await expect((await session()).json()).resolves.toMatchObject({ identity: { authenticated: true, operator: true } });
        expect(await db.prepare("SELECT emailVerified FROM user").first()).toEqual({ emailVerified: 0 });
        await db.prepare("DELETE FROM account WHERE providerId='cloudflare'").run();
        await expect((await session()).json()).resolves.toMatchObject({ identity: { authenticated: true, operator: false } });
        expect((await app.request("https://uncertaintycat.test/api/v1/operator/overview", { headers: { Cookie: userCookie } }, env)).status).toBe(403);

        const logout = await app.request("https://uncertaintycat.test/api/auth/sign-out", {
          method: "POST", headers: { Cookie: userCookie, Origin: "https://uncertaintycat.test" },
        }, env);
        expect(logout.status).toBe(200);
        await expect((await session()).json()).resolves.toMatchObject({ identity: { authenticated: false, operator: false } });
        expect(discovery).toHaveBeenCalledTimes(providerCallsAfterLogin);
      } finally {
        discovery.mockRestore();
      }
    } finally {
      await miniflare.dispose();
    }
  });

  it("fails closed if a public deployment has no signing secret", async () => {
    const env = {
      ...unauthenticatedEnv,
      CLOUDFLARE_ACCESS_CLIENT_ID: "test-client",
      CLOUDFLARE_ACCESS_CLIENT_SECRET: "test-secret",
      CLOUDFLARE_ACCESS_ISSUER: "https://example.com/oidc",
    };
    delete env.BETTER_AUTH_SECRET;
    const response = await app.request("https://uncertaintycat.test/api/auth/ok", undefined, env);
    expect(response.status).toBe(503);
    expect(response.headers.get("cache-control")).toContain("no-store");
    await expect(response.json()).resolves.toMatchObject({ error: { code: "auth_unavailable" } });
    const session = await app.request("https://uncertaintycat.test/api/v1/session", undefined, env);
    await expect(session.json()).resolves.toMatchObject({ identity: { authenticated: false }, providers: [] });
  });

  it("keeps unused provider credential endpoints and loopback CORS off the public origin", async () => {
    const response = await app.request("https://uncertaintycat.test/api/auth/get-access-token", { method: "POST" }, unauthenticatedEnv);
    expect(response.status).toBe(404);
    const session = await app.request("https://uncertaintycat.test/api/v1/session", {
      headers: { Origin: "http://localhost:5173" },
    }, unauthenticatedEnv);
    expect(session.headers.get("access-control-allow-origin")).toBeNull();
  });

  it("rejects sign-in requests from an untrusted origin", async () => {
    const response = await app.request("https://uncertaintycat.test/api/auth/sign-in/social", {
      method: "POST",
      headers: { "Content-Type": "application/json", Origin: "https://other-origin.test" },
      body: JSON.stringify({ provider: "cloudflare", callbackURL: "/studies" }),
    }, unauthenticatedEnv);
    expect(response.status).toBe(403);
    expect(response.headers.get("set-cookie")).toBeNull();
  });

  it("keeps health and session discovery public without creating a guest identity", async () => {
    const health = await app.request("/health", undefined, unauthenticatedEnv);
    expect(health.status).toBe(200);

    const session = await app.request(
      "/api/v1/session",
      undefined,
      unauthenticatedEnv,
    );
    expect(session.status).toBe(200);
    await expect(session.json()).resolves.toMatchObject({
      identity: { ownerId: "", authenticated: false },
      providers: [],
      ai: {
        provider: "openai",
        configured: false,
        modelUnderstanding: { modelId: "gpt-6.1-terra" },
        reportChat: { modelId: "gpt-6.1-terra" },
      },
    });
    expect(session.headers.get("set-cookie") ?? "").not.toContain(
      "uncertaintycat_guest",
    );
  });

  it.each([
    "/api/v1/analyses/catalog",
    "/api/v1/examples",
    "/api/v1/projects",
    "/api/v1/operator/overview",
    "/api/v1/operator/projects/project-id",
    "/api/v1/operator/reports/run-id",
    "/api/v1/runs",
    "/api/v1/reports/report-id",
    "/api/v1/reports/report-id/export?format=input-design&task=task-id",
    "/api/v1/shared-reports/share-token",
    "/api/v1/model-versions/model-id/calibration-validation",
    "/api/v1/projects/project-id/model-evidence",
    "/api/v1/model-versions/model-id/comparisons",
    "/api/v1/reduction-comparisons/comparison-id",
  ])("rejects unauthenticated access to %s", async (path) => {
    const response = await app.request(path, undefined, unauthenticatedEnv);
    expect(response.status).toBe(401);
    await expect(response.json()).resolves.toMatchObject({
      error: { code: "authentication_required" },
    });
  });

  it.each([
    "/api/v1/runs/run-id/calibration/task-id/fitted-model",
    "/api/v1/model-versions/model-id/comparisons",
  ])("requires authentication before accepting work at %s", async (path) => {
    const response = await app.request(
      path,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" },
      unauthenticatedEnv,
    );
    expect(response.status).toBe(401);
  });

  it("keeps operational telemetry behind a separate operator allowlist", async () => {
    const ordinaryUserEnv = {
      DB: {},
      BETTER_AUTH_URL: "http://127.0.0.1:8787",
      DEV_AUTH_BYPASS: "true",
      OPERATOR_EMAILS: "someone-else@example.com",
    } as unknown as Env;
    for (const path of [
      "/api/v1/operator/overview",
      "/api/v1/operator/projects/project-id",
      "/api/v1/operator/reports/run-id",
    ]) {
      const denied = await app.request(path, undefined, ordinaryUserEnv);
      expect(denied.status).toBe(403);
      await expect(denied.json()).resolves.toMatchObject({
        error: { code: "operator_access_required" },
      });
    }

    const operatorSession = await app.request("/api/v1/session", undefined, {
      ...ordinaryUserEnv,
      OPERATOR_EMAILS: " DEVELOPER@LOCALHOST ",
    });
    await expect(operatorSession.json()).resolves.toMatchObject({
      identity: { authenticated: true, operator: true },
    });
  });

  it("does not honor the development bypass on a public origin", async () => {
    const response = await app.request(
      "https://uncertaintycat.test/api/v1/operator/overview",
      undefined,
      {
        ...unauthenticatedEnv,
        DEV_AUTH_BYPASS: "true",
        OPERATOR_EMAILS: "developer@localhost",
      },
    );
    expect(response.status).toBe(401);
  });

  it.each([
    ["DELETE", "/api/v1/projects/project-id"],
    ["POST", "/api/v1/surrogates/surrogate-id/copy"],
  ])("rejects unauthenticated %s access to %s", async (method, path) => {
    const response = await app.request(
      path,
      { method, headers: { "Content-Type": "application/json" }, body: "{}" },
      unauthenticatedEnv,
    );
    expect(response.status).toBe(401);
  });
});
