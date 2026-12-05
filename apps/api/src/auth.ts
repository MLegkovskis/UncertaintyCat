import { drizzleAdapter } from "better-auth/adapters/drizzle";
import { betterAuth } from "better-auth/minimal";
import { genericOAuth } from "better-auth/plugins";
import { drizzle } from "drizzle-orm/d1";
import type { Context } from "hono";

import { authSchema } from "./auth-schema";
import type { Env, Identity } from "./env";

const LOCAL_SECRET = "local-development-secret-must-not-be-used-in-production";
const LOCAL_WEB_ORIGINS = ["http://127.0.0.1:5173", "http://localhost:5173"];

function isOperator(env: Env, email?: string | null): boolean {
  const normalized = email?.trim().toLowerCase();
  if (!normalized) return false;
  return (env.OPERATOR_EMAILS ?? "")
    .split(",")
    .map((entry) => entry.trim().toLowerCase())
    .filter(Boolean)
    .includes(normalized);
}

function isLoopbackUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) &&
      ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  } catch {
    return false;
  }
}

function webOrigin(value?: string): string | undefined {
  if (!value) return;
  try {
    const url = new URL(value);
    if (url.username || url.password || (url.protocol !== "https:" && !isLoopbackUrl(value))) return;
    return url.origin;
  } catch {
    return;
  }
}

export function trustedBrowserOrigins(env: Env): string[] {
  const local = isLoopbackUrl(env.BETTER_AUTH_URL);
  const origins = [webOrigin(env.BETTER_AUTH_URL), webOrigin(env.PUBLIC_WEB_ORIGIN)];
  return Array.from(new Set([
    ...origins.filter((origin): origin is string => Boolean(origin && (local || !isLoopbackUrl(origin)))),
    ...(local ? LOCAL_WEB_ORIGINS : []),
  ]));
}

function authSecret(env: Env): string | undefined {
  if (!webOrigin(env.BETTER_AUTH_URL)) return;
  if (isLoopbackUrl(env.BETTER_AUTH_URL)) return env.BETTER_AUTH_SECRET?.trim() ? env.BETTER_AUTH_SECRET : LOCAL_SECRET;
  if (env.BETTER_AUTH_SECRET?.trim() && env.BETTER_AUTH_SECRET !== LOCAL_SECRET) return env.BETTER_AUTH_SECRET;
}

export function authIsConfigured(env: Env): boolean {
  return Boolean(authSecret(env));
}

export function cloudflareSignInAvailable(env: Env): boolean {
  return Boolean(authSecret(env) && env.CLOUDFLARE_ACCESS_CLIENT_ID &&
    env.CLOUDFLARE_ACCESS_CLIENT_SECRET && env.CLOUDFLARE_ACCESS_ISSUER);
}

export function createAuth(env: Env, withCloudflareProvider = false) {
  const secret = authSecret(env);
  if (!secret) throw new Error("Authentication is unavailable on this deployment.");
  const cloudflareProvider =
    withCloudflareProvider &&
    env.CLOUDFLARE_ACCESS_CLIENT_ID &&
    env.CLOUDFLARE_ACCESS_CLIENT_SECRET &&
    env.CLOUDFLARE_ACCESS_ISSUER
      ? genericOAuth({
          config: [
            {
              providerId: "cloudflare",
              name: "Cloudflare",
              discoveryUrl: `${env.CLOUDFLARE_ACCESS_ISSUER.replace(/\/$/, "")}/.well-known/openid-configuration`,
              clientId: env.CLOUDFLARE_ACCESS_CLIENT_ID,
              clientSecret: env.CLOUDFLARE_ACCESS_CLIENT_SECRET,
              scopes: ["openid", "email", "profile"],
              pkce: true,
              requireIdTokenVerification: true,
            },
          ],
        })
      : null;
  return betterAuth({
    database: drizzleAdapter(drizzle(env.DB), {
      provider: "sqlite",
      schema: authSchema,
    }),
    secret,
    baseURL: env.BETTER_AUTH_URL,
    plugins: cloudflareProvider ? [cloudflareProvider] : [],
    trustedOrigins: trustedBrowserOrigins(env),
    advanced: { disableOriginCheck: false, disableCSRFCheck: false },
    account: { accountLinking: { enabled: false } },
  });
}

export async function identityFor(
  c: Context<{ Bindings: Env; Variables: { requestId: string } }>,
  includeOperator = false,
): Promise<Identity> {
  if (
    c.env.DEV_AUTH_BYPASS === "true" &&
    isLoopbackUrl(c.env.BETTER_AUTH_URL) &&
    isLoopbackUrl(c.req.url)
  ) {
    return {
      ownerId: "dev-user",
      authenticated: true,
      operator: includeOperator && isOperator(c.env, "developer@localhost"),
      name: "Local retained user",
      email: "developer@localhost",
    };
  }
  try {
    const session = await createAuth(c.env).api.getSession({
      headers: c.req.raw.headers,
    });
    if (session?.user) {
      let operator = false;
      if (includeOperator && isOperator(c.env, session.user.email)) {
        // Cloudflare already authenticates its signed OIDC identity. Its profile
        // does not always include the optional email_verified claim.
        const link = await c.env.DB.prepare(
          `SELECT 1 FROM account WHERE userId = ? AND providerId = 'cloudflare' LIMIT 1`,
        ).bind(session.user.id).first();
        operator = Boolean(link);
      }
      return {
        ownerId: session.user.id,
        authenticated: true,
        operator,
        name: session.user.name,
        email: session.user.email,
      };
    }
  } catch {
    // Treat invalid and absent sessions identically. Private API middleware
    // rejects both before any application resource is read or mutated.
  }
  return { ownerId: "", authenticated: false, operator: false };
}
