# Deployment runbook

This is the production runbook for [uncertaintycat.com](https://uncertaintycat.com). The application is delivered as one Cloudflare Worker origin with React assets, Hono APIs, Better Auth, D1, R2, Queues, a selectable Groq/Workers AI adapter, and Cloudflare Sandbox compute.

## Production topology

- `uncertaintycat.com`: canonical Worker origin for static assets, API, auth cookies, and OAuth callbacks.
- `www.uncertaintycat.com`: permanent redirect to the apex.
- D1: Better Auth, studies, model versions, assessments, datasets, surrogates, runs, tasks, reports, conversations, usage, and hashed share links.
- R2: immutable Python source, original private datasets, and promoted OpenTURNS XML artifacts.
- Queue and dead-letter queue: analysis-task delivery and retry exhaustion.
- Per-run Cloudflare Sandbox container: Python/OpenTURNS compute with egress disabled.
- AI adapter: Groq by default for Model Understanding and report explanations, with the Workers AI binding retained as a deployment-selectable fallback.

The public shell advertises the cat brand through a stable 96 x 96 PNG favicon, a multi-size ICO fallback,
an Apple touch icon, and a web-app manifest. The PNG is deliberately the primary `rel="icon"` because it
meets Google Search's square, crawlable, greater-than-48-pixel favicon guidance. Production browser checks
verify that both primary favicon URLs return image bytes rather than the SPA HTML fallback, and that
`robots.txt` permits the public shell and its assets to be crawled. Google controls the refresh schedule and
may take days or weeks to replace an already indexed generic icon.

Keeping one origin is intentional. If that changes, review `PUBLIC_WEB_ORIGIN`, `BETTER_AUTH_URL`, trusted origins, cookie policy, CORS, and the OIDC callback as one security change.

## Authentication boundary

Cloudflare Access is the OIDC provider presented by Better Auth. The production callback is:

```text
https://uncertaintycat.com/api/auth/callback/cloudflare
```

The authorization-code flow uses PKCE and the `openid`, `email`, and `profile` scopes. The site itself is not wrapped in a Cloudflare Access self-hosted application because the static overview remains public. Users explicitly select **Continue with Cloudflare**; after authentication, Better Auth stores the session in D1.

Better Auth 1.7.0-1.7.2 required `account.issuer`, but 1.7.3+ stopped writing it and validates the Drizzle schema at auth startup. Migration `0008_auth_account_issuer_compat.sql` preserves existing issuer values, makes that column nullable, removes the obsolete `(issuer, accountId)` index, and enforces the current `(providerId, accountId)` identity key. A dependency update that crosses this boundary must pass the Worker auth-initialization regression test before auto-merge, not just a mocked browser flow. See the [Better Auth 1.7 upgrade guide](https://better-auth.com/docs/guides/1-7-upgrade-guide).

The Worker permits anonymous access only to static assets and SPA HTML, `/health`, `/api/auth/*`, and `/api/v1/session`. Middleware rejects every other `/api/v1/*` request with HTTP 401, including catalogs, example source, shared reports, and exports. Production must never define `DEV_AUTH_BYPASS`.

Sign-in is a same-tab redirect, not a popup. Each public/private sign-in entry point shows a retryable inline error if the OAuth initiation request fails, rather than leaving an apparently inert button.

## GitHub configuration

Required production secrets:

- `CLOUDFLARE_API_TOKEN`;
- `BETTER_AUTH_SECRET` with at least 32 random bytes;
- `CLOUDFLARE_ACCESS_CLIENT_ID`;
- `CLOUDFLARE_ACCESS_CLIENT_SECRET`;
- `GROQ_API_KEY` when `AI_PROVIDER=groq` (the current default).

Required repository variables:

- `CLOUDFLARE_ACCOUNT_ID`;
- `CLOUDFLARE_D1_DATABASE_ID`;
- `AI_PROVIDER`, exactly `groq` or `cloudflare` (unset also defaults to `groq`).

Non-secret production origins, the default provider, and the Access issuer are checked into `apps/api/wrangler.production.jsonc`. The same configuration defines `OPERATOR_EMAILS`, a comma-separated allowlist for the owner-only operations view. Add or remove operators only as an explicit authorization change, use verified Cloudflare identity email addresses, and redeploy through the exact-SHA main workflow. `.github/scripts/prepare-cloudflare-config.mjs` creates an ignored deployment config containing the repository-provided D1 ID and validates the provider variable. Secrets are passed to Wrangler through an ephemeral permission-restricted file and removed in an `always()` step.

Configure Groq without printing the key:

```bash
gh secret set GROQ_API_KEY < /secure/path/to/groq.txt
gh variable set AI_PROVIDER --body groq
```

To return to the Cloudflare models, set `gh variable set AI_PROVIDER --body cloudflare` and redeploy an exact successful `main` SHA. Switching back requires no code change; the Workers AI binding remains deployed. Model Understanding cache keys include provider, generator ID, and reviewer ID, so a switch cannot reuse prose produced by the previous provider.

The deployment token should remain scoped to the UncertaintyCat Cloudflare account/zone and only the Workers Scripts, Containers, D1, R2, Queues, Workers AI, and Workers Routes capabilities needed by the workflow. Never store the global API key in GitHub or the Worker.

Workers Logs are enabled at a 100% head sample rate. AI generation events contain request/record IDs, provider, model ID,
outcome, wall time, and output length only; they deliberately exclude prompts, model source, and persisted numerical
evidence. Groq uses `openai/gpt-oss-20b` for concise Model Understanding generation, `openai/gpt-oss-120b` for its independent equation review and generation fallback, and `openai/gpt-oss-120b` for grounded report tool use; see Groq's [model catalog](https://console.groq.com/docs/models), [OpenAI-compatible endpoint](https://console.groq.com/docs/openai), and [local tool-calling guide](https://console.groq.com/docs/tool-use/local-tool-calling). Model Understanding requests should normally complete in a few seconds. Its primary/fallback generation attempts
have 12- and 15-second deadlines and each review attempt has a 15-second deadline; exhausting them becomes an explicit retryable 504 and is not charged to the
successful-regeneration quota.

## Automatic delivery

The CI workflow runs one required check on pull requests and pushes to main.
It checks TypeScript, the web build, the reference catalog, scientific evidence,
and focused compute and UI configuration contracts. Pull requests also reject
new high or critical vulnerabilities through GitHub dependency review.

The same workflow deploys after the check from current main succeeds. The production
job serializes releases and checks for a matching Linux amd64 Sandbox image in
Cloudflare's registry. Tags derive from the Git tree paths used by the build.
The job builds and pushes a changed image before referencing it from the Worker.
It applies forward-only D1 migrations, deploys assets, queue consumer, and bindings,
then checks the exact live revision and private API access.

Dependabot merges dispatch this same workflow for the merged SHA. See
[Dependency automation](DEPENDENCY_AUTOMATION.md).

## Migration rules

- Add a new numbered SQL file under `apps/api/migrations/` for every schema change.
- Never edit or delete a migration already applied to production.
- Keep migrations forward-compatible with the currently deployed Worker when a staged rollout could overlap versions.
- Back up or export material production data before a destructive schema/data migration.
- A code rollback must not require reversing a D1 migration.

## Release verification

The release checks the commit at /health and confirms that an unauthenticated
request to /api/v1/projects receives HTTP 401. When a Sandbox image changes,
verify an authenticated numerical run once the new image is available.

For an authenticated manual release audit:

- sign in through Cloudflare and confirm the account identity is visible;
- verify a separate unauthenticated browser cannot read catalogs, examples, studies, runs, reports, share tokens, or exports;
- create a study, validate a reference model and custom model, and run a small multi-analysis suite;
- observe queued/running/terminal states and a partial-failure report;
- upload a small dataset, rank distributions, and retain a generated model draft;
- build and promote a surrogate, then test both the current-project and new-project handoffs;
- create a disposable project and verify exact-name confirmation deletes its D1 records and R2 artifacts;
- download and inspect the evidence bundle and exact source;
- create and open a share link while authenticated, then expire or revoke it;
- ask report chat for a numerical value and confirm the persisted-result citation;
- inspect logs for request/run/task identifiers without source or secrets;
- open `/operator`, confirm the selected time window, D1 totals, recent run, method health, and sanitized issue feed agree with the retained application state, and verify an ordinary authenticated user receives HTTP 403;
- confirm the Sandbox has no egress/secrets and is destroyed after execution.

## Incident and rollback notes

If CI fails, no deployment should start. If deployment or production verification fails, inspect the exact Actions run and Cloudflare Worker/Sandbox logs, fix forward on `main`, and let the normal chain redeploy. Restore a prior Worker/static revision only when it remains compatible with every applied D1 migration. Rotate a suspected secret in Cloudflare/GitHub first, then redeploy; never commit replacement credentials.
