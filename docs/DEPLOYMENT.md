# Deployment runbook

This is the production runbook for [uncertaintycat.com](https://uncertaintycat.com). The application is delivered as one Cloudflare Worker origin with React assets, Hono APIs, Better Auth, D1, R2, Queues, an OpenAI Responses adapter, and Cloudflare Sandbox compute.

## Production topology

- `uncertaintycat.com`: canonical Worker origin for static assets, API, auth cookies, and OAuth callbacks.
- `www.uncertaintycat.com`: permanent redirect to the apex.
- D1: Better Auth, studies, model versions, assessments, calibration holdouts, paired comparisons, datasets, surrogates, runs, tasks, reports, conversations, usage, and hashed share links.
- R2: immutable Python source, original private datasets, and promoted OpenTURNS XML artifacts.
- Queue and dead-letter queue: analysis-task delivery and retry exhaustion.
- Per-run Cloudflare Sandbox container: Python/OpenTURNS compute with egress disabled.
- AI adapter: OpenAI GPT-6.1 Terra for optional Model Understanding and report chat.

The public shell advertises the cat brand through a stable 96 x 96 PNG favicon, a multi-size ICO fallback,
an Apple touch icon, and a web-app manifest. The PNG is deliberately the primary `rel="icon"` because it
meets Google Search's square, crawlable, greater-than-48-pixel favicon guidance. Production browser checks
verify that both primary favicon URLs return image bytes rather than the SPA HTML fallback, and that
`robots.txt` permits the public shell and its assets to be crawled. Google controls the refresh schedule and
may take days or weeks to replace an already indexed generic icon.

Keeping one origin is intentional. If that changes, review `PUBLIC_WEB_ORIGIN`, `BETTER_AUTH_URL`, trusted origins, cookie policy, CORS, and the OIDC callback as one security change.

## Public discovery

The apex Worker serves the pre-rendered homepage at `/` from its static assets. Its canonical URL,
SoftwareApplication data, study summaries and figure links are available without JavaScript. The private
workspace uses a separate SPA shell marked `noindex`. `robots.txt` points to the public sitemap,
and the homepage links a plain-text guide at `/llms.txt`. AI search and agent crawlers can
read these assets. Check the live `robots.txt` and the zone's AI Crawler and Agent access policies if a
Cloudflare setting overrides discovery.

`/showcase/` contains three synthetic public studies generated with the repository's pinned OpenTURNS
runtime. Regenerate their WebP plots and JSON/CSV data with
`uv run --locked --with matplotlib==3.10.8 python scripts/generate_public_studies.py`.
Compare the generated summaries with the public HTML whose source is `apps/web/src/landing.html`.
The web build checks the landing, private shell and synthetic evidence for accidental exposure of the
authenticated example catalog. Deployment smoke checks the static homepage, sitemap discovery and the
calibration validation authentication boundary. It also checks that the public Sobol dataset contains
all 20 input rows.

## Compute performance

On 5 December 2026 a read-only D1 sample of the 60 latest successful tasks across 12 methods
showed a median 11.3 seconds from task creation to worker claim, 7.0 seconds from claim to
persisted result, and 30 ms inside the numerical plugin. The 11 single-task runs in that sample
had median values of 3.0 seconds, 7.3 seconds and 8 ms respectively. The claim-to-result interval
includes model loading, sandbox startup, preflight, IPC and persistence. Queue times include
delivery delays and any time before the final attempt. In three browser measurements on the same
Ishigami model, validation took 5.36–7.70 seconds on the preceding release, with a median of 6.70
seconds. Three validations on the new release took 4.29–5.04 seconds, with a median of 4.95 seconds.
These browser timings include request transport and UI updates, and the small samples can vary with
placement and load.

The production CLI shares request contracts with the HTTP service. It loads spreadsheet,
fit and surrogate dependencies only for matching operations. In 20 alternating local trials on pinned Python 3.14 dependencies, a new CLI
process running the same 299-evaluation quantile job took a median 415 ms before returning the
result, compared with 865 ms for the previous CLI. The measured p95 was 436 ms versus 899 ms.
Median peak RSS was 176 MiB versus 230 MiB. Every trial returned the same numerical payload.
These timings exclude Cloudflare placement, Queue delivery and D1 persistence.

The Sandbox image installs its locked dependencies in a layer ahead of the application code.
uv uses an ephemeral package cache during installation. In a clean reproduction the old
installation kept 552 MiB of package cache alongside the 643 MiB environment. The new installation
retained the same environment and discarded the cache. The startup code and dependency files
are read-only to the Sandbox user, which writes requests under `/workspace`. The release workflow
prints the image size reported by Docker for new builds. The first build with this layout reported
279,745,036 bytes. [uv cache behaviour](https://docs.astral.sh/uv/concepts/cache/)

The production `standard-1` container has 0.5 vCPU and 4 GiB of memory. The measurement supports
reducing startup and transfer work before changing the instance type. `sandbox_compute_timing`
events in Worker logs record setup, CLI round trip, cleanup and total elapsed time. Setup includes
the request write and any first-start delay. The event carries the operation and response status
with no request data. In the three live validations, setup took 1.21–1.61 seconds, the command round
trip took 2.58–2.94 seconds, and cleanup took 0.29–0.43 seconds. The command round trip includes the
Sandbox RPC and command process. Compare these phases with D1 timestamps when sizing capacity.
[Cloudflare instance types](https://developers.cloudflare.com/containers/platform/limits/)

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

Required secrets in the GitHub production environment are CLOUDFLARE_API_TOKEN,
BETTER_AUTH_SECRET, CLOUDFLARE_ACCESS_CLIENT_ID, CLOUDFLARE_ACCESS_CLIENT_SECRET,
and OPENAI_API_KEY. The repository deployment variables are CLOUDFLARE_ACCOUNT_ID
and CLOUDFLARE_D1_DATABASE_ID. Set the OpenAI key through standard input.

```bash
gh secret set OPENAI_API_KEY --env production < /secure/path/to/openai-key.txt
```

The production Wrangler configuration defines the app origins, Access issuer,
and verified-email operator allowlist. The deployment creates an ignored config
with the D1 binding, release SHA, and compute image reference. The workflow uses
a scoped Cloudflare token and a temporary permission-restricted Worker secrets file.

AI uses the OpenAI Responses API with provider-side storage disabled. Logs record
request IDs, model, duration, and diagnostic categories. The Worker enforces daily
request quotas and bounds model output and report tool calls. The production smoke
check confirms that both authentication discovery and OpenAI configuration are live.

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
then waits for the exact image rollout before checking the live revision and private API
access. Saved run and report pages can reload once if a deployment retired a browser
chunk. The authoring workspace retains its explicit recovery control.

Cloudflare activates the Worker before a Container rollout completes. Each production
compute image carries its build fingerprint, which the Worker checks inside the Sandbox
before invoking Python. A mismatch leaves no numerical result. Queued tasks use a
bounded deployment retry, while synchronous validation and studio requests return a
temporary service error. The rollout targets all instances in a single step and CI
polls the Cloudflare control plane with its existing scoped token.
[Cloudflare Container rollouts](https://developers.cloudflare.com/containers/configuration/rollouts/)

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
