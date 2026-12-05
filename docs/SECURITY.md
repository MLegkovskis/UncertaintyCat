# Security model

Subset sampling admits bounded settings and model/output applicability in the authenticated
Worker and again in the numerical core. Its point-evaluation guard checks the all-level
budget before each model invocation; incomplete results and oversized reports are rejected.
Progress and translated model errors are source-free. This adds no public endpoint, source
disclosure, AI access, or mutable provenance path.

## The primary rule

User-authored Python is untrusted code. `preflight_source` improves error messages and blocks obvious
imports/calls, but AST filtering is not a security boundary and must never be described as one.

## Trust boundaries

| Boundary          | Current control                                                                                   | Production requirement                                |
| ----------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| Browser to Worker | authenticated API middleware, strict Zod inputs, ownership checks, secure headers, quota, cookies | abuse controls and CSP review                         |
| Public surface    | static homepage, health, auth handlers, and session discovery only                                | regression tests for the explicit allowlist           |
| Worker to compute | private Sandbox Durable Object binding or test-only local bearer token                            | keep the Sandbox binding private                      |
| Python execution  | fresh non-root Sandbox, no secrets, egress disabled, timeout + forced destroy                     | adversarial verification                              |
| Results/chat      | structured stored facts and tool-only numerical access                                            | prompt-injection evals, rate limits, retention policy |
| Sharing           | authentication plus 256-bit token, SHA-256 stored, expiry/revocation                              | audit log and owner-visible link management           |

## Production compute launch gate

The production adapter now implements the core isolation boundary, but do not enable custom Python until
the Workers Paid deployment and adversarial verification confirm these properties:

- a fresh isolated boundary per model validation/run
  ([Cloudflare Sandbox](https://developers.cloudflare.com/sandbox/) or an equivalent container job);
- no cloud credentials, internal API token, OAuth secret, or other user data inside that boundary;
- outbound networking disabled by default;
- read-only base filesystem and a disposable size-limited scratch directory;
- non-root UID, no Linux capabilities, no privilege escalation, and a restrictive seccomp profile;
- wall-clock, CPU, memory, process-count, output-size, and source-size limits;
- termination that is authoritative even for native-code hangs;
- signed/authenticated input and result exchange;
- structured logs containing run/task IDs but no source or secrets;
- image provenance, vulnerability scanning, and prompt incident response.

`IsolatedComputeSandbox` disables internet egress, receives no Worker secrets, runs as an unprivileged user,
has a fixed instance class, executes a constant command with a three-minute timeout, and is scoped to one
run. Finalization/cancellation destroys it; failures destroy it immediately. There is no repository Compose
launcher; container hardening is verified through the production Sandbox image and CI builds.

## Authentication and authorization

Better Auth is wired to D1 with Cloudflare Access as its OIDC provider. Every project/model/run/report/chat
operation resolves an authenticated owner and applies ownership in SQL. Middleware covers every
`/api/v1/*` route except `/api/v1/session`, so catalog/example reads, shared reports, exports, and all
compute-adjacent operations fail with HTTP 401 before route-specific validation or storage access. The
browser repeats the boundary with an authenticated route wrapper, but server enforcement is authoritative.

Unauthenticated session discovery returns `authenticated: false` with an empty owner ID. It does not create
a guest cookie, project, quota ledger, or any other durable identity. The public homepage uses hard-coded
descriptive examples and never receives executable source from the API.

Cloudflare OIDC uses PKCE, a one-time state, nonce verification and signed ID token verification. The Worker
allows the supported sign-in, callback, session, sign-out and auth health routes. Auth responses are private
and non-cacheable. CORS and Better Auth share the configured trusted origins, with loopback origins allowed
only for loopback configurations. Cloudflare is the sole account provider and account linking is disabled.
After sign-in, Better Auth returns the browser to the same-origin workspace page it requested.
Discovery is used for sign-in and callback. Session checks, auth health checks and sign-out use the
local Better Auth and D1 configuration, so active sessions can continue during an identity-provider outage.

`DEV_AUTH_BYPASS=true` is honoured only when both the configured auth URL and the request host are loopback.
Production requires a dedicated `BETTER_AUTH_SECRET`. Public auth routes return 503 if the secret is missing
or equals the built-in loopback value.

## AI boundary

Report chat sends the user's question, up to 20 previous messages, and responses
from five bounded read-only tools to OpenAI GPT-6.1 Terra. Tools select stored
outlines, scalar summaries, tables, series, and matrices. Scientific claims must
cite stored result fields. Chat has no access to the Python source or computation.

An authenticated owner can request an optional Model Understanding brief. The
Worker then sends at most 32,000 characters of that model's source and bounded
validation facts to OpenAI. Source is treated as untrusted input in the prompt.
The Worker checks the structured Zod response and KaTeX renderability, and clearly
labels the approximate interpretation. OpenTURNS validation, method applicability,
and numerical execution proceed independently of the brief.

Both features use the fixed OpenAI Responses endpoint with provider-side storage
disabled, bounded deadlines and output, and per-owner daily quotas. The Worker
logs diagnostic categories and request metadata. Prompts, source, private result
payloads, and provider credentials stay out of logs and public responses.
Cached briefs are scoped to the immutable model version and prompt/model version.

Canonical reference-model source is likewise authenticated data. The generated catalog is owned by the
Worker and must never be imported into the web application bundle. Every web production build runs
`scripts/check_web_bundle.mjs`, which rejects JavaScript or source-map assets containing a canonical example
source marker or source hash.

Target-domain HSIC uses the same authenticated run, ownership, Queue, and Sandbox boundaries as every
direct numerical plugin. Its strict result stores aggregate indices and diagnostics only; the bounded
sample used to construct the target score is neither persisted nor sent to report chat. Thresholds and
permutation controls are ordinary authenticated run configuration and do not expose model source.

## Operator telemetry boundary

Compute request validation errors use a fixed public schema message in both the HTTP and
one-shot CLI adapters. They must not stringify Pydantic errors: those can contain rejected
source, serialized surrogate XML, dataset values, or artifact keys. Regression tests submit
sentinel private fields and verify neither stdout nor the error envelope repeats them.
Source-excluding shared reports render only source explicitly returned in that share response;
they cannot reuse an owner's source from the same browser's query cache.

`OPERATOR_EMAILS` is a comma-separated, case-insensitive allowlist. Operator access requires a valid Better
Auth session with an allowlisted email and a linked Cloudflare account for the same user ID. The linkage check
also supports Cloudflare identities whose profiles omit the optional `email_verified` claim. The Worker
returns HTTP 403 to authenticated users without operator access and HTTP 401 to anonymous requests.

The operations response is private and `no-store`. It is bounded to 100 recent rows per collection and exposes
only identifiers, names, email addresses, timestamps, statuses, counts, durations, analysis keys, and fixed
allowlisted error messages. Raw stored error text stays in the owner's workspace, including for operator
project and numerical report drill-downs. The overview must never include Python source, dataset values, configuration/result JSON,
report-chat content, AI prompts, or artifact keys. Operator reads emit request/identity/window metadata to
Workers Logs without including response data. See [OPERATIONS.md](OPERATIONS.md) for the complete data contract
and incident workflow.

## Secrets

Real `.dev.vars` and environment files are ignored. The full-stack test configuration contains only
non-secret synthetic values. In production use Cloudflare secrets for auth, OAuth, and `OPENAI_API_KEY`. Never put secrets in
checked-in Wrangler configuration, model source, R2 custom metadata, logs, report bundles, or client-side
environment variables.

## Remaining launch work

- export-account and formal retention endpoints (project deletion is implemented);
- share-link list/audit UI and security-event audit records;
- CSRF/provider callback deployment tests;
- content-security-policy tuning for CodeMirror and application assets;
- WAF/rate-limit rules by identity/IP and cost class;
- dependency/image scanning with a documented vulnerability policy;
- adversarial sandbox escape and report-chat evaluations.
