# Architecture

## Goals and boundaries

The new architecture separates scientific code, task orchestration, persistence, presentation, and AI
narrative. OpenTURNS remains numerical authority. The browser never imports Python result objects, and
the Worker never contains algorithm implementations. Authentication is resolved once at the Worker edge
before any `/api/v1/*` application resource is read or mutated; session discovery is the sole exception.

```mermaid
flowchart LR
  W[React web application] -->|versioned JSON contracts| A[Hono API Worker]
  A --> D[(D1 metadata)]
  A --> R[(R2 source and artifacts)]
  A --> Q[Cloudflare Queue]
  Q --> C[Compute adapter]
  C --> S[Isolated Python runtime]
  S --> U[uncertaintycat_core]
  U --> O[OpenTURNS]
  A --> G[OpenAI GPT-6.1 Terra]
  G -->|tool calls only| D
```

## Components

### `uncertaintycat_core`

The installable Python package is independent of Streamlit and HTTP. It provides:

- source preflight, compilation, shape validation, and immutable model metadata;
- strict Pydantic request/result contracts;
- an explicit catalog of versioned `AnalysisPlugin` implementations;
- deterministic orchestration and a common provenance envelope;
- shared sample caching inside one runtime for analyses with identical sample size and seed.

Plugin keys and versions are persisted with each task. Result schema versions are independent from
plugin implementation versions so a mathematical change and a transport change can be migrated
deliberately.

### `services/compute`

FastAPI exposes health, catalog, validation, single-analysis execution, and data-driven surrogate fitting. It accepts an optional
constant-time bearer-token check and converts domain errors to stable public error codes. The image runs
as a non-root user and supports read-only filesystems, dropped capabilities, memory/CPU limits, and a
private Docker network.

`services.compute.cli` implements the same protocol as a one-shot process. In production validation gets a
fresh disposable Sandbox; analysis tasks reuse a sandbox scoped only to their run to avoid repeated cold
starts. Every request uses a unique input file and a constant CLI command with a three-minute timeout. The
run finalizer/canceller destroys the run sandbox, while any transport failure destroys it immediately. The
Sandbox class disables public internet access. The local FastAPI service remains the fast development adapter.

### `apps/api`

The Hono application is compatible with Cloudflare Workers and owns:

- Better Auth sessions through Cloudflare OIDC and one authenticated API boundary;
- D1 persistence and ownership checks;
- immutable Python source storage in R2;
- idempotent run creation, daily task quotas, queue delivery, retry exhaustion, and partial completion;
- reports, JSON/CSV ZIP exports, share-link hashing/revocation/expiry, and persisted AI conversations;
- a single adapter boundary to the compute protocol.

Workers static assets and the API share the apex origin. `www` receives a permanent canonical redirect,
which keeps Better Auth cookies, CORS, and OAuth callbacks on one origin.

The Worker does not create anonymous owner IDs or guest cookies. Public requests can read health and
session policy only. Analysis metadata, example source, projects, datasets, models, runs, reports, exports,
shared reports, and AI endpoints all return HTTP 401 before their route logic when no authenticated session
is present. A share token grants report selection, not anonymous application access.

`/api/v1/operator/overview` adds a second authorization boundary inside the authenticated API. It resolves
operator status from a normalized exact-email allowlist, rechecks that claim in the Worker, and returns only
bounded operational metadata from D1. The projection includes aggregate state, account/project identifiers,
execution status and duration, analysis keys, and sanitized stored error summaries. It deliberately excludes
model source, model/result/config JSON, datasets, chat content, and R2 object keys. Global overview indexes are
forward-only migration state; the dashboard never writes application data.

Numerical results are stored as immutable task JSON. Report generation is a projection over those task
records, so a failed section does not destroy successful evidence.

### `apps/web`

React Router, TanStack Query, CodeMirror, and a lazy Apache ECharts adapter provide the product UI. The
public home route renders static explanatory method/model examples without calling protected analysis
APIs. Every other application route is wrapped by `AuthenticatedRoute`, independently enforcing the same
boundary as the Worker. Cloudflare authentication returns to the project dashboard. Reference examples and
editable Python are one authoring mode; the guided builder emits the same Python model contract using
OpenTURNS `SymbolicFunction`.

Configured operators receive one additional **Operations** navigation item. Its dashboard polls the private
snapshot every 30 seconds while open and also supports manual refresh and 24-hour, 7-day, or 30-day windows.
It is an application-state view, not a replacement for Cloudflare Workers Logs, Worker Metrics, D1 Metrics, or
queue observability.

Every scientific workspace is scoped beneath `/studies/:projectId`; global navigation exposes the project
index rather than duplicating dashboard, project, and new-analysis destinations. Within a project, six
deliberately distinct views share one contextual navigation surface:

- project overview and retained results;
- model authoring and direct analysis;
- OTMorris dimensionality screening;
- deterministic parameter calibration against named observations;
- validated PCE/GPR surrogate construction from a model or Gaussian-process regression from paired data; and
- empirical distribution fitting.

The direct run composer is catalog-driven but filters calibration, Morris, PCE, and GPR because those capabilities need
their own scientific sequence and controls. A promoted surrogate is passed back to direct analysis only by
an explicit Surrogate Studio handoff, which preserves evidence-source provenance without presenting
surrogation as an ordinary analysis checkbox. Reduced models and promoted surrogates can either start a new
analysis in their current project or be copied into a newly created project. Surrogate handoff copies both
the exact source model and the immutable OpenTURNS XML artifact after checking their source hashes.

The calibration handoff starts from a successful direct fit belonging to the signed-in owner.
`POST /api/v1/runs/:runId/calibration/:taskId/fitted-model` loads the exact fit configuration, versioned
result and R2 source. The private compute adapter derives the chosen response with OpenTURNS
`ParametricFunction`, checks its predictions against the retained fit and evaluates separate observations
with the starting and fitted parameter sets. D1 records the version and a schema-versioned holdout
record in one batch. An identical task and holdout hash reuses that version. The executable in R2
contains parameter values and provenance identifiers. Observation rows remain in private D1 evidence.
The owner can export that record at `GET /api/v1/model-versions/:modelVersionId/calibration-validation`.
Downstream reports link back to the calibration evidence for the exact fitted version.

The project overview brings saved models and surrogates together under **Model versions and evidence**.
The owner-scoped `GET /api/v1/projects/:id/model-evidence` reads D1 summaries for held-out calibration,
reduction comparisons, and model- or data-based surrogate validation. Detailed records load when
opened. Links to surrogate validation select the exact retained fit in Surrogate Studio.

A paired comparison starts from a saved Morris reduction and its exact in-project parent.
`POST /api/v1/model-versions/:id/comparisons` verifies the screening record and saved reduction
against the parent source and recorded parameterisation. The Worker sends both hashed sources to the
private compute adapter for paired evaluation. D1 retains a versioned record with both model IDs,
engine versions, the operating points and their fingerprint, paired responses, and optional decision
checks. Identical settings on the same reduction and engine reuse the retained result. Comparison
history stays with the reduction and the detailed JSON remains owner-scoped.

Studio model selection is reflected in the URL, so direct links, reload and browser history retain the
requested object. A cached model list cannot substitute a different model while a newly saved model is
being fetched. Surrogate evidence is scoped to its source model; model-based candidates, promoted
artifacts, paired-data fits and marginal-fit records can be reopened after refresh. Empirical GPR retains
exact hold-out observations/predictions, but assigning it an input uncertainty distribution for downstream
UQ is not yet supported and is identified as such in the UI.

Marginal fitting consumes observed uncertain inputs and generates an input-distribution draft; the author
must separately supply an OpenTURNS response function. Composed source can be handed off only while its
retained marginal/dependence settings and dataset match the visible selection. Fitting `1.1.0` sends a
validated seed (default 42) through the Worker into core, records the seed/version with the immutable fit,
and assigns stable named column/family random streams to OpenTURNS' Monte Carlo Lilliefors calibration.
Candidate plots reuse fitted distributions. Legacy fit records remain readable with an explicitly
unrecorded seed, without retroactive provenance. The studio limits model-based GPR training to the actual
512-point bound and shows training and independent validation budgets separately.

Catalog applicability is a versioned, deterministic assessment covering every registered plugin. It combines
plugin-declared copula support with model-level dimension, marginal, output-variability, and bounded-resource
constraints. The Worker repeats the incompatibility decision at run creation, so a hand-written request cannot
bypass a greyed-out UI choice. The composer displays the exact first blocking reason after validation: classical
Sobol, FAST, Morris, and PCE require independent inputs, while ANCOVA is reserved for a dependent copula.
ANCOVA fits an independent-marginal polynomial
decomposition, validates it against the declared dependent distribution, and persists separate physical and
correlation-driven first-order variance contributions through the generic result envelope.

Each queued analysis task owns a persisted D1 progress record. The compute CLI writes bounded, source-free phase
events to stderr; Cloudflare Sandbox streams those events to the Worker while stdout remains the strict final JSON
envelope. The Worker records phase, percentage, indeterminate status, retry attempt, and timestamp, and the run page
renders a separate accessible progress bar per task. Plugins may publish real phase boundaries; opaque OpenTURNS
calls remain explicitly animated and indeterminate instead of displaying a fabricated percentage.

Target-domain HSIC remains a project-scoped direct analysis because it consumes the current model and one
explicit scalar critical domain. Its custom composer controls select the threshold direction, threshold,
and bounded permutation count; `uncertaintycat_core` alone samples the declared distribution, constructs
the OpenTURNS distance filter and kernels, validates empirical target coverage, and returns aggregate
indices. Target-HSIC execution adds no sampled input/output rows or Python source to the stored report,
browser bundle, logs, or report-chat prompt. The persisted `target_hsic` key and `1.0.0` result schema are separate from global `hsic`, so older
reports retain their original meaning. Plugin `1.1.0` adds source-free target-coverage, kernel,
observed-index, permutation, and ranking progress phases without changing the numerical result schema.

Calibration Studio retains the current project model and uses stable OpenTURNS `ParametricFunction`,
`NonLinearLeastSquaresCalibration`, and `CalibrationResult` APIs inside the same Sandbox boundary. Selected
continuous inputs become constant unknown parameters; all remaining inputs and the scalar output must be
supplied as exact named observation columns. The plugin caps parameter count, observation rows, optimizer
work, stored predictions, and model dimension; validates the residual Jacobian at the start and optimum; and
persists exact atomic model-evaluation accounting separately from optimizer calls. Its parameter distribution
is labelled as OpenTURNS' local linear Gaussian approximation with bootstrap disabled, never as an exact
confidence guarantee. A successful fit is explicitly not evidence of global identifiability, causality, or
validity outside the observed domain.

Validation records a versioned workflow recommendation, method applicability and resource-safe settings.
The deterministic rule suggests Morris for 15–128 independent inputs, an eligible surrogate when the pilot
projects more than five seconds per 1,000 source evaluations, and direct analysis in the other cases.
Successful validation unlocks numerical analysis immediately. It exposes validated facts and bounded
equations from the numerical service. Expression forms include closed-form LaTeX where derivable, an exact
formal mapping for procedural solvers and control flow, and authored or curated reference equations.

Model Understanding is a separate, optional request. It sends up to 32,000 source characters for a labelled
approximate interpretation. OpenAI returns structured sections which the Worker validates, including a real
KaTeX parse of the expressions. A rendered, deterministic equation is available as a fallback. An existing
forward-only D1 equation cache retains derived display metadata alongside immutable model versions.

Routes are split so the Python editor is loaded only in the model workspace. Reports are responsive HTML,
lazy-load the plotting runtime, retain exact table/text fallbacks, and lazy-load `html2canvas`/`jsPDF` only
when the user requests a direct PDF download; machine-readable evidence is a separate ZIP.

### `packages/contracts`

Zod input schemas and TypeScript result types are shared by browser and Worker. Python supplies the analysis
catalog, including plugin, core and OpenTURNS versions. CI checks the generated Worker artifact and the
contracts for the compute boundary. The browser and Worker share the admission arithmetic for Sobol, PCE
and Morris, with independent tests against the numerical implementation.

## Run lifecycle

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as Worker API
  participant D as D1/R2
  participant Q as Queue
  participant C as Compute
  B->>A: Save model source
  A->>C: Validate source and dimensions
  C-->>A: Model metadata + source hash
  A->>D: Store immutable source/version
  B->>A: Create idempotent run
  A->>D: Insert run and tasks atomically
  A->>Q: One message per analysis task
  Q->>A: Deliver task
  A->>D: Claim queued task
  A->>C: Execute versioned plugin
  C-->>A: Strict result envelope
  A->>D: Persist result and finalize report
  B->>A: Poll or consume run SSE
```

Task claiming is conditional on `status = 'queued'`, making redelivery safe. Retryable transport failures
return a task to the queue; exhausted retries create a terminal failure and allow the run/report to
finalize. Run cancellation marks queued and running tasks terminal, preserves already successful
evidence, and finalizes a cancelled report immediately. A late compute result cannot revive
the task or run; report finalization reads the authoritative run status after its guarded update.
The run response includes a report reference only when a retained report exists.

Project history uses owner-scoped `projectId` filtering and a stable `(created_at, id)`
cursor, returning at most 50 runs and an optional `nextCursor`. Migration 0009 adds the
matching owner/project/time index. The UI preserves loaded pages on failure and stops polling
terminal histories; refocus and explicit refresh discover runs created elsewhere.

## AI-assisted interpretation

The Worker connects to the OpenAI Responses API through the Vercel AI SDK. Both
features use GPT-6.1 Terra with bounded output and deadlines. Provider-side
storage and parallel tool calls are disabled.

Model validation runs inside the Sandbox and is sufficient to unlock applicable
numerical analyses. A separate, opt-in Model Understanding request sends the
bounded model source and pilot facts to OpenAI. The Worker validates structured
output with Zod and validates or substitutes KaTeX equations using the retained
deterministic metadata. D1 caches the brief per immutable model version and
prompt/model version. A 60-second lease prevents overlapping generations. Owners
can request up to 20 initial generations and three manual regenerations per day.

Report chat receives bounded prior conversation and five read-only tools for the current
report. Tools expose scalar values or bounded pages of persisted evidence. The Worker
validates the structured response and checks its citations against fields read during that
turn before returning the answer. Citation links open the corresponding report evidence.
The check verifies the source reference. Readers can inspect the retained values to verify
the interpretation. The tools never send model source. The Worker persists the question
and accepted answer in one write batch and counts each provider attempt against the
100-request daily quota.

## Operator reads

The authenticated method catalog is generated from the pinned Python plugin
registry during development and checked in CI. Reading it does not start a
Sandbox. Progress requests omit result payloads while a run is active. Project
history loads summary rows and task states in batches. Full reports, exports,
and terminal run records retain their existing numerical data. Large result
tables page through retained values, and exact source is loaded on demand.
New analysis drafts start with propagation and exploration. Sensitivity and
reliability methods remain available as explicit choices.

## Data ownership and retention

- D1 holds authenticated identities, projects, model assessment/lineage, bounded derived-equation caches,
  dataset and surrogate indexes, task state, report references, chat/understanding text, quotas, and
  share-link hashes.
- R2 holds immutable model source, private original datasets, promoted model-based surrogate XML, and
  retained data-driven Gaussian-process XML. Raw share tokens are never persisted.
- A report bundle contains its manifest, complete JSON, and normalized CSV views so it remains useful
  outside UncertaintyCat.
- Authenticated project deletion requires exact-name confirmation in the UI, removes the owner-scoped D1
  project graph, cancels its active compute sandboxes, and deletes referenced R2 objects. Account-level quota
  history remains intact so deleting a project cannot reset daily usage.

## Extension strategy

New OpenTURNS functionality enters through a plugin, scientific tests, and catalog metadata. UI routes,
queue orchestration, exports, reports, and chat tools consume the common envelope and normally require no
changes. See [ANALYSIS_PLUGIN_GUIDE.md](ANALYSIS_PLUGIN_GUIDE.md).
