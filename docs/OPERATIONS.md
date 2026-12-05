# Operations and application monitoring

UncertaintyCat has two complementary observability planes. The authenticated operator dashboard at `/operator`
answers **what users and scientific work are retained right now**. Cloudflare's native observability answers
**what happened inside the runtime and infrastructure**. Neither substitutes for the other.

## Operator dashboard

The React dashboard calls `GET /api/v1/operator/overview?hours=24|168|720&accounts=all|new|active`. The Worker
checks the Better Auth session, a linked Cloudflare identity and the normalized email in `OPERATOR_EMAILS`.
Anonymous requests receive 401. Authenticated users without operator access receive 403.

The endpoint reads D1 and returns these views.

- All-time registered account, retained project and retained model counts.
- New accounts, distinct active accounts, and new accounts that started study work after joining during the window.
- Signup and activity trends by UTC hour for 24 hours, or by UTC day for 7 and 30 days. The first and last
  periods can be partial. Opening **View activity counts** shows the values behind both chart views.
- Accounts filtered to all, newly registered, or active. Each row shows the registration date, activity in the
  window, and most recent retained study action. The first 100 matches are sorted by registration date for
  all and new accounts, and by most recent action for active accounts.
- Run and analysis-task outcomes, per-method volume and duration, and up to 100 recent runs and projects.
- Up to 100 recent failed analysis tasks, distribution fits, Model Understanding generations, and analysis
  tasks that have been queued or running for more than 15 minutes.

Activity counts use retained project creations, model saves, dataset uploads and run starts. An account is
counted once per period and once for the whole window, regardless of how much work it started. Counts can
change when projects or other retained records are deleted.

Operator error text comes from an allowlist of fixed messages keyed by stored error code. The overview
returns account and project metadata, counts and statuses. The response has `Cache-Control: private, no-store`.
The browser refreshes every 30 seconds while the view is open and offers a manual refresh.

Every project and run link stays within the operator surface rather than crossing into the owning user's
workspace. `GET /api/v1/operator/projects/:projectId` provides a read-only drill-down across accounts with
retained model-version metadata plus every retained run in 50-run pages, with every analysis task's
status and timing. The operator UI can traverse every page and open every retained
numerical report, so older analyses do not disappear behind a latest-results cap.
Issue and recent-run deep links include a run identifier; the Worker resolves its retained-history page so an
older run opens in view instead of silently falling back to the newest page.
`GET /api/v1/operator/reports/:reportId` provides the corresponding persisted numerical report and charts.
Project and report views use the same fixed error messages as the overview. Owners can review their run
diagnostics in their own workspace.
The operator report deliberately disables rerun, cancellation, sharing, model derivation, source download,
and report chat so investigation cannot mutate the user's work. Both endpoints repeat the Worker-side operator
authorization and return private, non-cacheable responses.

Set operators in checked-in non-secret deployment configuration:

```json
"OPERATOR_EMAILS": "owner@example.com,second-operator@example.com"
```

Treat every change as an authorization change and release it through the full `main` CI/deployment chain.
Never use `DEV_AUTH_BYPASS` in production. The local full-stack profile deliberately grants
`developer@localhost` operator access for local operator-boundary checks without human credentials.

## Compute task quota

The optional production environment secret `COMPUTE_QUOTA_EXEMPT_OWNER_ID` identifies one authenticated
account by its internal owner ID for testing beyond the daily compute-task limit. Its runs still record usage
and follow the same model applicability checks, per-run resource limits and queue lifecycle.

## Cloudflare runtime plane

- [Workers Logs](https://developers.cloudflare.com/workers/observability/logs/workers-logs/) captures invocation
  logs, structured application events, errors, and uncaught exceptions. Search by the request ID returned in
  the `X-Request-Id` header, then correlate run/task IDs where present.
- [Workers Metrics](https://developers.cloudflare.com/workers/observability/metrics-and-analytics/) provides
  requests, errors, CPU time, wall time, and duration for the Worker.
- [D1 metrics and query insights](https://developers.cloudflare.com/d1/observability/metrics-analytics/) expose
  database reads/writes, storage, latency, and expensive queries in the dashboard, GraphQL API, and Wrangler.
- Queue, dead-letter queue, Sandbox/container, R2, and Workers AI dashboards remain the infrastructure sources
  for delivery backlog, retry exhaustion, compute capacity, artifacts, and provider usage.

The Worker already enables observability at a 100% head sample rate with uploaded source maps. Structured logs
must remain source-free and payload-free. Do not add a Cloudflare account analytics token to the application
Worker merely to reproduce native charts inside `/operator`; that would expand privilege and secret surface
without improving the exact D1 state view.

## Incident workflow

1. Open `/operator`, choose the relevant window, and identify the affected user, project, run, method, error
   code, and time. Check whether work is failed or merely active; a task is flagged stale after 15 minutes.
2. Open the project inspection view, select the retained run, and open its read-only numerical report when
   available. Preserve its immutable evidence and record its request/run/task identifiers.
3. Query Workers Logs around the recorded time/request identifier, then inspect Queue/DLQ and Sandbox metrics
   for compute failures or capacity symptoms. Use D1 metrics for database latency or query regressions.
4. Reproduce locally through the normal test commands. Never edit production results or applied migrations to
   hide a symptom; fix forward on `main`.
5. Verify the exact repair SHA through full CI, automatic migration/deployment, exact live health,
   and a refreshed operator snapshot.

## Future time-series expansion

If the product needs long-term funnels, cohorts, latency percentiles, alerts, or high-cardinality event series,
add a source-free [Workers Analytics Engine](https://developers.cloudflare.com/analytics/analytics-engine/)
dataset with documented retention and dimensions. Its writes are non-blocking and it can feed external Grafana
views later. Do not use it as mutable numerical provenance, and do not replace D1's exact retained state with
eventual analytics aggregates.
