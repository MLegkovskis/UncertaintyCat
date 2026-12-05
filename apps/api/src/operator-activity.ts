import type { OperatorAccountFilter, OperatorOverview } from "@uncertaintycat/contracts";

const ACCOUNT_LIMIT = 100;
// Normalize older second-based timestamps to the current Better Auth millisecond format.
const REGISTERED_MS = "CASE WHEN createdAt < 10000000000 THEN createdAt * 1000 ELSE createdAt END";
const WORKSPACE_EVENTS = `
  SELECT owner_id, created_at AS occurred_at, 'project' AS kind, 0 AS failed FROM projects
  UNION ALL
  SELECT p.owner_id, m.created_at, 'model', 0 FROM model_versions m JOIN projects p ON p.id = m.project_id
  UNION ALL
  SELECT owner_id, created_at, 'dataset', 0 FROM datasets
  UNION ALL
  SELECT owner_id, created_at, 'run', status IN ('failed', 'partially_succeeded') FROM runs
`;
const ACTIVITY_CTE = `WITH event_window AS (
  SELECT owner_id, occurred_at, kind, failed FROM (${WORKSPACE_EVENTS})
  WHERE occurred_at BETWEEN ? AND ?
)`;

export function operatorAccountFilter(value?: string): OperatorAccountFilter {
  return value === "new" || value === "active" ? value : "all";
}

export async function loadOperatorActivity(
  db: D1Database,
  cutoff: Date,
  generatedAt: Date,
  windowHours: OperatorOverview["windowHours"],
  filter: OperatorAccountFilter,
) {
  const since = cutoff.toISOString();
  const until = generatedAt.toISOString();
  const startMs = cutoff.getTime();
  const endMs = generatedAt.getTime();
  const unit = windowHours === 24 ? "hour" : "day";
  const step = unit === "hour" ? 3_600_000 : 86_400_000;
  const prefixLength = unit === "hour" ? 13 : 10;
  const [signups, workByPeriod, total, accounts] = await Promise.all([
    db.prepare(
      `SELECT substr(strftime('%Y-%m-%dT%H:%M:%fZ', (${REGISTERED_MS}) / 1000.0, 'unixepoch'), 1, ?) AS bucket,
              COUNT(*) AS signups FROM user
       WHERE (${REGISTERED_MS}) BETWEEN ? AND ? GROUP BY bucket`,
    ).bind(prefixLength, startMs, endMs).all<{ bucket: string; signups: number }>(),
    db.prepare(
      `${ACTIVITY_CTE}
       SELECT substr(w.occurred_at, 1, ?) AS bucket,
              COUNT(DISTINCT u.id) AS active_users,
              SUM(w.kind = 'project') AS projects,
              SUM(w.kind = 'model') AS models,
              SUM(w.kind = 'dataset') AS datasets,
              SUM(w.kind = 'run') AS runs
       FROM event_window w LEFT JOIN user u ON u.id = w.owner_id GROUP BY bucket`,
    ).bind(since, until, prefixLength).all<{
      bucket: string; active_users: number; projects: number; models: number; datasets: number; runs: number;
    }>(),
    db.prepare(
      `${ACTIVITY_CTE}, registered AS (SELECT id, ${REGISTERED_MS} AS registered_ms FROM user)
       SELECT COUNT(DISTINCT u.id) AS active_users, COALESCE(SUM(w.kind = 'project'), 0) AS projects,
              COUNT(DISTINCT CASE WHEN u.registered_ms BETWEEN ? AND ? AND
                           w.occurred_at >= strftime('%Y-%m-%dT%H:%M:%fZ', u.registered_ms / 1000.0, 'unixepoch')
                           THEN u.id END) AS activated_new_users
       FROM event_window w LEFT JOIN registered u ON u.id = w.owner_id`,
    ).bind(since, until, startMs, endMs).first<{
      active_users: number; projects: number; activated_new_users: number;
    }>(),
    db.prepare(
      `${ACTIVITY_CTE},
       activity_by_user AS (
         SELECT owner_id, MAX(occurred_at) AS last_in_window,
                SUM(kind = 'project') AS period_projects, SUM(kind = 'model') AS period_models,
                SUM(kind = 'dataset') AS period_datasets, SUM(kind = 'run') AS period_runs,
                SUM(failed) AS period_failed_runs
         FROM event_window GROUP BY owner_id
       ), accounts AS (SELECT id, name, email, ${REGISTERED_MS} AS registered_ms FROM user),
       matching AS (
         SELECT u.*, a.last_in_window, a.period_projects, a.period_models, a.period_datasets,
                a.period_runs, a.period_failed_runs
         FROM accounts u LEFT JOIN activity_by_user a ON u.id = a.owner_id
         WHERE (? != 'new' OR u.registered_ms BETWEEN ? AND ?)
           AND (? != 'active' OR a.owner_id IS NOT NULL)
         ORDER BY CASE WHEN ? = 'active' THEN a.last_in_window END DESC, u.registered_ms DESC, u.id ASC
         LIMIT ?
       )
       SELECT u.*, (SELECT COUNT(*) FROM projects WHERE owner_id = u.id) AS project_count,
              COALESCE(u.last_in_window, (SELECT MAX(occurred_at) FROM (${WORKSPACE_EVENTS}) e
                         WHERE e.owner_id = u.id AND e.occurred_at <= ?)) AS last_activity_at
       FROM matching u
       ORDER BY CASE WHEN ? = 'active' THEN u.last_in_window END DESC, u.registered_ms DESC, u.id ASC`,
    ).bind(since, until, filter, startMs, endMs, filter, filter, ACCOUNT_LIMIT, until, filter).all<{
      id: string; name: string; email: string; registered_ms: number;
      project_count: number; period_projects: number | null; period_models: number | null;
      period_datasets: number | null; period_runs: number | null; period_failed_runs: number | null;
      last_activity_at: string | null;
    }>(),
  ]);

  const joinsByBucket = new Map(signups.results.map(({ bucket, signups }) => [bucket, signups]));
  const workByBucket = new Map(workByPeriod.results.map((row) => [row.bucket, row]));
  const activity: OperatorOverview["activity"] = [];
  for (let time = Math.floor(startMs / step) * step; time <= endMs; time += step) {
    const bucketStart = new Date(time).toISOString();
    const key = bucketStart.slice(0, prefixLength);
    const work = workByBucket.get(key);
    activity.push({
      bucketStart,
      signups: joinsByBucket.get(key) ?? 0,
      activeBuilders: work?.active_users ?? 0,
      projects: work?.projects ?? 0,
      models: work?.models ?? 0,
      datasets: work?.datasets ?? 0,
      runs: work?.runs ?? 0,
    });
  }
  return {
    windowStartedAt: since,
    activityUnit: unit,
    activity,
    newUsers: activity.reduce((sum, period) => sum + period.signups, 0),
    activeBuilders: total?.active_users ?? 0,
    activatedNewUsers: total?.activated_new_users ?? 0,
    newProjects: total?.projects ?? 0,
    users: accounts.results.map((row) => ({
      id: row.id,
      name: row.name,
      email: row.email,
      registeredAt: new Date(row.registered_ms).toISOString(),
      projectCount: row.project_count,
      periodProjectCount: row.period_projects ?? 0,
      periodModelCount: row.period_models ?? 0,
      periodDatasetCount: row.period_datasets ?? 0,
      periodRunCount: row.period_runs ?? 0,
      periodFailedRunCount: row.period_failed_runs ?? 0,
      lastActivityAt: row.last_activity_at,
    })),
  } as const;
}
