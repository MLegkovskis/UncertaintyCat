import type { OperatorAccountFilter, OperatorOverview } from "@uncertaintycat/contracts";
import type { EChartsOption } from "echarts";
import { Activity, ArrowUpRight, UserPlus, Users } from "lucide-react";
import { useMemo, useState } from "react";

import { EChart } from "./EChart";
import { EmptyState } from "./Status";

const integer = new Intl.NumberFormat();
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 0 });
const utcDay = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
const utcHour = new Intl.DateTimeFormat(undefined, {
  hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "UTC",
});
const compactDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

const workSeries = [
  { key: "projects", name: "Projects", color: "#229c93" },
  { key: "models", name: "Models", color: "#578ee1" },
  { key: "datasets", name: "Datasets", color: "#ae75c8" },
  { key: "runs", name: "Runs", color: "#ca8337" },
] as const;

function activityLabels(user: OperatorOverview["users"][number]) {
  const counts = [
    [user.periodProjectCount, "project", "projects"],
    [user.periodModelCount, "model", "models"],
    [user.periodDatasetCount, "dataset", "datasets"],
    [user.periodRunCount, "run", "runs"],
  ] as const;
  return counts
    .filter(([count]) => count > 0)
    .map(([count, singular, plural]) => `${integer.format(count)} ${count === 1 ? singular : plural}`)
    .join(" · ");
}

export function OperatorAudience({ data, filter, onFilter, refreshing }: {
  data: OperatorOverview;
  filter: OperatorAccountFilter;
  onFilter: (filter: OperatorAccountFilter) => void;
  refreshing: boolean;
}) {
  const [metric, setMetric] = useState<"people" | "work">("people");
  const { summary, activity, activityUnit, windowStartedAt, generatedAt } = data;
  const hourly = activityUnit === "hour";
  const option = useMemo<EChartsOption>(() => {
    const formatBucket = (value: string) => (hourly ? utcHour : utcDay).format(new Date(value));
    const series: NonNullable<EChartsOption["series"]> = metric === "people" ? [
      { name: "New signups", type: "bar", barMaxWidth: 28, color: "#229c93", data: activity.map((row) => row.signups) },
      { name: "Active users", type: "line", symbol: "circle", symbolSize: 6, color: "#578ee1", data: activity.map((row) => row.activeBuilders) },
    ] : workSeries.map(({ key, name, color }) => ({
      name, color, type: "bar" as const, stack: "workspace", barMaxWidth: 28, data: activity.map((row) => row[key]),
    }));
    return {
      tooltip: { trigger: "axis", confine: true },
      legend: { bottom: 8, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 24, top: 24, bottom: 67 },
      xAxis: {
        type: "category",
        data: activity.map(({ bucketStart }) => bucketStart),
        axisLabel: {
          formatter: formatBucket,
          hideOverlap: true,
          interval: Math.max(0, Math.floor(activity.length / 7) - 1),
        },
      },
      yAxis: { type: "value", min: 0, minInterval: 1 },
      series,
    };
  }, [activity, hourly, metric]);

  return (
    <section className="operator-audience" aria-label="Accounts and activity" aria-busy={refreshing}>
      <div className="operator-kpis" aria-label="Account summary">
        <article>
          <Users /><span>Registered accounts</span>
          <strong>{integer.format(summary.users)}</strong>
          <small>All time</small>
        </article>
        <article>
          <UserPlus /><span>New signups</span>
          <strong>{integer.format(summary.newUsers)}</strong>
          <small>Joined in this window</small>
        </article>
        <article>
          <Activity /><span>Active users</span>
          <strong>{integer.format(summary.activeBuilders)}</strong>
          <small>Distinct accounts with study activity</small>
        </article>
        <article>
          <ArrowUpRight /><span>New users who started work</span>
          <strong>{integer.format(summary.activatedNewUsers)}</strong>
          <small>{summary.newUsers
            ? `${percent.format(summary.activatedNewUsers / summary.newUsers)} of new signups`
            : "No signups in this window"}</small>
        </article>
      </div>

      <article className="operator-panel">
        <header>
          <div>
            <h2>Signup and activity trends</h2>
            <p>{hourly ? "Hourly" : "Daily"} counts · UTC</p>
          </div>
          <div className="operator-chart-toggle" role="group" aria-label="Activity chart view">
            <button type="button" aria-pressed={metric === "people"} onClick={() => setMetric("people")}>People</button>
            <button type="button" aria-pressed={metric === "work"} onClick={() => setMetric("work")}>Study work</button>
          </div>
        </header>
        <EChart
          option={option}
          ariaLabel={metric === "people"
            ? "New signups and distinct active users over time"
            : "Projects, models, datasets and runs over time"}
          height={280}
        />
        <p className="operator-chart-note">
          Activity means creating a project, saving a model, adding a dataset, or starting a run.
          Counts cover {compactDate.format(new Date(windowStartedAt))} to {compactDate.format(new Date(generatedAt))} in your local time.
        </p>
        <details className="operator-activity-data">
          <summary>View activity counts</summary>
          <div className="operator-table-wrap" role="region" aria-label="Activity counts" tabIndex={0}>
            <table className="operator-table">
              <thead>
                <tr>
                  <th scope="col">{hourly ? "Hour" : "Day"} (UTC)</th>
                  <th scope="col">New signups</th>
                  <th scope="col">Active users</th>
                  {workSeries.map(({ key, name }) => <th scope="col" key={key}>{name}</th>)}
                </tr>
              </thead>
              <tbody>
                {activity.map((row) => {
                  const date = new Date(row.bucketStart);
                  return (
                    <tr key={row.bucketStart}>
                      <th scope="row">{utcDay.format(date)}{hourly && ` ${utcHour.format(date)}`}</th>
                      <td>{row.signups}</td>
                      <td>{row.activeBuilders}</td>
                      {workSeries.map(({ key }) => <td key={key}>{row[key]}</td>)}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </details>
      </article>

      <article className="operator-panel">
        <header>
          <div>
            <h2>Accounts</h2>
            <p role="status">{data.accountFilter === filter
              ? `${integer.format(data.users.length)} of ${integer.format(data.matchedAccounts)} shown`
              : "Updating account list…"}</p>
          </div>
          <div className="operator-controls">
            <label>
              <span>Show accounts</span>
              <select value={filter} onChange={(event) => onFilter(event.target.value as OperatorAccountFilter)}>
                <option value="all">All accounts</option>
                <option value="new">Joined in this window</option>
                <option value="active">Active in this window</option>
              </select>
            </label>
          </div>
        </header>
        {data.users.length ? (
          <div className="operator-table-wrap" role="region" aria-label="Accounts table" tabIndex={0}>
            <table className="operator-table">
              <thead>
                <tr>
                  <th scope="col">Account</th>
                  <th scope="col">Joined</th>
                  <th scope="col">Activity in this window</th>
                  <th scope="col">Latest study activity</th>
                </tr>
              </thead>
              <tbody>{data.users.map((user) => (
                <tr key={user.id}>
                  <td><strong>{user.name}</strong><small>{user.email}</small></td>
                  <td><time dateTime={user.registeredAt}>{compactDate.format(new Date(user.registeredAt))}</time></td>
                  <td>
                    {activityLabels(user) || "No study activity"}
                    {user.periodFailedRunCount > 0 && <small>
                      {integer.format(user.periodFailedRunCount)} {user.periodFailedRunCount === 1 ? "run" : "runs"} with failures
                    </small>}
                  </td>
                  <td>{user.lastActivityAt ? <time dateTime={user.lastActivityAt}>{compactDate.format(new Date(user.lastActivityAt))}</time> : "—"}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        ) : <EmptyState title="No matching accounts" body="Choose another account filter or reporting window." />}
      </article>
    </section>
  );
}
