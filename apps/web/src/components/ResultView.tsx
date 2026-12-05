import type { CustomSeriesRenderItem, EChartsOption } from "echarts";
import { lazy, memo, Suspense, useState } from "react";
import { reportEvidenceAnchor } from "@uncertaintycat/contracts";

import type {
  AnalysisResult,
  MatrixData,
  SeriesData,
  TableData,
} from "@uncertaintycat/contracts";
import { InputDesignPlot } from "./InputDesignPlot";

import {
  finiteTableNumber,
  parityDomain,
  sobolConfidenceRows,
  TABLE_CHART_DEFINITIONS,
  tableColumnIndex,
  type TableChartDefinition,
} from "./analysisVisuals";

const EChart = lazy(() =>
  import("./EChart").then((module) => ({ default: module.EChart })),
);

const metricFormat = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 6 });

export function formatValue(value: unknown): string {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return String(value);
    if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 100_000))
      return value.toExponential(4);
    return metricFormat.format(value);
  }
  return String(value ?? "—");
}

function tableValue(value: unknown): string | number | boolean | null {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value);
  if (value === undefined) return null;
  return JSON.stringify(value);
}

const TABLE_PAGE_SIZE = 25;

export function DataTable({ table }: { table: TableData }) {
  const [page, setPage] = useState(0);
  const lastPage = Math.max(0, Math.ceil(table.rows.length / TABLE_PAGE_SIZE) - 1);
  const currentPage = Math.min(page, lastPage);
  const start = currentPage * TABLE_PAGE_SIZE;
  const end = Math.min(start + TABLE_PAGE_SIZE, table.rows.length);
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{table.columns.map((column, index) => <th scope="col" key={index}>{column}</th>)}</tr></thead>
        <tbody>
          {table.rows.slice(start, end).map((row, index) => (
            <tr key={start + index}>{row.map((value, column) => <td key={column}>{String(value ?? "—")}</td>)}</tr>
          ))}
        </tbody>
      </table>
      {lastPage > 0 && (
        <div className="table-pagination">
          <button className="button secondary small" type="button" disabled={currentPage === 0}
            onClick={() => setPage(currentPage - 1)}>Previous rows</button>
          <span role="status">{start + 1}–{end} of {table.rows.length.toLocaleString()}</span>
          <button className="button secondary small" type="button" disabled={currentPage === lastPage}
            onClick={() => setPage(currentPage + 1)}>Next rows</button>
        </div>
      )}
      {table.truncated && <p className="table-note">{table.rows.length.toLocaleString()} of {table.row_count.toLocaleString()} generated rows were retained.</p>}
    </div>
  );
}

function ChartLoading() {
  return <div className="chart-loading" aria-live="polite">Loading interactive chart…</div>;
}

export function wrapChartLabel(value: string, maximumLineLength = 16) {
  if (value.length <= maximumLineLength) return value;
  const words = value.split(/\s+/);
  if (words.length === 1) return value;
  const lines: string[] = [];
  for (const word of words) {
    const current = lines.at(-1);
    if (!current || `${current} ${word}`.length > maximumLineLength)
      lines.push(word);
    else lines[lines.length - 1] = `${current} ${word}`;
  }
  return lines.join("\n");
}

function Heatmap({ name, matrix, anchor, note }: { name: string; matrix: MatrixData; anchor: string; note?: string }) {
  const values = matrix.values.flatMap((row, rowIndex) =>
    row.map((value, columnIndex) => [columnIndex, rowIndex, value] as [number, number, number | null]),
  );
  const finite = values.map((item) => item[2]).filter((value): value is number => value !== null && Number.isFinite(value));
  const extent = Math.max(...finite.map(Math.abs), 1e-12);
  const denseColumns = matrix.column_labels.length > 5;
  const height = Math.min(
    620,
    Math.max(390, matrix.row_labels.length * 34 + 190),
  );
  const option: EChartsOption = {
    tooltip: { position: "top", confine: true },
    toolbox: { top: 4, right: 8, feature: { saveAsImage: { title: "Export image" }, restore: {} } },
    grid: {
      top: 42,
      right: 34,
      bottom: denseColumns ? 132 : 112,
      left: 88,
      containLabel: true,
    },
    xAxis: {
      type: "category",
      data: matrix.column_labels,
      splitArea: { show: true },
      axisLabel: {
        interval: 0,
        hideOverlap: false,
        rotate: denseColumns ? 24 : 0,
        margin: 14,
        formatter: (value: string) => wrapChartLabel(value),
      },
    },
    yAxis: {
      type: "category",
      data: matrix.row_labels,
      splitArea: { show: true },
      axisLabel: {
        interval: 0,
        hideOverlap: false,
        formatter: (value: string) => wrapChartLabel(value),
      },
    },
    visualMap: {
      min: -extent,
      max: extent,
      calculable: true,
      orient: "horizontal",
      left: "center",
      bottom: 10,
      textGap: 8,
      inRange: { color: ["#c94f61", "#f7f8fa", "#08717b"] },
    },
    series: [{ name, type: "heatmap", data: values, label: { show: matrix.row_labels.length <= 12 && matrix.column_labels.length <= 12, formatter: (params) => formatValue((params.value as unknown[])[2]) }, emphasis: { itemStyle: { shadowBlur: 8, shadowColor: "rgba(0,0,0,0.25)" } } }],
  };
  return (
    <section className="plot-panel" id={anchor}>
      <h4>{name.replaceAll("_", " ")}</h4>
      {note && <p className="muted-copy">{note}</p>}
      <Suspense fallback={<ChartLoading />}><EChart option={option} ariaLabel={`${name} heatmap with ${matrix.row_labels.length} rows and ${matrix.column_labels.length} columns; every input label is shown`} height={height} /></Suspense>
      <details className="chart-data-fallback"><summary>Exact heatmap values</summary><DataTable table={{ columns: ["Row", ...matrix.column_labels], rows: matrix.values.map((row, index) => [matrix.row_labels[index] ?? index, ...row]), row_count: matrix.values.length, truncated: false }} /></details>
    </section>
  );
}

function SobolConfidenceChart({ rows }: { rows: ReturnType<typeof sobolConfidenceRows> }) {
  const dense = rows.length > 12;
  const categories = rows.map((row) => row.input);
  const groups = [
    { key: "first" as const, name: "First order", color: "#248391", offset: -5 },
    { key: "total" as const, name: "Total order", color: "#8660c5", offset: 5 },
  ];
  const option: EChartsOption = {
    legend: { top: 8, left: 10, data: groups.map(({ name }) => name) },
    toolbox: { top: 4, right: 8, feature: { saveAsImage: { title: "Export image" } } },
    grid: { top: 52, left: 15, right: dense ? 44 : 20, bottom: 58, containLabel: true },
    xAxis: {
      type: "value",
      name: "Variance share",
      nameLocation: "middle",
      nameGap: 32,
      axisLabel: { formatter: formatValue },
    },
    yAxis: {
      type: "category",
      data: categories,
      inverse: true,
      axisLabel: { width: 96, overflow: "truncate" },
    },
    tooltip: {
      trigger: "item",
      confine: true,
      renderMode: "richText",
      formatter: (item) => {
        if (Array.isArray(item)) return "";
        const [label, estimate, lower, upper] = item.value as [number, number, number, number];
        return `${categories[label]} · ${item.seriesName}\nEstimate: ${formatValue(estimate)}\nInterval: ${formatValue(lower)} to ${formatValue(upper)}`;
      },
    },
    ...(dense ? {
      dataZoom: [{ type: "slider" as const, yAxisIndex: 0, right: 5, width: 15, startValue: 0, endValue: 11 }],
    } : {}),
    series: groups.map(({ key, name, color, offset }) => ({
      type: "custom",
      name,
      itemStyle: { color },
      data: rows.map((row, index) => [index, row[key].estimate, row[key].lower, row[key].upper]),
      encode: { x: [1, 2, 3], y: 0 },
      clip: true,
      renderItem: (_params, api) => {
        const estimate = api.coord([api.value(1), api.value(0)]);
        const lower = api.coord([api.value(2), api.value(0)])[0];
        const upper = api.coord([api.value(3), api.value(0)])[0];
        const [x, center] = estimate;
        if (x === undefined || center === undefined || lower === undefined || upper === undefined)
          return;
        const y = center + offset;
        return {
          type: "group",
          children: [
            { type: "line", shape: { x1: lower, x2: upper, y1: y, y2: y }, style: { stroke: color, lineWidth: 2 } },
            { type: "line", shape: { x1: lower, x2: lower, y1: y - 3, y2: y + 3 }, style: { stroke: color } },
            { type: "line", shape: { x1: upper, x2: upper, y1: y - 3, y2: y + 3 }, style: { stroke: color } },
            { type: "circle", shape: { cx: x, cy: y, r: 4 }, style: { fill: color } },
          ],
        };
      },
    })),
  };
  return (
    <section className="plot-panel evidence-visual">
      <h4>Sobol indices and confidence intervals</h4>
      <p className="muted-copy">Dots show the estimates. Whiskers show the intervals reported by OpenTURNS. Exact values are in the Indices table.</p>
      <Suspense fallback={<ChartLoading />}>
        <EChart option={option} ariaLabel={`First-order and total-order Sobol estimates with confidence intervals for ${rows.length} inputs`}
          height={Math.max(270, Math.min(rows.length, 12) * 30 + 118)} />
      </Suspense>
    </section>
  );
}

function TableChart({
  definition,
  table,
}: {
  definition: TableChartDefinition;
  table: TableData;
}) {
  if (definition.kind === "scatter") {
    const labelIndex = tableColumnIndex(table, definition.label);
    const xIndex = tableColumnIndex(table, definition.x);
    const yIndex = tableColumnIndex(table, definition.y);
    if ([labelIndex, xIndex, yIndex].some((index) => index < 0)) return null;
    const points = table.rows.flatMap((row) => {
      const x = finiteTableNumber(row[xIndex]);
      const y = finiteTableNumber(row[yIndex]);
      if (x === undefined || y === undefined) return [];
      return [{ name: String(row[labelIndex] ?? "Input"), value: [x, y] }];
    });
    if (!points.length) return null;
    const option: EChartsOption = {
      tooltip: { trigger: "item" },
      toolbox: {
        right: 4,
        feature: { dataZoom: {}, restore: {}, saveAsImage: { title: "Export image" } },
      },
      grid: { top: 46, right: 36, bottom: 66, left: 57, containLabel: true },
      xAxis: {
        type: "value",
        name: definition.x,
        nameLocation: "middle",
        nameGap: 36,
        scale: true,
      },
      yAxis: {
        type: "value",
        name: definition.y,
        nameLocation: "middle",
        nameGap: 52,
        scale: true,
      },
      series: [
        {
          name: "Inputs",
          type: "scatter",
          data: points,
          symbolSize: 12,
          label: {
            show: points.length <= 8,
            position: "top",
            formatter: "{b}",
          },
        },
      ],
    };
    return (
      <section className="plot-panel evidence-visual">
        <h4>{definition.title}</h4>
        <Suspense fallback={<ChartLoading />}>
          <EChart
            option={option}
            ariaLabel={`${definition.title}; ${points.length} labelled inputs`}
          />
        </Suspense>
      </section>
    );
  }

  const categoryIndex = tableColumnIndex(table, definition.category);
  const valueIndices = definition.values.map((column) =>
    tableColumnIndex(table, column),
  );
  if (categoryIndex < 0 || valueIndices.some((index) => index < 0)) return null;
  const rows = table.rows.filter((row) =>
    valueIndices.some((index) => finiteTableNumber(row[index]) !== undefined),
  );
  if (!rows.length) return null;
  const categories = rows.map((row) => String(row[categoryIndex] ?? "Input"));
  const horizontal = categories.length > 8 || categories.some((item) => item.length > 18);
  const dense = horizontal && categories.length > 15;
  const height = horizontal
    ? Math.max(360, Math.min(categories.length, 15) * 31 + 140)
    : 370;
  const series = definition.values.map((column, index) => ({
    name: column,
    type: "bar" as const,
    data: rows.map((row) => finiteTableNumber(row[valueIndices[index]!]) ?? null),
    ...(definition.stacked ? { stack: "total" } : {}),
    emphasis: { focus: "series" as const },
  }));
  const categoryAxis = {
    type: "category" as const,
    data: categories,
    axisLabel: {
      interval: 0,
      hideOverlap: false,
      rotate: !horizontal && categories.length > 6 ? 24 : 0,
      formatter: (value: string) => wrapChartLabel(value),
    },
  };
  const valueAxis = { type: "value" as const, scale: true };
  const option: EChartsOption = {
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { top: 8, left: 12, data: definition.values },
    toolbox: { top: 4, right: 8, feature: { restore: {}, saveAsImage: { title: "Export image" } } },
    grid: horizontal
      ? { top: 52, right: dense ? 50 : 30, bottom: 42, left: 14, containLabel: true }
      : { top: 52, right: 30, bottom: 74, left: 66, containLabel: true },
    xAxis: horizontal ? valueAxis : categoryAxis,
    yAxis: horizontal ? { ...categoryAxis, inverse: true } : valueAxis,
    ...(dense ? {
      dataZoom: [{ type: "slider" as const, yAxisIndex: 0, right: 7, width: 15, startValue: 0, endValue: 14 }],
    } : {}),
    series,
  };
  return (
    <section className="plot-panel evidence-visual">
      <h4>{definition.title}</h4>
      <Suspense fallback={<ChartLoading />}>
        <EChart
          option={option}
          ariaLabel={`${definition.title}; ${categories.length} inputs and ${definition.values.length} numerical series`}
          height={height}
        />
      </Suspense>
    </section>
  );
}

function TableCharts({ result }: { result: AnalysisResult }) {
  if (result.analysis_key === "sobol" && result.payload.tables.indices) {
    const rows = sobolConfidenceRows(result.payload.tables.indices);
    if (rows.length) return <SobolConfidenceChart rows={rows} />;
  }
  const definitions = TABLE_CHART_DEFINITIONS[result.analysis_key] ?? [];
  return definitions.map((definition, index) => {
    const table = result.payload.tables[definition.table];
    return table ? (
      <TableChart
        definition={definition}
        key={`${definition.table}-${definition.title}-${index}`}
        table={table}
      />
    ) : null;
  });
}

function histogram(values: number[]) {
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  if (minimum === maximum) {
    return { labels: [formatValue(minimum)], counts: [values.length] };
  }
  const binCount = Math.max(8, Math.min(40, Math.ceil(Math.log2(values.length) + 1)));
  const width = (maximum - minimum) / binCount;
  const counts = Array.from({ length: binCount }, () => 0);
  for (const value of values) {
    const index = Math.min(binCount - 1, Math.floor((value - minimum) / width));
    counts[index] = (counts[index] ?? 0) + 1;
  }
  const labels = counts.map((_, index) => {
    const lower = minimum + index * width;
    const upper = lower + width;
    return `${formatValue(lower)}–${formatValue(upper)}`;
  });
  return { labels, counts };
}

function OutputHistograms({ series }: { series: Record<string, SeriesData> }) {
  return Object.entries(series).flatMap(([key, value]) => {
    const values = value.y.flatMap((item) => {
      const numerical = finiteTableNumber(item);
      return numerical === undefined ? [] : [numerical];
    });
    if (!values.length) return [];
    const { labels, counts } = histogram(values);
    const option: EChartsOption = {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      toolbox: { top: 4, right: 8, feature: { dataZoom: {}, restore: {}, saveAsImage: { title: "Export image" } } },
      grid: { top: 42, right: 30, bottom: labels.length > 20 ? 142 : 122, left: 68, containLabel: true },
      dataZoom: labels.length > 20
        ? [{ type: "inside" }, { type: "slider", bottom: 10, height: 22 }]
        : [{ type: "inside" }],
      xAxis: { type: "category", data: labels, name: value.y_label ?? value.name, nameLocation: "middle", nameGap: 72, axisLabel: { rotate: 30, hideOverlap: true } },
      yAxis: { type: "value", name: "Frequency", minInterval: 1 },
      series: [{ name: value.name, type: "bar", data: counts, barMaxWidth: 42 }],
    };
    return [
      <section className="plot-panel evidence-visual" key={key} id={reportEvidenceAnchor("series", "monte_carlo", key)}>
        <h4>Output distribution · {value.name}</h4>
        <Suspense fallback={<ChartLoading />}>
          <EChart
            option={option}
            ariaLabel={`Histogram of ${value.name} with ${values.length} retained samples`}
            height={labels.length > 20 ? 400 : 360}
          />
        </Suspense>
        <details className="chart-data-fallback">
          <summary>Exact chart data</summary>
          <DataTable
            table={{
              columns: ["Output interval", "Frequency"],
              rows: labels.map((label, index) => [
                label,
                counts[index] ?? 0,
              ]),
              row_count: labels.length,
              truncated: false,
            }}
          />
        </details>
      </section>,
    ];
  });
}

function SeriesChart({ analysis, series, metrics }: {
  analysis: string;
  series: Record<string, SeriesData>;
  metrics: AnalysisResult["payload"]["metrics"];
}) {
  const entries = Object.entries(series).map(([key, value]) => ({
    key,
    value,
    points: value.x.flatMap((item, index) => {
      const x = finiteTableNumber(item);
      const y = finiteTableNumber(value.y[index]);
      return x === undefined || y === undefined ? [] : [[x, y] as [number, number]];
    }),
  })).filter((entry) => entry.points.length > 0);
  if (!entries.length) return null;
  const isParity = entries.every((entry) => /^(validation|observed_vs_predicted.*)$/.test(entry.key));
  const isQuantile = analysis === "quantile_confidence";
  const quantileBounds = isQuantile ? [
    { name: "Lower bound", xAxis: metrics.lower_bound },
    { name: "Upper bound", xAxis: metrics.upper_bound },
  ].flatMap(({ name, xAxis }) => typeof xAxis === "number" ? [{ name, xAxis }] : []) : [];
  const scatter = isParity || (entries.length === 1 && /scatter|qq/i.test(entries[0]!.key));
  const domain = isParity ? parityDomain(entries.flatMap((entry) => entry.points)) : undefined;
  const pointCount = Math.max(...entries.map((entry) => entry.points.length));
  const lower = entries.find((entry) => /confidence.*lower|lower.*confidence/i.test(`${entry.key} ${entry.value.name}`));
  const upper = entries.find((entry) => /confidence.*upper|upper.*confidence/i.test(`${entry.key} ${entry.value.name}`));
  const compatibleBand =
    !scatter &&
    lower &&
    upper &&
    lower.points.length > 1 &&
    lower.points.length === upper.points.length &&
    lower.points.every(([x], index) => x === upper.points[index]?.[0]);
  const visibleEntries = compatibleBand
    ? entries.filter((entry) => entry !== lower && entry !== upper)
    : entries;
  const renderConfidenceBand: CustomSeriesRenderItem = (_params, api) => ({
    type: "polygon",
    shape: {
      points: [
        api.coord([api.value(0), api.value(1)]),
        api.coord([api.value(0), api.value(2)]),
        api.coord([api.value(3), api.value(5)]),
        api.coord([api.value(3), api.value(4)]),
      ],
    },
    style: {
      fill: "rgba(49, 105, 220, 0.22)",
      stroke: "none",
    },
  });
  const chartSeries: NonNullable<EChartsOption["series"]> = compatibleBand
    ? [
        {
          name: "95% confidence band",
          type: "custom",
          renderItem: renderConfidenceBand,
          data: lower.points.slice(0, -1).map(([x, lowerY], index) => [
            x,
            lowerY,
            upper.points[index]![1],
            lower.points[index + 1]![0],
            lower.points[index + 1]![1],
            upper.points[index + 1]![1],
          ]),
          encode: { x: [0, 3], y: [1, 2, 4, 5] },
          itemStyle: { color: "rgba(49, 105, 220, 0.22)" },
          tooltip: { show: false },
          silent: true,
          clip: true,
          z: 1,
        },
        ...visibleEntries.map((entry) => ({
          name: entry.value.name,
          type: "line" as const,
          data: entry.points,
          symbolSize: 4,
          showSymbol: entry.points.length < 200,
          sampling: "lttb" as const,
          lineStyle: { width: 2.2 },
          z: 2,
        })),
      ]
    : entries.map((entry) => ({
        name: entry.value.name,
        type: scatter ? "scatter" as const : "line" as const,
        data: entry.points,
        symbolSize: scatter ? 7 : 4,
        showSymbol: scatter || entry.points.length < 200,
        sampling: "lttb" as const,
        ...(quantileBounds.length ? { markLine: {
          silent: true,
          symbol: "none",
          label: { formatter: "{b}", position: "insideEndTop" as const },
          lineStyle: { type: "dashed" as const },
          data: quantileBounds,
        } } : {}),
      }));
  if (domain) {
    const [minimum, maximum] = domain;
    chartSeries.push({
      name: "Exact agreement",
      type: "line",
      data: [[minimum, minimum], [maximum, maximum]],
      showSymbol: false,
      itemStyle: { color: "#8493aa" },
      lineStyle: { type: "dashed", width: 1.5 },
      tooltip: { show: false },
      silent: true,
      z: 1,
    });
  }
  const option: EChartsOption = {
    tooltip: { trigger: scatter ? "item" : "axis", confine: true, valueFormatter: formatValue },
    legend: {
      top: 8,
      left: 12,
      data: [
        ...visibleEntries.map((entry) => entry.value.name),
        ...(compatibleBand ? ["95% confidence band"] : []),
        ...(domain ? ["Exact agreement"] : []),
      ],
    },
    toolbox: { top: 4, right: 8, feature: { ...(isParity ? {} : { dataZoom: {}, restore: {} }), saveAsImage: { title: "Export image" } } },
    grid: { top: 68, right: 20, bottom: !isParity && pointCount > 100 ? 106 : 64, left: 45, containLabel: true },
    dataZoom: isParity ? [] : pointCount > 100
      ? [{ type: "inside" }, { type: "slider", bottom: 10, height: 22 }]
      : [{ type: "inside" }],
    xAxis: { type: "value", name: entries[0]!.value.x_label ?? "x", nameLocation: "middle", nameGap: 34, scale: true, ...(domain ? { min: domain[0], max: domain[1] } : {}) },
    yAxis: { type: "value", name: entries[0]!.value.y_label ?? "y", nameLocation: "middle", nameGap: 40, scale: true, ...(domain ? { min: domain[0], max: domain[1] } : isQuantile ? { min: 0, max: 1 } : {}) },
    series: chartSeries,
  };
  const maxRows = Math.max(...entries.map((entry) => entry.value.x.length));
  const rows = Array.from({ length: maxRows }, (_, index) => entries.flatMap((entry) => [tableValue(entry.value.x[index]), tableValue(entry.value.y[index])]));
  return (
    <section className="plot-panel">
      {entries.map(({ key }) => <span key={key} className="chart-evidence-anchor" id={reportEvidenceAnchor("series", analysis, key)} />)}
      <h4>{isQuantile ? "Quantile confidence evidence" : isParity ? "Observed versus predicted" : scatter ? "Sample comparison" : "Convergence and series"}</h4>
      {isQuantile && <p className="muted-copy">The plot shows selected order statistics. Dashed lines mark the finite confidence bounds.</p>}
      {isParity && <p className="muted-copy">Both axes use the same range. The dashed line marks exact agreement.</p>}
      <Suspense fallback={<ChartLoading />}><EChart option={option} ariaLabel={isQuantile ? "Cumulative sample fractions at selected output values with quantile confidence bounds" : isParity ? "Observed versus predicted chart with a diagonal for exact agreement" : compatibleBand ? `Convergence chart with ${visibleEntries.length} estimate series and a shaded 95% confidence band` : `Interactive result chart with ${entries.length} series`} height={pointCount > 100 ? 400 : 360} /></Suspense>
      <details className="chart-data-fallback"><summary>Exact chart data</summary><DataTable table={{ columns: entries.flatMap((entry) => [`${entry.value.name} · ${entry.value.x_label ?? "x"}`, `${entry.value.name} · ${entry.value.y_label ?? "y"}`]), rows, row_count: maxRows, truncated: false }} /></details>
    </section>
  );
}

export const ResultView = memo(function ResultView({ result }: { result: AnalysisResult }) {
  const metricEntries = Object.entries(result.payload.metrics);
  const hasSeries = Object.keys(result.payload.series).length > 0;
  return (
    <div className="result-view">
      {result.warnings.length > 0 && <div className="warning-box"><strong>Review before interpretation</strong>{result.warnings.map((warning) => <p key={warning}>{warning}</p>)}</div>}
      {metricEntries.length > 0 && <div className="metrics-grid">{metricEntries.map(([name, value]) => <div className="metric" key={name} id={reportEvidenceAnchor("metric", result.analysis_key, name)}><span>{name.replaceAll("_", " ")}</span><strong>{formatValue(value)}</strong></div>)}</div>}
      <TableCharts result={result} />
      {hasSeries && result.analysis_key === "monte_carlo" && <OutputHistograms series={result.payload.series} />}
      {hasSeries && result.analysis_key !== "monte_carlo" && <SeriesChart analysis={result.analysis_key} series={result.payload.series} metrics={result.payload.metrics} />}
      {result.analysis_key === "space_filling_design" && result.payload.tables.input_design &&
        <InputDesignPlot table={result.payload.tables.input_design} />}
      {Object.entries(result.payload.matrices).map(([name, matrix]) => <Heatmap
        key={name} name={name} matrix={matrix} anchor={reportEvidenceAnchor("matrix", result.analysis_key, name)}
        {...(result.analysis_key === "sobol" && name === "second_order"
          ? { note: "Diagonal zeros are placeholders. Pairwise cells show estimates alone. Compare runs at larger budgets when an interaction affects a decision." }
          : {})}
      />)}
      {Object.entries(result.payload.tables).map(([name, table]) => {
        const anchor = reportEvidenceAnchor("table", result.analysis_key, name);
        if (name === "input_design") return <details className="result-block" key={name} id={anchor}><summary>Input coordinates · {table.row_count.toLocaleString()} retained rows</summary><DataTable table={table} /></details>;
        if (name === "samples") return <details className="result-block" key={name} id={anchor}><summary>Sample rows · {table.row_count.toLocaleString()} generated</summary><DataTable table={table} /></details>;
        return <section className="result-block" key={name} id={anchor}><div className="block-heading"><h4>{name.replaceAll("_", " ")}</h4><span>{table.row_count.toLocaleString()} rows</span></div><DataTable table={table} /></section>;
      })}
      {Object.keys(result.payload.facts).length > 0 && <section className="facts"><h4>Grounded facts</h4><dl>{Object.entries(result.payload.facts).map(([name, value]) => <div key={name} id={reportEvidenceAnchor("fact", result.analysis_key, name)}><dt>{name.replaceAll(".", " · ").replaceAll("_", " ")}</dt><dd>{formatValue(value)}</dd></div>)}</dl></section>}
      {result.assumptions.length > 0 && <details className="assumptions"><summary>Method assumptions and provenance</summary><ul>{result.assumptions.map((item) => <li key={item}>{item}</li>)}</ul><p>OpenTURNS {result.openturns_version} · Core {result.uq_core_version} · Seed {result.seed} · {formatValue(result.runtime.duration_ms)} ms</p></details>}
    </div>
  );
});
