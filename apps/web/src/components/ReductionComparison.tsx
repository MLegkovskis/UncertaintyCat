import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  MAX_COMPARISON_CSV_BYTES,
  MAX_COMPARISON_POINTS,
  type ComparisonSettings,
  type ComparisonSummary,
  type ModelComparison,
  type ModelVersion,
} from "@uncertaintycat/contracts";
import type { EChartsOption } from "echarts";
import { Download, FileUp, GitCompareArrows } from "lucide-react";
import { useMemo, useState } from "react";

import { api } from "../api";
import { EChart } from "./EChart";
import { DataTable, formatValue } from "./ResultView";
import { parityDomain } from "./analysisVisuals";

type ThresholdOperator = NonNullable<ComparisonSettings["event"]>["operator"];

function ComparisonEvidence({ comparison }: { comparison: ModelComparison }) {
  const { result } = comparison;
  const option = useMemo<EChartsOption>(() => {
    const paired = result.rows.map(({ full, reduced }) => [full, reduced] as const);
    const [min, max] = parityDomain(paired) ?? [0, 1];
    return {
      grid: { containLabel: true, left: 24, right: 18, top: 18, bottom: 40 },
      tooltip: { trigger: "item", confine: true },
      xAxis: { type: "value", name: "Full response", nameLocation: "middle", nameGap: 28, min, max },
      yAxis: { type: "value", name: "Reduced response", nameLocation: "middle", nameGap: 38, min, max },
      series: [
        { name: "Perfect agreement", type: "line", data: [[min, min], [max, max]], symbol: "none", silent: true, lineStyle: { type: "dashed", color: "#8595a7" } },
        { name: "Paired responses", type: "scatter", data: paired.map((point) => [...point]), symbolSize: 7, itemStyle: { color: "#16a394", opacity: 0.8 } },
      ],
    };
  }, [result.rows]);
  return (
    <div className="comparison-results">
      <div className="comparison-results-heading">
        <div>
          <h4>Paired results for {result.output_name}</h4>
          <p>{result.rows.length} points · {result.model_evaluations} model evaluations · {result.design_kind === "sample" ? `parent distribution, seed ${result.seed}` : "supplied CSV"} · OpenTURNS {result.openturns_version}</p>
        </div>
        <a className="button secondary small" href={`/api/v1/reduction-comparisons/${comparison.id}`} download="reduction-comparison.json"><Download /> Evidence JSON</a>
      </div>
      <div className="calibration-run-controls">
        <div><span>RMSE</span><strong>{formatValue(result.metrics.rmse)}</strong></div>
        <div><span>Mean absolute error</span><strong>{formatValue(result.metrics.mae)}</strong></div>
        <div><span>Largest absolute error</span><strong>{formatValue(result.metrics.max_absolute_residual)}</strong></div>
        <div><span>Mean difference (full − reduced)</span><strong>{formatValue(result.metrics.mean_residual)}</strong></div>
      </div>
      {result.tolerance && <p><strong>{result.tolerance.outside} of {result.rows.length} outside tolerance</strong> · absolute error &gt; {formatValue(result.tolerance.absolute)}</p>}
      {result.event && (
        <p><strong>{result.event.disagreed_count} of {result.rows.length} event disagreements</strong> · {result.output_name} {result.event.operator} {formatValue(result.event.threshold)} · full met the event on {result.event.full_count} points, reduced on {result.event.reduced_count}</p>
      )}
      <figure className="holdout-chart">
        <EChart option={option} ariaLabel={`Full versus reduced predictions for ${result.output_name}`} height={310} />
        <figcaption>Each point compares two predictions at the same retained input values. The dashed line shows perfect agreement.</figcaption>
      </figure>
      <details>
        <summary>Exact operating points and paired predictions</summary>
        <DataTable table={{
          columns: [...result.input_names, "Full response", "Reduced response", "Full − reduced"],
          rows: result.rows.map((row) => [...row.inputs, row.full, row.reduced, row.residual]),
          row_count: result.rows.length,
          truncated: false,
        }} />
      </details>
      <details>
        <summary>Fixed input values</summary>
        <DataTable table={{
          columns: ["Input", "Fixed value in reduced model"],
          rows: result.fixed_inputs.map(({ name, value }) => [name, value]),
          row_count: result.fixed_inputs.length,
          truncated: false,
        }} />
      </details>
    </div>
  );
}

export function ReductionComparison({ full, reduced }: { full: ModelVersion; reduced: ModelVersion }) {
  const cache = useQueryClient();
  const [output, setOutput] = useState(0);
  const [design, setDesign] = useState<"sample" | "csv">("sample");
  const [size, setSize] = useState(128);
  const [seed, setSeed] = useState(42);
  const [csv, setCsv] = useState("");
  const [fileError, setFileError] = useState<string>();
  const [tolerance, setTolerance] = useState("");
  const [threshold, setThreshold] = useState("");
  const [eventOperator, setEventOperator] = useState<ThresholdOperator>(">");
  const [selectedId, setSelectedId] = useState<string>();
  const historyKey = ["reduction-comparisons", reduced.id];
  const history = useQuery({ queryKey: historyKey, queryFn: () => api.listReductionComparisons(reduced.id) });
  const comparisons = history.data?.comparisons ?? [];
  const chosen = selectedId ?? comparisons[0]?.id;
  const evidence = useQuery({
    queryKey: ["reduction-comparison", chosen],
    queryFn: () => api.getReductionComparison(chosen!),
    enabled: Boolean(chosen),
    staleTime: Infinity,
  });
  const csvHeader = full.metadata.inputs.map(({ name }) => `"${name.replaceAll('"', '""')}"`).join(",");
  const namesCanMap = new Set(full.metadata.inputs.map(({ name }) => name)).size === full.metadata.input_dimension;
  const pointsValid = design === "sample"
    ? Number.isInteger(size) && size >= 1 && size <= MAX_COMPARISON_POINTS && Number.isInteger(seed) && seed >= 0 && seed <= 2_147_483_647
    : namesCanMap && Boolean(csv.trim()) && csv.length <= MAX_COMPARISON_CSV_BYTES && !fileError;
  const eventValid = !threshold || Number.isFinite(Number(threshold));
  const toleranceValid = !tolerance || (Number.isFinite(Number(tolerance)) && Number(tolerance) >= 0);
  const pending = useMutation({
    mutationFn: () => api.compareReduction(reduced.id, {
      output_index: output,
      design: design === "sample" ? { kind: "sample", size, seed } : { kind: "csv", csv },
      absolute_tolerance: tolerance ? Number(tolerance) : null,
      event: threshold ? { operator: eventOperator, threshold: Number(threshold) } : null,
    }),
    onSuccess: ({ comparison }) => {
      const { result, ...lineage } = comparison;
      const summary: ComparisonSummary = {
        ...lineage,
        outputName: result.output_name,
        points: result.rows.length,
        rmse: result.metrics.rmse,
        outsideTolerance: result.tolerance?.outside ?? null,
        eventDisagreements: result.event?.disagreed_count ?? null,
      };
      cache.setQueryData(["reduction-comparison", comparison.id], { comparison });
      cache.setQueryData<{ comparisons: ComparisonSummary[] }>(historyKey, (current) => ({
        comparisons: [summary, ...(current?.comparisons ?? []).filter(({ id }) => id !== comparison.id)],
      }));
      setSelectedId(comparison.id);
      void cache.invalidateQueries({ queryKey: historyKey });
      void cache.invalidateQueries({ queryKey: ["model-evidence", reduced.projectId] });
    },
  });
  const readCsv = async (file?: File) => {
    if (!file) return;
    if (file.size > MAX_COMPARISON_CSV_BYTES) {
      setFileError("Choose a CSV of 850 KB or less.");
      return;
    }
    try {
      setCsv(await file.text());
      setFileError(undefined);
    } catch {
      setFileError("The file could not be read. Try pasting the operating points.");
    }
  };

  return (
    <section className="reduction-comparison" aria-label="Full and reduced model comparison">
      <div className="section-copy">
        <h3>Compare full and reduced models</h3>
        <p><strong>{full.displayName} v{full.version}</strong> and <strong>{reduced.displayName} v{reduced.version}</strong></p>
        <p>The full model receives every input in each row. The reduced model uses that row’s retained inputs and the saved fixed values.</p>
      </div>
      <form onSubmit={(event) => {
        event.preventDefault();
        if (pointsValid && eventValid && toleranceValid && !pending.isPending) pending.mutate();
      }}>
        <fieldset className="comparison-form" disabled={pending.isPending}>
          <legend className="sr-only">Comparison settings</legend>
          <div className="comparison-fields">
            <label><span>Response to compare</span><select value={output} onChange={(event) => setOutput(Number(event.target.value))}>
              {full.metadata.outputs.map(({ index, name }) => <option key={index} value={index}>{name}</option>)}
            </select></label>
            <label><span>Operating points</span><select value={design} onChange={(event) => setDesign(event.target.value === "csv" ? "csv" : "sample")}>
              <option value="sample">Sample the full input distribution</option>
              <option value="csv" disabled={!namesCanMap}>Provide CSV operating points</option>
            </select></label>
            {design === "sample" && <>
              <label><span>Number of paired points</span><input type="number" min={1} max={MAX_COMPARISON_POINTS} value={Number.isFinite(size) ? size : ""} onChange={(event) => setSize(event.target.valueAsNumber)} /></label>
              <label><span>Sampling seed</span><input type="number" min={0} max={2_147_483_647} value={Number.isFinite(seed) ? seed : ""} onChange={(event) => setSeed(event.target.valueAsNumber)} /></label>
            </>}
          </div>
          {design === "csv" && <div className="calibration-data-entry">
            <label><span>Full-model operating-point CSV</span><textarea rows={4} value={csv} onChange={(event) => { setCsv(event.target.value); setFileError(undefined); }} /></label>
            <div className="calibration-upload">
              <label className="button secondary"><FileUp /> Upload CSV<input aria-label="Upload operating points CSV" type="file" accept=".csv,text/csv" onChange={(event) => void readCsv(event.target.files?.[0])} /></label>
              <small>Up to {MAX_COMPARISON_POINTS} points. Include every full-model input. Column order may vary.</small>
            </div>
            <details><summary>Expected CSV columns</summary><code className="comparison-csv-header">{csvHeader}</code></details>
            {fileError && <p className="inline-error" role="alert">{fileError}</p>}
          </div>}
          <div className="comparison-fields">
            <label><span>Absolute error tolerance <small>optional</small></span><input type="number" min={0} step="any" value={tolerance} onChange={(event) => setTolerance(event.target.value)} /></label>
            <label><span>Event operator</span><select value={eventOperator} onChange={(event) => setEventOperator(event.target.value as ThresholdOperator)}>
              <option value=">">Greater than</option><option value=">=">At or above</option>
              <option value="<">Less than</option><option value="<=">At or below</option>
            </select></label>
            <label><span>Event threshold <small>optional</small></span><input type="number" step="any" value={threshold} onChange={(event) => setThreshold(event.target.value)} /></label>
          </div>
          <p className="muted-copy">Use the response’s units for the tolerance and event threshold. Event agreement describes these paired points.</p>
          <button className="button primary" type="submit" disabled={!pointsValid || !eventValid || !toleranceValid || pending.isPending}>
            <GitCompareArrows /> {pending.isPending ? "Evaluating both model versions…" : "Compare and save evidence"}
          </button>
        </fieldset>
        {pending.isPending && <p className="muted-copy" role="status">OpenTURNS is evaluating the paired points.</p>}
        {pending.isError && <p className="inline-error" role="alert">{pending.error.message}</p>}
      </form>
      {comparisons.length > 0 && <label className="comparison-history"><span>Saved comparisons</span><select value={chosen} onChange={(event) => setSelectedId(event.target.value)}>
        {comparisons.map((item) => <option key={item.id} value={item.id}>{item.outputName} · {item.points} points · RMSE {formatValue(item.rmse)} · {new Date(item.createdAt).toLocaleString()}</option>)}
      </select></label>}
      {evidence.data && <ComparisonEvidence key={evidence.data.comparison.id} comparison={evidence.data.comparison} />}
      {chosen && evidence.isPending && <p role="status">Loading paired evidence…</p>}
      {(history.isError || evidence.isError) && <div className="inline-error" role="alert">
        Saved comparisons could not be loaded. <button type="button" className="button secondary small" onClick={() => void (history.isError ? history.refetch() : evidence.refetch())}>Retry</button>
      </div>}
    </section>
  );
}
