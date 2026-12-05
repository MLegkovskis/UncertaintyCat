import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { AnalysisResult, CalibrationValidation, ModelMetadata, ModelVersion } from "@uncertaintycat/contracts";
import type { EChartsOption } from "echarts";
import { ArrowRight, Download, FileUp } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { api } from "../api";
import { MAX_CALIBRATION_CSV_BYTES, MAX_CALIBRATION_ROWS, parseCalibrationCsv } from "../calibration";
import { EChart } from "./EChart";
import { DataTable, formatValue } from "./ResultView";
import { parityDomain } from "./analysisVisuals";

function HoldoutResults({ model, evidence }: { model: ModelVersion; evidence: CalibrationValidation }) {
  const { rows, starting, fitted, input_names: inputNames, output_name: output } = evidence;
  const option = useMemo<EChartsOption>(() => {
    const points = rows.map(({ observed, fitted_prediction }) => [observed, fitted_prediction] as const);
    const [min, max] = parityDomain(points) ?? [0, 1];
    return {
      grid: { containLabel: true, left: 12, right: 20, top: 18, bottom: 35 },
      tooltip: { trigger: "item", confine: true },
      xAxis: { type: "value", name: "Observed", nameLocation: "middle", nameGap: 28, min, max },
      yAxis: { type: "value", name: "Predicted", nameLocation: "middle", nameGap: 34, min, max },
      series: [
        { name: "Perfect agreement", type: "line", data: [[min, min], [max, max]], symbol: "none", silent: true, lineStyle: { type: "dashed", color: "#8595a7" } },
        { name: "Held-out prediction", type: "scatter", data: points.map((point) => [...point]), symbolSize: 9, itemStyle: { color: "#16a394" } },
      ],
    };
  }, [rows]);
  const workspace = `/studies/${model.projectId}/workspace?sourceModel=${model.id}`;
  const reliability = model.assessment?.recommendations.find((item) => item.capability === "reliability");
  return (
    <div className="holdout-results">
      <div className="section-copy">
        <h3>{model.displayName} · v{model.version}</h3>
        <p>{rows.length} held-out {rows.length === 1 ? "observation" : "observations"} for <strong>{output}</strong>. The saved model reproduced all {evidence.reproduced_fit_rows} fitted predictions before validation.</p>
      </div>
      <div className="calibration-run-controls">
        <div><span>Holdout RMSE at starting values</span><strong>{formatValue(starting.rmse)}</strong></div>
        <div><span>Holdout RMSE after fitting</span><strong>{formatValue(fitted.rmse)}</strong></div>
        <div><span>Holdout mean absolute error</span><strong>{formatValue(fitted.mae)}</strong></div>
        <div><span>Mean residual (observed − predicted)</span><strong>{formatValue(fitted.mean_residual)}</strong></div>
      </div>
      <figure className="holdout-chart">
        <EChart option={option} ariaLabel={`Held-out observed versus fitted predictions for ${output}`} height={270} />
        <figcaption>Points closer to the dashed line agree more closely with the observations.</figcaption>
      </figure>
      <p className="method-caveat">
        {evidence.rows_outside_fit_ranges} of {rows.length} rows fall outside at least one fitted input range.
        {evidence.rows_at_fit_inputs > 0 && ` ${evidence.rows_at_fit_inputs} share operating inputs with fit rows and have different observed outputs.`}
        {" "}Review the errors against your study’s tolerances before using the model.
      </p>
      <details>
        <summary>Held-out observations and predictions</summary>
        <DataTable table={{
          columns: [...inputNames, `Observed ${output}`, "Starting prediction", "Fitted prediction"],
          rows: rows.map((row) => [...row.inputs, row.observed, row.starting_prediction, row.fitted_prediction]),
          row_count: rows.length,
          truncated: false,
        }} />
      </details>
      <div className="holdout-actions">
        <Link className="button primary" to={workspace}>Run propagation <ArrowRight /></Link>
        {reliability?.status !== "incompatible" &&
          <Link className="button secondary" to={`${workspace}&analysis=reliability`}>Run reliability <ArrowRight /></Link>}
        <a className="button secondary" href={`/api/v1/model-versions/${model.id}/calibration-validation`} download="calibration-validation.json">
          <Download /> Validation JSON
        </a>
      </div>
      {reliability?.status === "incompatible" && <p className="method-caveat">{reliability.compatibility_warnings[0]}</p>}
    </div>
  );
}

export function CalibrationHandoff({
  model, modelDisplayName, result, runId, taskId, projectId,
}: {
  model: ModelMetadata;
  modelDisplayName: string;
  result: AnalysisResult;
  runId: string;
  taskId: string;
  projectId: string;
}) {
  const cache = useQueryClient();
  const [displayName, setDisplayName] = useState(`${modelDisplayName.slice(0, 110)} fitted`);
  const [csv, setCsv] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [newValidation, setNewValidation] = useState(false);
  const [selectedId, setSelectedId] = useState("");
  const [fileError, setFileError] = useState<string>();
  const fitRows = result.payload.tables.calibrated_parameters?.rows ?? [];
  const inputNames = useMemo(() => {
    const fixedNames = new Set(fitRows.map(([name]) => String(name)));
    return model.inputs.map((input) => input.name).filter((name) => !fixedNames.has(name));
  }, [fitRows, model.inputs]);
  const output = result.payload.facts.output;
  const savedModels = useQuery({ queryKey: ["models", projectId], queryFn: () => api.listModels(projectId) });
  const versions = savedModels.data?.modelVersions.filter((item) => item.derivation?.calibrationTaskId === taskId) ?? [];
  const saved = versions.find((item) => item.id === selectedId) ?? versions[0];
  const validation = useQuery({
    queryKey: ["calibration-validation", saved?.id],
    queryFn: () => api.getCalibrationValidation(saved!.id),
    enabled: Boolean(saved),
  });
  const parsed = useMemo(() => {
    if (!csv.trim() || typeof output !== "string") return {};
    try {
      return { data: parseCalibrationCsv(csv, inputNames, output) };
    } catch (error) {
      return { error: error instanceof Error ? error.message : "The held-out CSV could not be read." };
    }
  }, [csv, inputNames, output]);
  const save = useMutation({
    mutationFn: () => {
      if (!parsed.data || typeof output !== "string" || !confirmed)
        throw new Error("Provide a held-out CSV and confirm the operating input law.");
      return api.createCalibratedModel(runId, taskId, {
        displayName,
        heldOut: { input_names: parsed.data.inputNames, output_name: output, inputs: parsed.data.inputs, outputs: parsed.data.outputs },
        confirmed: true,
      });
    },
    onSuccess: ({ modelVersion, validation: evidence }) => {
      cache.setQueryData(["calibration-validation", modelVersion.id], { validation: evidence });
      cache.setQueryData<{ modelVersions: ModelVersion[] }>(["models", projectId], (current) => ({
        modelVersions: [modelVersion, ...(current?.modelVersions ?? []).filter((item) => item.id !== modelVersion.id)],
      }));
      void cache.invalidateQueries({ queryKey: ["models", projectId] });
      void cache.invalidateQueries({ queryKey: ["model-evidence", projectId] });
      setSelectedId(modelVersion.id);
      setNewValidation(false);
      setCsv("");
      setConfirmed(false);
    },
  });
  const readFile = async (file?: File) => {
    if (!file) return;
    setFileError(undefined);
    if (file.size > MAX_CALIBRATION_CSV_BYTES) {
      setFileError("Held-out CSV files are limited to 250 KB.");
      return;
    }
    try {
      setCsv(await file.text());
      save.reset();
    } catch {
      setFileError("The file could not be read. Try pasting the observations.");
    }
  };

  if (!fitRows.length || typeof output !== "string" || result.plugin_version !== "1.0.0")
    return null;
  return (
    <section className="calibration-workbench calibration-handoff" aria-label="Fitted model and held-out validation">
      <div className="section-copy">
        <h3>Use this fitted model</h3>
        <p>Assess predictions on separate observations, then use the saved model in a new analysis.</p>
      </div>
      {inputNames.length === 0 ? <p className="method-caveat">All inputs were fitted as constants. Propagation and reliability require at least one uncertain operating input.</p> : <>
        {versions.length > 1 && <label>
          <span>Saved fitted model</span>
          <select value={saved?.id} onChange={(event) => setSelectedId(event.target.value)}>
            {versions.map((item) => <option key={item.id} value={item.id}>{item.displayName} · v{item.version}</option>)}
          </select>
        </label>}
        {saved && validation.data && <HoldoutResults key={saved.id} model={saved} evidence={validation.data.validation} />}
        {saved && validation.isPending && <p role="status">Loading saved holdout evidence…</p>}
        {validation.isError && <p role="alert">The saved validation could not be loaded. <button className="button secondary small" onClick={() => void validation.refetch()}>Retry</button></p>}
        {savedModels.isPending && <p role="status">Checking for saved fitted models…</p>}
        {saved && !newValidation &&
          <button className="button secondary" onClick={() => setNewValidation(true)}>Validate another holdout</button>}
        {(!savedModels.isPending && (!saved || newValidation)) && (
          <form className="holdout-form" onSubmit={(event) => { event.preventDefault(); save.mutate(); }}>
            <div className="calibration-observation-heading">
              <div><strong>Fixed fitted parameters</strong><p>{fitRows.map(([name, , value]) => `${name} = ${formatValue(value)}`).join(" · ")}</p></div>
              <label><span>Fitted model name</span><input maxLength={120} value={displayName} onChange={(event) => setDisplayName(event.target.value)} required disabled={save.isPending} /></label>
            </div>
            <div className="calibration-data-entry">
              <label><span>Held-out observation CSV</span>
                <textarea rows={5} value={csv} disabled={save.isPending} onChange={(event) => { setCsv(event.target.value); setFileError(undefined); save.reset(); }}
                  placeholder={`${[...inputNames, output].join(",")}\n…`} />
              </label>
              <div className="calibration-upload">
                <label className="button secondary"><FileUp /> Upload CSV<input aria-label="Upload held-out CSV" type="file" accept=".csv,text/csv" disabled={save.isPending} onChange={(event) => void readFile(event.target.files?.[0])} /></label>
                <small>{parsed.data ? `${parsed.data.outputs.length} held-out observations` : `Up to ${MAX_CALIBRATION_ROWS} rows. Use columns ${[...inputNames, output].join(", ")}.`}</small>
              </div>
            </div>
            <label className="confirmation-check">
              <input type="checkbox" checked={confirmed} disabled={save.isPending} onChange={(event) => setConfirmed(event.target.checked)} />
              <span>These observations were reserved for validation. Keep the parent model’s marginal law for {inputNames.join(", ")} with the fitted parameters fixed.</span>
            </label>
            <p className="method-caveat">The derived model predicts {output}. Later runs propagate operating-input uncertainty only. Fitted-parameter uncertainty and measurement noise are excluded.</p>
            {(fileError || parsed.error || save.error) && <p role="alert" className="inline-error">{fileError ?? parsed.error ?? save.error?.message}</p>}
            <div className="holdout-actions">
              <button className="button primary" type="submit" disabled={!parsed.data || !confirmed || !displayName.trim() || save.isPending}>
                {save.isPending ? "Checking predictions and saving…" : "Validate and save fitted model"} <ArrowRight />
              </button>
              {newValidation && <button className="button secondary" type="button" disabled={save.isPending} onClick={() => setNewValidation(false)}>Cancel</button>}
            </div>
          </form>
        )}
      </>}
    </section>
  );
}
