import { useQuery } from "@tanstack/react-query";
import { morrisReductionSchema, type ModelVersion, type ProjectModelEvidence } from "@uncertaintycat/contracts";
import { ArrowRight, Braces, GitCompareArrows, ListFilter, Target, Waves } from "lucide-react";
import { lazy, Suspense, useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api } from "../api";
import { formatValue } from "./ResultView";

const ReductionComparison = lazy(() => import("./ReductionComparison").then(({ ReductionComparison }) => ({ default: ReductionComparison })));

function SurrogateRow({
  model, surrogate,
}: {
  model: ModelVersion;
  surrogate: ProjectModelEvidence["surrogates"][number];
}) {
  const label = surrogate.method.toUpperCase();
  const response = model.metadata.outputs.find((output) => output.index === surrogate.outputIndex)?.name;
  const studio = `/studies/${model.projectId}/surrogates?modelId=${model.id}&surrogateId=${surrogate.id}`;
  return (
    <article className="project-model-row surrogate-model-row" aria-label={`${label} surrogate of ${model.displayName} v${model.version}`}>
      <div className="project-model-name">
        <Waves aria-hidden="true" />
        <div>
          <span className="project-model-kind">Surrogate</span>
          <h3>{label}{response ? ` · ${response}` : ""}</h3>
          <p>Source {model.displayName} v{model.version} · {surrogate.status === "validated" ? "candidate" : surrogate.status}</p>
        </div>
      </div>
      <div className="project-model-validation">
        {surrogate.score !== null
          ? <p>Holdout {surrogate.method === "pce" ? "Q²" : "R²"} <strong>{formatValue(surrogate.score)}</strong> · normalized RMSE {formatValue(surrogate.normalizedRmse)}</p>
          : <p>Awaiting holdout evidence</p>}
        {surrogate.overrideReason && <p>Promotion override · {surrogate.overrideReason}</p>}
        <Link to={studio}>Inspect surrogate evidence</Link>
      </div>
      {surrogate.status === "promoted" && (
        <Link className="button secondary small" to={`/studies/${model.projectId}/workspace?sourceModel=${model.id}&surrogate=${surrogate.id}`}>
          Analyse surrogate <ArrowRight />
        </Link>
      )}
    </article>
  );
}

export function ProjectModels({ projectId, models }: { projectId: string; models: ModelVersion[] }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const compareId = searchParams.get("compare");
  const comparisonPanel = useRef<HTMLDivElement>(null);
  const query = useQuery({
    queryKey: ["model-evidence", projectId],
    queryFn: () => api.getProjectModelEvidence(projectId),
  });
  const evidence = query.data?.evidence;
  const byId = new Map(models.map((model) => [model.id, model]));
  const paired = new Map(evidence?.reductions.map((item) => [item.reducedModelVersionId, item]));
  const calibrated = new Map(evidence?.calibrations.map((item) => [item.modelVersionId, item]));
  const surrogates = new Map<string, ProjectModelEvidence["surrogates"]>();
  for (const item of evidence?.surrogates ?? []) {
    const source = surrogates.get(item.sourceModelVersionId) ?? [];
    source.push(item);
    surrogates.set(item.sourceModelVersionId, source);
  }
  const pendingEvidence = query.isPending || query.isError;
  useEffect(() => {
    comparisonPanel.current?.scrollIntoView({ block: "start", behavior: "instant" });
  }, [compareId]);

  function selectComparison(id: string | null) {
    const next = new URLSearchParams(searchParams);
    if (id) next.set("compare", id);
    else next.delete("compare");
    setSearchParams(next, { preventScrollReset: true });
  }

  return (
    <section className="activity-section compact-activity project-model-section" id="project-models" aria-labelledby="project-models-title">
      <div className="section-copy">
        <h2 id="project-models-title">Model versions and evidence</h2>
        <p>Review each model’s source version, validation and next analysis.</p>
      </div>
      {query.isPending && <p role="status">Loading model evidence…</p>}
      {query.isError && <div className="inline-error" role="alert">Model evidence could not be loaded. <button className="button secondary small" onClick={() => void query.refetch()}>Retry evidence</button></div>}
      {compareId && !models.some((model) => model.id === compareId && morrisReductionSchema.safeParse(model.derivation).success) &&
        <p role="alert" className="inline-error">The requested reduced model is unavailable in this project.</p>}
      <div className="project-model-list">
        {[...models].reverse().map((model) => {
          const parsed = morrisReductionSchema.safeParse(model.derivation);
          const reduction = parsed.success ? parsed.data : undefined;
          const calibration = calibrated.get(model.id);
          const isCalibrated = model.derivation?.type === "calibration_fixed_parameters";
          const parent = model.parentVersionId ? byId.get(model.parentVersionId) : undefined;
          const latest = paired.get(model.id);
          const expanded = compareId === model.id && Boolean(reduction && parent);
          const kind = reduction ? "Reduced" : isCalibrated ? "Calibrated" : parent ? "Revised version" :
            model.derivation?.type === "project_model_handoff" ? "Project copy" : "Original";
          const Icon = reduction ? ListFilter : isCalibrated ? Target : Braces;
          const inputs = model.metadata.input_dimension;
          const pilot = model.assessment?.profile.pilot_sample_size ?? model.metadata.validation_sample_size;
          return (
            <div className="project-model-family" key={model.id}>
              <article className="project-model-row" id={`model-${model.id}`} aria-label={`${kind} model ${model.displayName} v${model.version}`}>
                <div className="project-model-name">
                  <Icon aria-hidden="true" />
                  <div>
                    <span className="project-model-kind">{kind} · v{model.version}</span>
                    <h3>{model.displayName}</h3>
                    <p>{inputs} {inputs === 1 ? "input" : "inputs"} · {model.metadata.output_dimension} {model.metadata.output_dimension === 1 ? "output" : "outputs"}</p>
                    {parent && <p>From <a href={`#model-${parent.id}`}>{parent.displayName} v{parent.version}</a></p>}
                  </div>
                </div>
                <div className="project-model-validation">
                  {reduction ? <>
                    <p>{reduction.fixedVariables.length} fixed {reduction.fixedVariables.length === 1 ? "input" : "inputs"} · <Link to={`/reports/${reduction.morrisRunId}`}>Morris screening</Link></p>
                    {latest
                      ? <p><strong>{latest.points} paired points</strong> · RMSE {formatValue(latest.rmse)} for {latest.outputName}</p>
                      : !pendingEvidence && <p>Paired comparison pending</p>}
                    {latest?.outsideTolerance != null && <p>{latest.outsideTolerance} outside tolerance</p>}
                    {latest?.eventDisagreements != null && <p>{latest.eventDisagreements} event disagreements</p>}
                  </> : calibration ? <>
                    <p><strong>{calibration.points} held-out points</strong> · RMSE {formatValue(calibration.rmse)}</p>
                    <Link to={`/reports/${calibration.runId}`}>Calibration and holdout</Link>
                  </> : <p>{pilot ? `Finite responses on ${pilot} pilot points` : "Saved model evidence"} · OpenTURNS {model.metadata.openturns_version}</p>}
                </div>
                <div className="project-model-actions">
                  {reduction && parent && (
                    <button type="button" className="button secondary small" aria-expanded={expanded}
                      aria-controls={expanded ? "project-model-comparison" : undefined}
                      onClick={() => selectComparison(expanded ? null : model.id)}>
                      <GitCompareArrows /> {expanded ? "Close comparison" : latest ? "Review or compare" : "Compare with parent"}
                    </button>
                  )}
                  <Link className="button secondary small" to={`/studies/${projectId}/workspace?sourceModel=${model.id}`}>Open model <ArrowRight /></Link>
                </div>
              </article>
              {expanded && parent && <div id="project-model-comparison" ref={comparisonPanel}>
                <Suspense fallback={<p role="status">Loading comparison controls…</p>}>
                  <ReductionComparison key={model.id} full={parent} reduced={model} />
                </Suspense>
              </div>}
              {surrogates.get(model.id)?.map((item) => <SurrogateRow key={item.id} model={model} surrogate={item} />)}
            </div>
          );
        })}
        {evidence?.empiricalSurrogates.map((item) => (
          <article className="project-model-row" key={item.id}>
            <div className="project-model-name">
              <Waves aria-hidden="true" />
              <div><span className="project-model-kind">Surrogate · empirical data</span><h3>GPR · {item.outputName}</h3><p>Dataset {item.datasetName}</p></div>
            </div>
            <div className="project-model-validation">
              <p>{item.points} held-out observations · R² <strong>{formatValue(item.score)}</strong> · normalized RMSE {formatValue(item.normalizedRmse)}</p>
              <Link to={`/studies/${projectId}/surrogates?source=data&datasetId=${item.datasetId}&surrogateId=${item.id}`}>Inspect surrogate evidence</Link>
            </div>
          </article>
        ))}
        {models.length === 0 && !pendingEvidence && !evidence?.empiricalSurrogates.length &&
          <p className="muted-copy">Save a model or fit a data-driven surrogate to see its evidence here.</p>}
      </div>
    </section>
  );
}
