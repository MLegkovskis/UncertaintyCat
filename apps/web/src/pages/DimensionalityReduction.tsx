import { useMutation, useQuery } from "@tanstack/react-query";
import { designConfigurationError, morrisBudget } from "@uncertaintycat/contracts";
import { ArrowRight, Play, ScanSearch } from "lucide-react";
import { useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";

import { api } from "../api";
import { ProjectNav } from "../components/ProjectNav";
import { StudioModelPicker } from "../components/StudioModelPicker";

export function DimensionalityReduction() {
  const navigate = useNavigate();
  const { projectId = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const modelId = searchParams.get("modelId") ?? "";
  const setModelId = (id: string) => setSearchParams((current) => {
    const next = new URLSearchParams(current);
    next.set("modelId", id);
    return next;
  });
  const [requestedTrajectories, setRequestedTrajectories] = useState<number>();
  const [levels, setLevels] = useState(6);
  const [reviewThreshold, setReviewThreshold] = useState(5);
  const [outputTarget, setOutputTarget] = useState(0);
  const [error, setError] = useState<string>();
  const modelsQuery = useQuery({ queryKey: ["models", projectId], queryFn: () => api.listModels(projectId), enabled: Boolean(projectId) });
  const projectsQuery = useQuery({ queryKey: ["projects"], queryFn: api.listProjects });
  const model = modelsQuery.data?.modelVersions.find((item) => item.id === modelId);
  const project = projectsQuery.data?.projects.find((item) => item.id === projectId);
  const recommendation = model?.assessment?.recommendations.find((item) => item.capability === "morris");
  const incompatibility = recommendation?.status === "incompatible"
    ? recommendation.compatibility_warnings.join(" ") || "Morris screening is incompatible with this model."
    : model?.assessment?.profile.dependent_inputs || model?.metadata.dependent_inputs
      ? "Morris probability-space trajectories require independent inputs."
      : undefined;
  const dimension = model?.metadata.input_dimension ?? 1;
  const budget = morrisBudget(dimension, levels, requestedTrajectories);
  const config = { trajectories: budget.trajectories, levels, candidate_threshold_fraction: reviewThreshold / 100 };
  const configurationError = designConfigurationError("morris", config, dimension);
  const selectedOutput = model?.metadata.outputs.some((output) => output.index === outputTarget) ? outputTarget : 0;
  const run = useMutation({
    mutationFn: () => {
      if (!model || incompatibility || configurationError) throw new Error(incompatibility ?? configurationError ?? "Choose a saved model.");
      return api.createRun({
        modelVersionId: modelId,
        analyses: [{
          analysisKey: "morris",
          config,
          outputTargets: [selectedOutput],
        }],
        seed: 42,
        accuracyProfile: "standard",
        idempotencyKey: crypto.randomUUID(),
      });
    },
    onSuccess: ({ run: created }) => navigate(`/runs/${created.id}`),
    onError: (caught) => setError(caught instanceof Error ? caught.message : "Morris screening could not be started."),
  });

  return (
    <div className="page scientific-studio-page">
      <ProjectNav projectId={projectId} projectName={project?.name} />
      <div className="page-heading split">
        <div>
          <span className="section-kicker">Dimensionality Reduction Studio</span>
          <h1>Screen inputs before expensive analysis.</h1>
          <p>Use Morris elementary effects to compare input influence with a small design. Effect dispersion can flag nonlinear behaviour or interactions for further study.</p>
        </div>
        <a className="button secondary" href="https://openturns.github.io/otmorris/master/user_manual/_generated/otmorris.Morris.html" target="_blank" rel="noreferrer">OTMorris method <ArrowRight /></a>
      </div>
      <div className="scientific-method-note"><ScanSearch /><div><strong>When to screen</strong><p>Screening is suggested for models with 15–128 independent inputs. Smaller models can also use it to compare effects before a larger study.</p></div></div>
      <StudioModelPicker projectId={projectId} modelId={modelId} onModelChange={setModelId} returnTo="dimension-reduction" />
      {model && (
        <section className="method-workbench">
          <div className="section-copy"><span className="section-kicker">Selected model</span><h2>{model.displayName}</h2><p>{model.metadata.input_dimension} inputs · projected {Math.round(model.assessment?.profile.projected_1000_evaluation_runtime_ms ?? 0).toLocaleString()} ms per 1,000 direct evaluations.</p></div>
          <div className="method-controls">
            <label><span>Trajectories</span><input type="number" min="4" max={Number.isFinite(budget.maximum) ? budget.maximum : undefined} aria-describedby="morris-budget-help" value={Number.isFinite(budget.trajectories) ? budget.trajectories : ""} onChange={(event) => setRequestedTrajectories(event.target.valueAsNumber)} /></label>
            <label><span>Grid levels</span><input type="number" min="4" max="50" step="1" aria-describedby="morris-grid-help" value={Number.isFinite(levels) ? levels : ""} onChange={(event) => setLevels(event.target.valueAsNumber)} /></label>
            <label><span>Review below (%)</span><input type="number" min="0" max="100" step="0.1" aria-describedby="morris-threshold-help" value={Number.isFinite(reviewThreshold) ? reviewThreshold : ""} onChange={(event) => setReviewThreshold(event.target.valueAsNumber)} /></label>
            {!configurationError && <div><span>Model evaluations</span><strong>{budget.evaluations.toLocaleString()}</strong></div>}
          </div>
          <p id="morris-budget-help" className="muted-copy">Each trajectory evaluates the selected response at its starting point and once per input. {Number.isFinite(budget.maximum) && `This model and grid allow up to ${budget.maximum} trajectories.`}</p>
          <p id="morris-grid-help" className="muted-copy">Grid levels divide each input's probability range for the elementary-effect steps. Start with six levels and compare rankings across budgets when screening guides a decision.</p>
          <p id="morris-threshold-help" className="muted-copy">The review cutoff is a percentage of the largest mean absolute effect. Inputs below it are suggested for review and any fixed values require confirmation.</p>
          {model.metadata.output_dimension > 1 && <label><span>Screened model output</span><select value={selectedOutput} onChange={(event) => setOutputTarget(Number(event.target.value))}>{model.metadata.outputs.map((output) => <option key={output.index} value={output.index}>{output.name}</option>)}</select></label>}
          {(incompatibility || configurationError) && <p className="inline-error" role="alert">{incompatibility ?? configurationError}</p>}
          <p className="method-caveat">{dimension === 1 ? "The screen reports the sole input effect. A derived reduction needs at least two original inputs." : "Review the effects and confirm each fixed value before creating a reduced model. Compare the reduced model with the full model in the operating range you care about."}</p>
          <button className="button primary" disabled={run.isPending || Boolean(incompatibility || configurationError)} onClick={() => run.mutate()}><Play /> {run.isPending ? "Queuing screening…" : "Run Morris screening"}</button>
        </section>
      )}
      {error && <div className="error-banner" role="alert">{error}</div>}
    </div>
  );
}
