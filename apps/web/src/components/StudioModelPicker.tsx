import { useQuery } from "@tanstack/react-query";
import type { ExampleCatalogEntry } from "@uncertaintycat/contracts";
import { ArrowRight, Braces } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { api } from "../api";
import { EmptyState } from "./Status";

export function StudioModelPicker({
  projectId,
  modelId,
  onModelChange,
  returnTo,
}: {
  projectId: string;
  modelId: string;
  onModelChange: (id: string) => void;
  returnTo: "calibration" | "dimension-reduction" | "surrogates";
}) {
  const projectsQuery = useQuery({ queryKey: ["projects"], queryFn: api.listProjects });
  const examplesQuery = useQuery({ queryKey: ["examples"], queryFn: api.examples });
  const project = projectsQuery.data?.projects.find((item) => item.id === projectId);
  const modelsQuery = useQuery({
    queryKey: ["models", projectId],
    queryFn: () => api.listModels(projectId),
    enabled: Boolean(projectId),
  });
  const models = modelsQuery.data?.modelVersions ?? [];
  const [search, setSearch] = useState("");
  const referencePriority = (example: ExampleCatalogEntry) => {
    if (returnTo === "dimension-reduction") return example.inputDimension >= 15 ? 0 : 1;
    if (returnTo === "calibration") return example.id === "calibration_exponential" ? 0 : 1;
    return 0;
  };
  const references = (examplesQuery.data?.examples ?? [])
    .filter((example) => `${example.title} ${example.domain}`.toLowerCase().includes(search.trim().toLowerCase()))
    .sort((first, second) => referencePriority(first) - referencePriority(second));


  useEffect(() => {
    if (models.length && !modelId) {
      onModelChange(models[0]!.id);
    }
  }, [modelId, models, onModelChange]);

  return (
    <section className="studio-model-picker">
      <div className="picker-fields">
        <div className="fixed-project-field"><span>Project</span><strong>{project?.name ?? "Loading project…"}</strong></div>
        <label><span>Saved model</span><select value={modelId} onChange={(event) => onModelChange(event.target.value)} disabled={!models.length}>{!models.some((model) => model.id === modelId) && <option value={modelId}>Choose a saved model…</option>}{models.map((model) => <option key={model.id} value={model.id}>{model.displayName}</option>)}</select></label>
      </div>
      {modelsQuery.isError && <div className="inline-error" role="alert">Saved models could not be loaded. <button className="button secondary" onClick={() => void modelsQuery.refetch()}>Retry models</button></div>}
      {!modelsQuery.isLoading && !modelsQuery.isFetching && !modelsQuery.isError && modelId && !models.some((model) => model.id === modelId) && <div className="inline-error" role="alert">The requested saved model is not available in this project. Choose a saved model explicitly to continue.</div>}
      {!modelsQuery.isLoading && !modelsQuery.isError && !models.length && (
        <EmptyState title="No validated model in this project" body="Select a reference below, or add your own model in Model & analyses." />
      )}
      <details className="studio-example-shortcuts">
        <summary>Start from a reference model</summary>
        <label className="studio-reference-search">Search reference models
          <input value={search} onChange={(event) => setSearch(event.target.value)} />
        </label>
        <div>
          {references.map((example) => (
            <Link key={example.id} to={`/studies/${projectId}/workspace?example=${example.id}&next=${returnTo}`}>
              <Braces /><span><strong>{example.title}</strong><small>{example.domain} · {example.inputDimension} inputs</small></span><ArrowRight />
            </Link>
          ))}
        </div>
        {!references.length && !examplesQuery.isPending && <p role="status">No matching models.</p>}
      </details>
    </section>
  );
}
