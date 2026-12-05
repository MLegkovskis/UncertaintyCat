import { python } from "@codemirror/lang-python";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import CodeMirror from "@uiw/react-codemirror";
import {
  experimentConfigurationError,
  QUANTILE_CONFIDENCE_DEFAULTS,
  type ExampleCatalogEntry,
  type ModelVersion,
  type QuantileConfidenceConfig,
} from "@uncertaintycat/contracts";
import {
  ArrowRight,
  ArrowDown,
  ArrowUp,
  Check,
  Code2,
  Gauge,
  Plus,
  Save,
  SlidersHorizontal,
  Trash2,
  Search,
  ScanSearch,
  Waves,
} from "lucide-react";
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Link,
  useNavigate,
  useParams,
  useSearchParams,
} from "react-router-dom";

import { api } from "../api";
import { AnalysisComposer } from "../components/AnalysisComposer";
import { ProjectNav } from "../components/ProjectNav";
import {
  buildSymbolicModel,
  createBuilderVariable,
  distributionDefinition,
  DISTRIBUTION_REGISTRY,
  identityCorrelation,
  validateBuilder,
  type BuilderSpec,
  type BuilderVariable,
} from "../examples";
import { EmptyState } from "../components/Status";
import { useTheme } from "../components/Theme";

type AuthorMode = "source" | "builder";
const ModelMarkdown = lazy(() => import("../components/Markdown").then(
  ({ Markdown }) => ({ default: Markdown }),
));

function quantileFromLink(params: URLSearchParams): QuantileConfidenceConfig | undefined {
  const bound = params.get("bound");
  const config: QuantileConfidenceConfig = {
    ...QUANTILE_CONFIDENCE_DEFAULTS,
    sample_size: null,
    probability: Number(params.get("probability")),
    confidence: Number(params.get("confidence")),
    bound: bound === "lower" || bound === "two_sided" ? bound : "upper",
  };
  return experimentConfigurationError("quantile_confidence", config, 1, 1) ? undefined : config;
}

function GuidedBuilder({
  spec,
  setSpec,
}: {
  spec: BuilderSpec;
  setSpec: (spec: BuilderSpec) => void;
}) {
  const errors = validateBuilder(spec);
  const updateVariables = (variables: BuilderVariable[]) => {
    const old = spec.copula.correlation;
    const previousIndices = variables.map((variable) => spec.variables.findIndex((item) => item.id === variable.id));
    const correlation = identityCorrelation(variables.length).map(
      (row, rowIndex) =>
        row.map((value, columnIndex) => old[previousIndices[rowIndex]!]?.[previousIndices[columnIndex]!] ?? value),
    );
    setSpec({ ...spec, variables, copula: { ...spec.copula, correlation } });
  };
  const reorder = <T,>(items: T[], index: number, direction: -1 | 1) => {
    const target = index + direction;
    if (target < 0 || target >= items.length) return items;
    const copy = [...items];
    [copy[index], copy[target]] = [copy[target]!, copy[index]!];
    return copy;
  };
  return (
    <div className="builder">
      <div className="builder-header">
        <div>
          <h3>Guided model builder</h3>
          <p>
            Define formulas and input distributions that compile into an
            OpenTURNS{" "}
            <a
              href="https://openturns.github.io/openturns/latest/user_manual/_generated/openturns.SymbolicFunction.html"
              target="_blank"
              rel="noreferrer"
            >
              SymbolicFunction
            </a>
            . OpenTURNS evaluates named formulas and can provide analytical
            derivatives for symbolic models.
          </p>
        </div>
        <button
          className="button secondary small"
          onClick={() =>
            updateVariables([
              ...spec.variables,
              createBuilderVariable(spec.variables.length),
            ])
          }
        >
          <Plus /> Add variable
        </button>
      </div>
      <div className="variable-list">
        {spec.variables.map((variable, index) => {
          const distribution = distributionDefinition(variable.distribution);
          return (
            <div className="variable-row expanded" key={variable.id}>
              <div className="reorder-controls">
                <button
                  aria-label={`Move variable ${index + 1} up`}
                  disabled={index === 0}
                  onClick={() =>
                    updateVariables(reorder(spec.variables, index, -1))
                  }
                >
                  <ArrowUp />
                </button>
                <button
                  aria-label={`Move variable ${index + 1} down`}
                  disabled={index === spec.variables.length - 1}
                  onClick={() =>
                    updateVariables(reorder(spec.variables, index, 1))
                  }
                >
                  <ArrowDown />
                </button>
              </div>
              <input
                aria-label={`Variable ${index + 1} name`}
                value={variable.name}
                onChange={(event) =>
                  updateVariables(
                    spec.variables.map((item, itemIndex) =>
                      itemIndex === index
                        ? { ...item, name: event.target.value }
                        : item,
                    ),
                  )
                }
              />
              <select
                aria-label={`Variable ${index + 1} distribution`}
                value={variable.distribution}
                onChange={(event) =>
                  updateVariables(
                    spec.variables.map((item, itemIndex) =>
                      itemIndex === index
                        ? {
                            ...item,
                            distribution: event.target
                              .value as BuilderVariable["distribution"],
                            parameters: distributionDefinition(
                              event.target
                                .value as BuilderVariable["distribution"],
                            ).parameters.map(
                              (parameter) => parameter.defaultValue,
                            ),
                          }
                        : item,
                    ),
                  )
                }
              >
                {DISTRIBUTION_REGISTRY.map((item) => (
                  <option value={item.key} key={item.key}>
                    {item.label}
                  </option>
                ))}
              </select>
              {distribution.parameters.map((parameter, parameterIndex) => (
                <label key={parameter.key}>
                  <span>{parameter.label}</span>
                  <input
                    aria-label={`Variable ${index + 1} ${parameter.label}`}
                    type="number"
                    step="any"
                    value={variable.parameters[parameterIndex] ?? ""}
                    onChange={(event) =>
                      updateVariables(
                        spec.variables.map((item, itemIndex) =>
                          itemIndex === index
                            ? {
                                ...item,
                                parameters: item.parameters.map(
                                  (value, valueIndex) =>
                                    valueIndex === parameterIndex
                                      ? Number(event.target.value)
                                      : value,
                                ),
                              }
                            : item,
                        ),
                      )
                    }
                  />
                </label>
              ))}
              <button
                className="icon-button danger-icon"
                aria-label={`Remove variable ${index + 1}`}
                disabled={spec.variables.length === 1}
                onClick={() =>
                  updateVariables(
                    spec.variables.filter((item) => item.id !== variable.id),
                  )
                }
              >
                <Trash2 />
              </button>
            </div>
          );
        })}
      </div>
      <div className="builder-subsection">
        <div className="builder-subheading">
          <div>
            <strong>Outputs</strong>
            <small>
              Each formula is evaluated by OpenTURNS SymbolicFunction.
            </small>
          </div>
          <button
            className="button secondary small"
            onClick={() =>
              setSpec({
                ...spec,
                outputs: [
                  ...spec.outputs,
                  {
                    id: crypto.randomUUID(),
                    name: `response_${spec.outputs.length + 1}`,
                    formula: spec.variables[0]?.name ?? "0",
                  },
                ],
              })
            }
          >
            <Plus /> Add output
          </button>
        </div>
        {spec.outputs.map((output, index) => (
          <div className="output-row" key={output.id}>
            <div className="reorder-controls">
              <button
                aria-label={`Move output ${index + 1} up`}
                disabled={index === 0}
                onClick={() =>
                  setSpec({
                    ...spec,
                    outputs: reorder(spec.outputs, index, -1),
                  })
                }
              >
                <ArrowUp />
              </button>
              <button
                aria-label={`Move output ${index + 1} down`}
                disabled={index === spec.outputs.length - 1}
                onClick={() =>
                  setSpec({ ...spec, outputs: reorder(spec.outputs, index, 1) })
                }
              >
                <ArrowDown />
              </button>
            </div>
            <input
              aria-label={`Output ${index + 1} name`}
              value={output.name}
              onChange={(event) =>
                setSpec({
                  ...spec,
                  outputs: spec.outputs.map((item) =>
                    item.id === output.id
                      ? { ...item, name: event.target.value }
                      : item,
                  ),
                })
              }
            />
            <input
              aria-label={`Output ${index + 1} formula`}
              value={output.formula}
              onChange={(event) =>
                setSpec({
                  ...spec,
                  outputs: spec.outputs.map((item) =>
                    item.id === output.id
                      ? { ...item, formula: event.target.value }
                      : item,
                  ),
                })
              }
              placeholder="sin(x1) + x2^2"
            />
            <button
              className="icon-button danger-icon"
              aria-label={`Remove output ${index + 1}`}
              disabled={spec.outputs.length === 1}
              onClick={() =>
                setSpec({
                  ...spec,
                  outputs: spec.outputs.filter((item) => item.id !== output.id),
                })
              }
            >
              <Trash2 />
            </button>
          </div>
        ))}
      </div>
      <div className="builder-subsection">
        <label className="copula-select">
          <span>Input dependence</span>
          <select
            value={spec.copula.kind}
            onChange={(event) =>
              setSpec({
                ...spec,
                copula: {
                  ...spec.copula,
                  kind: event.target.value as BuilderSpec["copula"]["kind"],
                },
              })
            }
          >
            <option value="independent">Independent</option>
            <option value="normal">Normal copula</option>
          </select>
        </label>
        {spec.copula.kind === "normal" && (
          <div
            className="correlation-editor"
            role="group"
            aria-label="Normal copula correlation matrix"
            style={
              {
                "--correlation-size": spec.variables.length,
              } as React.CSSProperties
            }
          >
            {spec.copula.correlation.map((row, rowIndex) =>
              row.map((value, columnIndex) => (
                <input
                  key={`${rowIndex}-${columnIndex}`}
                  aria-label={`Correlation ${spec.variables[rowIndex]?.name} and ${spec.variables[columnIndex]?.name}`}
                  type="number"
                  min="-1"
                  max="1"
                  step="0.05"
                  value={value}
                  disabled={rowIndex === columnIndex || columnIndex > rowIndex}
                  onChange={(event) => {
                    const next = spec.copula.correlation.map((item) => [
                      ...item,
                    ]);
                    next[rowIndex]![columnIndex] = Number(event.target.value);
                    next[columnIndex]![rowIndex] = Number(event.target.value);
                    setSpec({
                      ...spec,
                      copula: { ...spec.copula, correlation: next },
                    });
                  }}
                />
              )),
            )}
          </div>
        )}
      </div>
      {errors.length > 0 && (
        <div className="builder-errors" role="status">
          {errors.map((error) => (
            <span key={error}>{error}</span>
          ))}
        </div>
      )}
      {errors.length === 0 && (
        <details className="source-preview">
          <summary>Generated OpenTURNS source preview</summary>
          <pre>
            <code>{buildSymbolicModel(spec)}</code>
          </pre>
          <p>
            SymbolicFunction · exact analytical gradient and Hessian ·{" "}
            {spec.copula.kind === "normal"
              ? "Normal copula dependence"
              : "independent inputs"}
          </p>
        </details>
      )}
    </div>
  );
}

function ReferenceExamples({
  examples,
  selectedId,
  onSelect,
}: {
  examples: readonly ExampleCatalogEntry[];
  selectedId: string;
  onSelect: (example: ExampleCatalogEntry) => void;
}) {
  const [search, setSearch] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const selected = examples.find((example) => example.id === selectedId);
  const needle = search.trim().toLocaleLowerCase();
  const visible = examples.filter(
    (example) =>
      !needle ||
      `${example.title} ${example.domain} ${example.summary}`
        .toLocaleLowerCase()
        .includes(needle),
  );
  if (selected && !browsing) return (
    <div className="examples-toolbar reference-selection">
      <div><strong>{selected.title}</strong><p>{selected.domain} · {selected.inputDimension} inputs</p></div>
      <button className="button secondary small" type="button" onClick={() => setBrowsing(true)}>Change reference model</button>
    </div>
  );
  return (
    <div className="examples-browser">
      <div className="examples-toolbar">
        <div>
          <h3>Reference models</h3>
          <p>Select a model to load its editable Python source below.</p>
        </div>
        <label className="study-search">
          <Search />
          <input
            aria-label="Search reference models"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder={`Search ${examples.length} examples`}
          />
        </label>
      </div>
      <div className="examples-grid">
        {(showAll || needle ? visible : visible.slice(0, 6)).map((example) => (
          <button
            className={`example-card ${example.id === selectedId ? "selected" : ""}`}
            key={example.id}
            onClick={() => {
              onSelect(example);
              setSearch("");
              setBrowsing(false);
            }}
          >
            <span>{example.domain}</span>
            <strong>{example.title}</strong>
            <p>{example.summary}</p>
            <small>{example.inputDimension} inputs</small>
          </button>
        ))}
      </div>
      {!needle && visible.length > 6 && (
        <button className="button secondary small" type="button" onClick={() => setShowAll((current) => !current)}>
          {showAll ? "Show fewer models" : `Browse all ${visible.length} models`}
        </button>
      )}
      {visible.length === 0 && (
        <p role="status">No reference models match this search. Try a model name or engineering domain.</p>
      )}
    </div>
  );
}

function ModelExplanation({ modelId, label }: { modelId: string; label: string }) {
  const [requestedBrief, setRequestedBrief] = useState<string>();
  const cached = useQuery({
    queryKey: ["model-understanding", modelId],
    queryFn: () => api.getModelUnderstanding(modelId),
    refetchInterval: ({ state }) => {
      const brief = state.data?.understanding;
      return brief?.status === "generating" && Date.now() - Date.parse(brief.updatedAt) < 65_000
        ? 1_500 : false;
    },
  });
  const brief = cached.data?.understanding;
  const content = requestedBrief ?? brief?.content;
  const waiting = brief?.status === "generating" && Date.now() - Date.parse(brief.updatedAt) < 65_000;
  const generation = useMutation({
    mutationFn: async (regenerate: boolean) => {
      const response = await fetch(`/api/v1/model-versions/${modelId}/understanding`, {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ regenerate }),
        signal: AbortSignal.timeout(35_000),
      });
      if (response.status === 202) return undefined;
      if (!response.ok) {
        const body = await response.json().catch(() => null) as { error?: { message?: string } } | null;
        throw new Error(body?.error?.message ?? "The explanation service is temporarily unavailable.");
      }
      const text = await response.text();
      if (!text.trim()) throw new Error("The explanation service returned an empty brief.");
      return text;
    },
    onSuccess: (text) => {
      setRequestedBrief(text);
      void cached.refetch();
    },
  });
  const generating = generation.isPending || waiting;
  return (
    <section className="understanding-narrative">
      <p className="ai-interpretation-notice">
        Generating a brief sends a bounded copy of this model's Python definition to {label}.
        Verify any interpreted equation against the saved source before engineering use.
      </p>
      {content && <Suspense fallback={<p role="status">Rendering model brief…</p>}><ModelMarkdown>{content}</ModelMarkdown></Suspense>}
      {generating && <p role="status">Generating the AI brief…</p>}
      {generation.isError || (!generating && !content && brief?.status === "failed") ? (
        <p role="alert">{generation.error?.message ?? "The explanation could not be completed. Try again."}</p>
      ) : null}
      <button className="button secondary small" type="button"
        disabled={cached.isPending || generating} onClick={() => generation.mutate(Boolean(content))}>
        {content ? "Regenerate AI brief" : "Generate AI brief"}
      </button>
    </section>
  );
}

function ModelAssessmentPane({
  model,
  projectId,
  explanationLabel,
}: {
  model: ModelVersion;
  projectId: string;
  explanationLabel?: string;
}) {
  const [openedExplanation, setOpenedExplanation] = useState(false);
  const assessment = model.assessment;
  return (
    <aside className="understanding-pane" aria-label="Model assessment">
      <header>
        <div className="validation-success">
          <Check />
          <div>
            <strong>Model validated</strong>
            <span>{model.metadata.input_dimension} inputs · {model.metadata.output_dimension} outputs · OpenTURNS {model.metadata.openturns_version}</span>
          </div>
        </div>
      </header>
      <WorkflowAssessment model={model} projectId={projectId} compact />
      <details className="assessment-details">
        <summary>Validation facts and pilot results</summary>
        <section className="validation-facts">
          <dl>
            <div><dt>Function</dt><dd>{model.metadata.function_type ?? model.sourceKind}</dd></div>
            <div><dt>Input dependence</dt><dd>{model.metadata.dependent_inputs ? model.metadata.copula : "Independent"}</dd></div>
          </dl>
          {assessment?.profile.pilot_outputs.map((output) => (
            <div className="pilot-strip" key={output.output_index}>
              <strong>{output.output_name}</strong>
              <span>mean {output.mean.toPrecision(4)}</span>
              <span>σ {output.standard_deviation.toPrecision(4)}</span>
              <span>5–95% {output.quantile_05.toPrecision(4)} to {output.quantile_95.toPrecision(4)}</span>
            </div>
          ))}
        </section>
      </details>
      {explanationLabel && (
        <details className="assessment-details" onToggle={(event) => {
          if (event.currentTarget.open) setOpenedExplanation(true);
        }}>
          <summary>Model Understanding · optional AI brief</summary>
          {openedExplanation && <ModelExplanation modelId={model.id} label={explanationLabel} />}
        </details>
      )}
    </aside>
  );
}

function workflowPath(model: ModelVersion) {
  if (model.assessment?.workflow?.path) return model.assessment.workflow.path;
  const projected =
    model.assessment?.profile.projected_1000_evaluation_runtime_ms ?? 0;
  const surrogateEligible = model.assessment?.recommendations.some(
    (item) =>
      ["gpr", "pce"].includes(item.capability) &&
      item.status !== "incompatible",
  );
  if (model.metadata.input_dimension >= 15)
    return "dimensionality_reduction" as const;
  if (projected > 5_000 && surrogateEligible) return "surrogate" as const;
  return "direct" as const;
}

function WorkflowAssessment({
  model,
  projectId,
  compact = false,
}: {
  model: ModelVersion;
  projectId: string;
  compact?: boolean;
}) {
  const path = workflowPath(model);
  const projected = Math.round(
    model.assessment?.profile.projected_1000_evaluation_runtime_ms ?? 0,
  );
  const content =
    path === "dimensionality_reduction"
      ? {
          icon: <ScanSearch />,
          kicker: "Screen dimensions first",
          title: "Dimensionality reduction is the recommended next step.",
          body: `${model.metadata.input_dimension} inputs cross the high-dimensional screening threshold. Run Morris screening before committing a large budget to global analyses.`,
          href: `/studies/${projectId}/dimension-reduction?modelId=${model.id}`,
          action: "Open Dimension Reduction Studio",
        }
      : path === "surrogate"
        ? {
            icon: <Waves />,
            kicker: "Approximate before scaling",
            title: "A validated surrogate is the recommended next step.",
            body: `Measured validation projects ${projected.toLocaleString()} ms for 1,000 direct evaluations. Build and validate an approximation before larger studies.`,
            href: `/studies/${projectId}/surrogates?modelId=${model.id}`,
            action: "Open Surrogate Studio",
          }
        : {
            icon: <Gauge />,
            kicker: "Direct analysis recommended",
            title: "This model is practical to evaluate directly.",
            body: `Measured validation projects ${projected.toLocaleString()} ms for 1,000 evaluations. Continue with the direct OpenTURNS analyses below.`,
            href: "#direct-analyses",
            action: "Continue to direct analyses",
          };
  return (
    <section
      className={`workflow-assessment ${path} ${compact ? "compact" : ""}`}
      aria-label="Recommended analysis route"
    >
      <div className="workflow-icon">{content.icon}</div>
      <div>
        <span className="section-kicker">{content.kicker}</span>
        <h2>{content.title}</h2>
        <p>{content.body}</p>
      </div>
      {content.href.startsWith("/") ? (
        <Link className="button primary" to={content.href}>
          {content.action} <ArrowRight />
        </Link>
      ) : (
        <a className="button primary" href={content.href}>
          {content.action} <ArrowRight />
        </a>
      )}
      <div className="workflow-alternatives">
        <span>Other tools remain available by choice:</span>
        {path !== "dimensionality_reduction" && (
          <Link
            to={`/studies/${projectId}/dimension-reduction?modelId=${model.id}`}
          >
            screen dimensions
          </Link>
        )}
        {path !== "surrogate" && (
          <Link to={`/studies/${projectId}/surrogates?modelId=${model.id}`}>
            build a surrogate
          </Link>
        )}
      </div>
    </section>
  );
}

export function Workspace() {
  const { theme } = useTheme();
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { projectId: routeProjectId } = useParams();
  const [searchParams] = useSearchParams();
  const sourceModelId = searchParams.get("sourceModel") ?? "";
  const dataFitId = searchParams.get("dataFit") ?? "";
  const requestedExampleId = searchParams.get("example") ?? "";
  const requestedNext = searchParams.get("next") ?? "";
  const reliabilityHandoff = Boolean(sourceModelId) && searchParams.get("analysis") === "reliability";
  const quantileHandoff = Boolean(sourceModelId) && searchParams.get("analysis") === "quantile_confidence";
  const requestedQuantileOutput = quantileHandoff ? Number(searchParams.get("output")) : 0;
  const requestedSurrogateId = searchParams.get("surrogate") ?? "";
  const editRetainedModel = searchParams.get("edit") === "1";
  const handoffCount = [sourceModelId, dataFitId, requestedExampleId].filter(Boolean).length;
  const [handoffReady, setHandoffReady] = useState(handoffCount === 0);
  const [handoffError, setHandoffError] = useState<string>();
  const projectsQuery = useQuery({
    queryKey: ["projects"],
    queryFn: api.listProjects,
  });
  const sessionQuery = useQuery({
    queryKey: ["session-policy"],
    queryFn: api.session,
  });
  const examplesQuery = useQuery({
    queryKey: ["examples"],
    queryFn: api.examples,
  });
  const [modelName, setModelName] = useState("");
  const [modelNameEdited, setModelNameEdited] = useState(false);
  const [parentVersionId, setParentVersionId] = useState<string>();
  const [dataFitProvenance, setDataFitProvenance] = useState<{
    fitRunId: string;
    datasetId: string;
    builderSpec?: Record<string, unknown>;
  }>();
  const [mode, setMode] = useState<AuthorMode>("source");
  const [selectedExampleId, setSelectedExampleId] = useState("");
  const [source, setSource] = useState<string>("");
  const [builderSpec, setBuilderSpec] = useState<BuilderSpec>(() => ({
    variables: [
      {
        id: crypto.randomUUID(),
        name: "x1",
        distribution: "Normal",
        parameters: [0, 1],
      },
      {
        id: crypto.randomUUID(),
        name: "x2",
        distribution: "Uniform",
        parameters: [-1, 1],
      },
    ],
    outputs: [
      { id: crypto.randomUUID(), name: "response", formula: "x1 + x2^2" },
    ],
    copula: { kind: "independent", correlation: identityCorrelation(2) },
  }));
  const [savedModel, setSavedModel] = useState<ModelVersion>();
  const [analysisSurrogateId, setAnalysisSurrogateId] =
    useState(requestedSurrogateId);
  const [error, setError] = useState<string>();
  const authoringRevision = useRef(0);
  const invalidateDefinition = () => {
    authoringRevision.current += 1;
    setSavedModel(undefined);
    setAnalysisSurrogateId("");
    setError(undefined);
  };
  const projects = projectsQuery.data?.projects ?? [];
  const activeProjectId = routeProjectId ?? "";
  const activeProject = projects.find((item) => item.id === activeProjectId);
  const examples = examplesQuery.data?.examples ?? [];
  const modelAssessmentReady = Boolean(savedModel);
  const definitionQuery = useQuery({
    queryKey: ["model-definition", sourceModelId],
    queryFn: () => api.getModelDefinition(sourceModelId),
    enabled: Boolean(sourceModelId),
  });
  useEffect(() => {
    if (
      !modelAssessmentReady ||
      !savedModel ||
      !activeProjectId ||
      !["calibration", "dimension-reduction", "surrogates"].includes(
        requestedNext,
      )
    )
      return;
    navigate(
      `/studies/${activeProjectId}/${requestedNext}?modelId=${savedModel.id}`,
    );
  }, [
    activeProjectId,
    modelAssessmentReady,
    navigate,
    requestedNext,
    savedModel,
  ]);
  useEffect(() => {
    const definition = definitionQuery.data?.definition;
    if (!definition || handoffReady || handoffCount !== 1) return;
    const retained = definition.modelVersion;
    const reuse = !editRetainedModel && retained.projectId === activeProjectId && Boolean(retained.assessment);
    setSource(definition.source);
    setMode("source");
    setModelName(reuse ? retained.displayName : `${retained.displayName} copy`);
    setModelNameEdited(true);
    setParentVersionId(retained.id);
    setSavedModel(reuse ? retained : undefined);
    setAnalysisSurrogateId(requestedSurrogateId);
    setHandoffReady(true);
  }, [activeProjectId, definitionQuery.data, editRetainedModel, handoffCount, handoffReady, requestedSurrogateId]);
  useEffect(() => {
    if (!dataFitId || handoffReady || handoffCount !== 1) return;
    try {
      const draft = JSON.parse(
        window.sessionStorage.getItem("uncertaintycat-data-lab-draft") ??
          "null",
      ) as {
        fitRunId?: string;
        datasetId?: string;
        source?: string;
        builderSpec?: Record<string, unknown>;
      } | null;
      if (!draft?.source || draft.fitRunId !== dataFitId || !draft.datasetId)
        throw new Error("The retained draft is unavailable.");
      setSource(draft.source);
      setMode("source");
      setModelName("Data-fit model draft");
      setModelNameEdited(true);
      setParentVersionId(undefined);
      setDataFitProvenance({
        fitRunId: draft.fitRunId,
        datasetId: draft.datasetId,
        ...(draft.builderSpec ? { builderSpec: draft.builderSpec } : {}),
      });
      setSavedModel(undefined);
      setHandoffReady(true);
    } catch {
      setHandoffError(
        "The Data Lab draft could not be restored. Reopen it from Data Lab.",
      );
    }
  }, [dataFitId, handoffCount, handoffReady]);
  useEffect(() => {
    if (!requestedExampleId || !examplesQuery.isSuccess || handoffReady || handoffCount !== 1)
      return;
    const example = examples.find((item) => item.id === requestedExampleId);
    if (!example) {
      setHandoffError("The requested reference model is unavailable. Open a new model to choose another reference.");
      return;
    }
    setSelectedExampleId(example.id);
    setSource(example.source);
    setModelName(example.title);
    setModelNameEdited(false);
    setMode("source");
    setSavedModel(undefined);
    setHandoffReady(true);
  }, [examples, examplesQuery.isSuccess, handoffCount, handoffReady, requestedExampleId]);
  const handoffFailure = handoffCount > 1
    ? "This link requests more than one model source. Open a new model and choose one source."
    : handoffError ?? (sourceModelId && definitionQuery.isError
      ? "The requested saved model could not be loaded. Retry to restore its exact definition."
      : requestedExampleId && examplesQuery.isError
        ? "The requested reference model could not be loaded. Retry to load the reference catalog."
        : undefined);
  const generatedSource = useMemo(
    () =>
      validateBuilder(builderSpec).length === 0
        ? buildSymbolicModel(builderSpec)
        : "",
    [builderSpec],
  );
  const selectExample = (example: ExampleCatalogEntry) => {
    invalidateDefinition();
    setSelectedExampleId(example.id);
    setSource(example.source);
    if (!modelNameEdited) setModelName(example.title);
    setParentVersionId(undefined);
    setDataFitProvenance(undefined);
    setMode("source");
    window.localStorage.setItem("uncertaintycat-last-example", example.id);
  };

  const saveModel = useMutation({
    mutationFn: async () => {
      if (!handoffReady) throw new Error("Wait for the requested model definition to load before validation.");
      if (!activeProjectId) throw new Error("Create a project first.");
      const modelSource = mode === "source" ? source : generatedSource;
      if (!modelSource)
        throw new Error("Complete the model definition before validation.");
      if (!modelName.trim())
        throw new Error("Enter a model name before validation.");
      return api.createModel(activeProjectId, {
        source: modelSource,
        displayName: modelName.trim(),
        sourceKind:
          mode === "builder"
            ? "builder"
            : examples.some(
                  (example) =>
                    example.id === selectedExampleId &&
                    example.source === source,
                )
              ? "example"
              : "python",
        ...(mode === "builder"
          ? { builderSpec: builderSpec as unknown as Record<string, unknown> }
          : {}),
        ...(dataFitProvenance?.builderSpec
          ? { builderSpec: dataFitProvenance.builderSpec }
          : {}),
        ...(parentVersionId ? { parentVersionId } : {}),
        ...(dataFitProvenance
          ? {
              derivation: {
                type: "distribution_fit",
                dataAnalysisRunId: dataFitProvenance.fitRunId,
                datasetId: dataFitProvenance.datasetId,
              },
            }
          : {}),
      });
    },
    onMutate: () => {
      setError(undefined);
      setSavedModel(undefined);
        return { revision: authoringRevision.current };
    },
    onSuccess: ({ modelVersion }, _variables, context) => {
      const modelsKey = ["models", modelVersion.projectId];
      queryClient.setQueryData<{ modelVersions: ModelVersion[] }>(modelsKey, (previous) => {
        const models = previous?.modelVersions ?? [];
        return {
          modelVersions: models.some((model) => model.id === modelVersion.id)
            ? models.map((model) => model.id === modelVersion.id ? modelVersion : model)
            : [modelVersion, ...models],
        };
      });
      void queryClient.invalidateQueries({ queryKey: modelsKey, exact: true });
      if (context?.revision !== authoringRevision.current) {
        setError("The definition changed during validation. Validate & Assess the current definition before running analyses. The earlier submitted model is retained in project history.");
        return;
      }
      setSavedModel(modelVersion);
      setError(undefined);
    },
    onError: (caught, _variables, context) => {
      if (context?.revision === authoringRevision.current)
        setError(caught instanceof Error ? caught.message : "Validation failed.");
    },
  });
  const modelAssessmentPending = saveModel.isPending;
  return (
    <div className="page workspace-page">
      <ProjectNav
        projectId={activeProjectId}
        projectName={activeProject?.name}
      />
      <div className="page-heading split">
        <div>
          <span className="section-kicker">Model &amp; analyses</span>
          <h1>Define the model you want to study.</h1>
          <p>
            A model is a Python function <code>y = f(x)</code>. Pair it with a
            probability distribution for the inputs, validate it, then choose
            uncertainty-quantification or sensitivity methods.
          </p>
        </div>
      </div>
      {!handoffReady && (
        <div className={handoffFailure ? "error-banner" : "provenance-note"} role={handoffFailure ? "alert" : "status"}>
          <p>{handoffFailure ?? "Loading the requested model definition before authoring and validation…"}</p>
          {handoffFailure && handoffCount === 1 && !dataFitId && <button className="button secondary" type="button" disabled={sourceModelId ? definitionQuery.isFetching : examplesQuery.isFetching} onClick={() => void (sourceModelId ? definitionQuery.refetch() : examplesQuery.refetch())}>Retry requested model</button>}
          {handoffFailure && <Link className="button secondary" to={`/studies/${activeProjectId}/${dataFitId ? "data-lab" : "workspace"}`}>{dataFitId ? "Return to Distribution Fitting" : "Open a new model"}</Link>}
        </div>
      )}
      <section
        className={`studio-card ${savedModel || saveModel.isPending ? "validated-studio" : ""}`}
        aria-busy={!handoffReady || modelAssessmentPending}
      >
        <div className="studio-authoring">
        <fieldset disabled={!handoffReady} style={{ border: 0, margin: 0, padding: 0, minWidth: 0 }}>
          <legend className="sr-only">Model authoring</legend>
          {dataFitProvenance && (
            <div className="provenance-note">
              Distribution draft from retained fit{" "}
              {dataFitProvenance.fitRunId.slice(0, 8)}. Define an OpenTURNS{" "}
              <code>model</code> before validation; the original dataset and fit
              remain unchanged.
            </div>
          )}
          {requestedNext && !dataFitProvenance && (
            <div className="provenance-note">
              This reference model was opened from{" "}
              {requestedNext === "surrogates"
                ? "Surrogate Studio"
                : requestedNext === "calibration"
                  ? "Calibration Studio"
                  : "Dimension Reduction Studio"}
              . Validate and assess it before continuing.
            </div>
          )}
          <label className="model-name-field">
            <span>Model name</span>
            <input
              value={modelName}
              placeholder="Enter your model name here"
              onChange={(event) => {
                setModelName(event.target.value);
                setModelNameEdited(true);
                invalidateDefinition();
              }}
            />
          </label>
          <div className="mode-tabs">
            <button
              className={mode === "source" ? "active" : ""}
              onClick={() => {
                if (mode !== "source") invalidateDefinition();
                setMode("source");
              }}
            >
              <Code2 /> Examples &amp; Python model
            </button>
            <button
              className={mode === "builder" ? "active" : ""}
              onClick={() => {
                if (mode !== "builder") invalidateDefinition();
                setMode("builder");
              }}
            >
              <SlidersHorizontal /> Guided builder
            </button>
          </div>
          {mode === "source" ? (
            <>
              <ReferenceExamples
                examples={examples}
                selectedId={selectedExampleId}
                onSelect={selectExample}
              />
              <div className="editor-shell resizable-editor">
                <div className="editor-title">
                  <span>model.py</span>
                  <small>
                    Editable Python · define <code>model</code> and{" "}
                    <code>problem</code>
                  </small>
                </div>
                <CodeMirror
                  readOnly={!handoffReady}
                  editable={handoffReady}
                  onCreateEditor={(view) => {
                    view.contentDOM.setAttribute(
                      "aria-label",
                      "Python model source",
                    );
                    view.scrollDOM.tabIndex = 0;
                  }}
                  height="100%"
                  theme={theme}
                  value={source}
                  extensions={[python()]}
                  onChange={(value) => {
                    setSource(value);
                    if (!modelNameEdited) {
                      const reference = examples.find((example) => example.id === selectedExampleId);
                      if (reference)
                        setModelName(value === reference.source ? reference.title : `${reference.title} (edited)`);
                    }
                    invalidateDefinition();
                  }}
                  basicSetup={{
                    foldGutter: true,
                    highlightActiveLine: true,
                    autocompletion: true,
                    bracketMatching: true,
                  }}
                />
              </div>
              <details className="equation-authoring-note">
                <summary>How equation rendering works for Python models</summary>
                <p>
                  Validation first derives closed-form LaTeX from straight-line
                  Python expressions. Models with loops or numerical solvers
                  still receive an exact <code>y = f(x)</code> fallback. The
                  optional Model Understanding brief can provide a labelled
                  AI interpretation. You can also declare a
                  bounded <code>model_equations</code> list for procedural governing
                  equations.
                </p>
              </details>
            </>
          ) : (
            <GuidedBuilder
              spec={builderSpec}
              setSpec={(spec) => {
                setBuilderSpec(spec);
                invalidateDefinition();
              }}
            />
          )}
          <div className="studio-footer">
            <div className="model-status">
              {modelAssessmentPending ? (
                <>
                  <span className="validation-dot" />
                  <div>
                    <strong>Validation and assessment in progress</strong>
                    <small>
                      OpenTURNS is evaluating the model in an isolated compute session.
                    </small>
                  </div>
                </>
              ) : !savedModel ? (
                <>
                  <span className="idle-dot" />
                  <div>
                    <strong>Not yet validated</strong>
                    <small>
                      Validation executes sample evaluations in the isolated
                      compute boundary.
                    </small>
                  </div>
                </>
              ) : (
                <small>
                  Edit the definition to validate another saved model.
                </small>
              )}
            </div>
            <button
              className="button primary"
              onClick={() => saveModel.mutate()}
              disabled={
                !handoffReady || modelAssessmentPending ||
                !modelName.trim() ||
                (mode === "source" ? !source.trim() : !generatedSource)
              }
            >
              <Save />{" "}
              {modelAssessmentPending
                ? "Validating and assessing…"
                : "Validate & Assess"}
            </button>
          </div>
        </fieldset>
        </div>
        {saveModel.isPending ? (
          <aside className="understanding-pane" role="status" aria-busy="true">
            <div className="validation-facts">OpenTURNS is checking the model and its analysis options…</div>
          </aside>
        ) : savedModel ? (
          <ModelAssessmentPane
            key={savedModel.id}
            model={savedModel}
            projectId={activeProjectId}
            {...(sessionQuery.data?.ai?.configured
              ? { explanationLabel: sessionQuery.data.ai.modelUnderstanding.label }
              : {})}
          />
        ) : null}
      </section>
      {error && <div className="error-banner" role="alert">{error}</div>}
      {savedModel && analysisSurrogateId && (
        <div className="surrogate-source-banner">
          <Waves />
          <div>
            <strong>Promoted surrogate selected in Surrogate Studio</strong>
            <small>
              This run will use that explicit approximation as its evidence
              source. Edit the model to return to direct evaluation.
            </small>
          </div>
        </div>
      )}
      <AnalysisComposer
        model={savedModel}
        validating={modelAssessmentPending}
        surrogateId={analysisSurrogateId}
        initialMethod={quantileHandoff ? "quantile_confidence" : reliabilityHandoff ? "reliability" : "monte_carlo"}
        initialOutput={savedModel?.id === sourceModelId ? requestedQuantileOutput : 0}
        initialQuantile={quantileHandoff ? quantileFromLink(searchParams) : undefined}
      />
    </div>
  );
}
