import { useMutation, useQuery } from "@tanstack/react-query";
import {
  boundedSubsetConfigSchema,
  designConfigurationError,
  experimentConfigurationError,
  experimentModelError,
  INPUT_DESIGN_DEFAULTS,
  inputDesignPointLimit,
  isExperimentAnalysis,
  MAXIMUM_DESIGN_DIMENSION,
  MAXIMUM_SOBOL_INTERACTION_DIMENSION,
  MINIMUM_SOBOL_BASE_SIZE,
  QUANTILE_CONFIDENCE_DEFAULTS,
  quantileSampleLimit,
  rankSobolModelError,
  sobolBudget,
  subsetSamplingIncompatibility,
  type AnalysisCatalogEntry,
  type InputDesignConfig,
  type ModelVersion,
  type QuantileConfidenceConfig,
} from "@uncertaintycat/contracts";
import { ArrowDown, Play, ScanSearch } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import { ANALYSIS_DEFAULTS, analysisConfig, usesSharedSampleSize, type TargetHsicConfig } from "../analysisConfig";
import { api } from "../api";
import { AnalysisMethodCard } from "./AnalysisMethodCard";
import { NumberSetting, SelectSetting } from "./ComposerFields";
import { ReliabilitySettings, TargetHsicSettings, reliabilityLabels, usesReliabilityPrecision, type ReliabilityDraft } from "./EventMethodSettings";
import { InputDesignSettings, QuantileSettings } from "./ExperimentSettings";
import { EmptyState } from "./Status";
import "./AnalysisComposer.css";

const SCALAR_METHODS = new Set(["ancova", "sobol", "rank_sobol", "fast", "hsic", "target_hsic", "taylor", "convergence", "reliability", "quantile_confidence"]);
const UNCERTAINTY_METHODS = new Set(["monte_carlo", "quantile_confidence", "eda", "convergence", "space_filling_design"]);
const METHODS_WITH_SETTINGS = new Set(["sobol", "reliability", "target_hsic", "quantile_confidence", "space_filling_design"]);
const STUDIO_METHODS = new Set(["calibration_nlls", "morris", "pce", "gpr"]);

function incompatibility(analysis: AnalysisCatalogEntry, model: ModelVersion, useSurrogate: boolean) {
  if (analysis.key === "sobol" && model.metadata.input_dimension > MAXIMUM_DESIGN_DIMENSION)
    return "Sobol analysis supports up to 64 inputs. Use screening to reduce the model.";
  const assessed = model.assessment?.recommendations.find((item) => item.capability === analysis.key);
  if (assessed?.status === "incompatible") {
    return assessed.compatibility_warnings[0] ?? "The validated model does not meet this method’s requirements.";
  }
  if (isExperimentAnalysis(analysis.key)) return experimentModelError(analysis.key, model.metadata, useSurrogate);
  if (analysis.key === "rank_sobol") return rankSobolModelError(model.metadata, useSurrogate);
  if (analysis.requires_dependent_inputs && !model.metadata.dependent_inputs) {
    return "This model has independent inputs. The method requires a dependent input copula.";
  }
  if (!analysis.supports_dependent_inputs && model.metadata.dependent_inputs) {
    return "This model has dependent inputs. The method requires independent inputs.";
  }
}

const number = (value: number) => value.toLocaleString();

function describeBudget(
  key: string,
  config: Record<string, unknown>,
  dimension: number,
  sobol: ReturnType<typeof sobolBudget>,
  reliability: ReliabilityDraft,
  quantile: QuantileConfidenceConfig,
  inputDesign: InputDesignConfig,
) {
  const count = (field: string) => number(Number(config[field]));
  switch (key) {
    case "sobol": return `${number(sobol.evaluations)} model evaluations`;
    case "reliability": {
      const method = reliabilityLabels[reliability.method];
      const unit = reliability.method === "DIRECTIONAL_SAMPLING" ? "directions" : "evaluations";
      return `${method} · up to ${count("maximum_evaluations")} ${unit}`;
    }
    case "quantile_confidence":
      if (quantile.plan_only) return "Sample-size plan · 0 model evaluations";
      return quantile.sample_size === null ? "OpenTURNS minimum sample size" : `${count("sample_size")} independent samples`;
    case "space_filling_design": return `${number(inputDesign.sample_size)} design points · 0 model evaluations`;
    case "fast": return `About ${number(Number(config.sample_size) * dimension)} model evaluations across ${dimension} inputs`;
    case "taylor": return `${count("validation_size")} validation samples + local derivatives`;
    case "ancova": return `${count("training_size")} training + ${count("validation_size")} validation points · ${count("ancova_sample_size")} decomposition draws`;
    case "hsic":
    case "target_hsic": return `${count("sample_size")} samples · ${count("permutations")} permutations`;
    default: return `${count("sample_size")} samples`;
  }
}

interface ComposerProps {
  model: ModelVersion | undefined;
  validating: boolean;
  surrogateId: string;
  initialMethod: "monte_carlo" | "reliability" | "quantile_confidence";
  initialOutput: number;
  initialQuantile: QuantileConfidenceConfig | undefined;
}

export function AnalysisComposer({ model, validating, surrogateId, initialMethod, initialOutput, initialQuantile }: ComposerProps) {
  const navigate = useNavigate();
  const catalog = useQuery({ queryKey: ["catalog"], queryFn: api.catalog });
  const [selection, setSelection] = useState<string[]>([initialMethod]);
  const [expandedKey, setExpandedKey] = useState<string | undefined>(METHODS_WITH_SETTINGS.has(initialMethod) ? initialMethod : undefined);
  const [sampleSize, setSampleSize] = useState<number>(ANALYSIS_DEFAULTS.sampleSize);
  const [outputIndex, setOutputIndex] = useState(initialOutput);
  const [quantile, setQuantile] = useState<QuantileConfidenceConfig>(initialQuantile ?? { ...QUANTILE_CONFIDENCE_DEFAULTS, sample_size: null });
  const [inputDesign, setInputDesign] = useState<InputDesignConfig>(INPUT_DESIGN_DEFAULTS);
  const [sobolSize, setSobolSize] = useState<number>();
  const [sobolInteractions, setSobolInteractions] = useState(false);
  const [reliability, setReliability] = useState<ReliabilityDraft>(() => ({
    method: initialMethod === "reliability" ? "MONTE_CARLO" : "FORM",
    operator: ">", threshold: NaN, maximum_evaluations: ANALYSIS_DEFAULTS.reliabilityEvaluations,
    target_coefficient_of_variation: 0.05, subset_sample_size: ANALYSIS_DEFAULTS.subsetSampleSize,
  }));
  const [targetHsic, setTargetHsic] = useState<TargetHsicConfig>({
    operator: ">=", threshold: NaN, permutations: ANALYSIS_DEFAULTS.targetHsicPermutations,
  });

  const choices = useMemo(() => model ? (catalog.data?.analyses ?? [])
    .filter(({ key }) => !STUDIO_METHODS.has(key))
    .map((analysis) => ({ analysis, reason: incompatibility(analysis, model, Boolean(surrogateId)) })) : [], [catalog.data, model, surrogateId]);
  useEffect(() => {
    if (choices.length) setSelection((previous) => previous.filter((key) => choices.some((choice) => choice.analysis.key === key && !choice.reason)));
  }, [choices]);
  useEffect(() => {
    setOutputIndex(initialOutput);
    setSobolSize(undefined);
    setSobolInteractions(false);
  }, [initialOutput, model?.id]);
  const output = model?.metadata.outputs.find(({ index }) => index === outputIndex) ?? model?.metadata.outputs[0];
  const outputTarget = output?.index ?? 0;
  const outputName = output?.name ?? `Output ${outputTarget + 1}`;
  const pilot = model?.assessment?.profile.pilot_outputs[outputTarget];
  useEffect(() => {
    setTargetHsic((current) => ({ ...current, threshold: pilot?.mean ?? NaN }));
    setReliability((current) => ({ ...current, threshold: NaN }));
  }, [outputTarget, model?.id, pilot?.mean]);

  const createRun = useMutation({
    mutationFn: api.createRun,
    onSuccess: ({ run }) => navigate(`/runs/${run.id}`),
  });
  const toggleExpanded = (key: string) => setExpandedKey((current) => current === key ? undefined : key);
  function selectMethod(key: string, checked: boolean) {
    setSelection((current) => checked ? [...current, key] : current.filter((item) => item !== key));
    if (checked && METHODS_WITH_SETTINGS.has(key)) setExpandedKey(key);
    else if (!checked && expandedKey === key) setExpandedKey(undefined);
  }

  if (!model) {
    return (
      <section id="direct-analyses" className="analysis-composer disabled-panel" aria-busy={validating}>
        <div className="analysis-lock-note" role="status">
          <ScanSearch />
          <div>
            <strong>{validating ? "Checking available analyses…" : "Validate the model to choose analyses"}</strong>
            <small>Validation checks which methods and sample sizes suit this model.</small>
          </div>
        </div>
      </section>
    );
  }

  const { input_dimension: dimension, output_dimension: outputDimension } = model.metadata;
  const interactionsAvailable = dimension >= 2 && dimension <= MAXIMUM_SOBOL_INTERACTION_DIMENSION;
  const secondOrder = sobolInteractions && interactionsAvailable;
  const sobolPlan = sobolBudget(dimension, secondOrder, sobolSize);
  const sobol = { base_sample_size: sobolPlan.baseSize, second_order: secondOrder };
  const subsetReason = subsetSamplingIncompatibility(model.assessment, outputTarget);
  const isSubset = reliability.method === "SUBSET_SAMPLING";
  const { target_coefficient_of_variation, subset_sample_size, ...reliabilityBase } = reliability;
  const reliabilityConfig = {
    ...reliabilityBase,
    ...(usesReliabilityPrecision(reliability.method) ? { target_coefficient_of_variation } : {}),
    ...(isSubset ? { subset_sample_size } : {}),
  };
  const experiments = { quantile_confidence: quantile, space_filling_design: inputDesign };
  const selected = selection.flatMap((key) => {
    const choice = choices.find((item) => item.analysis.key === key);
    return choice && !choice.reason ? [choice.analysis] : [];
  });
  const sampled = selected.filter(({ key }) => usesSharedSampleSize(key));
  const scalar = selected.filter(({ key }) => SCALAR_METHODS.has(key));
  const sizeError = sampled.length > 0 && (!Number.isInteger(sampleSize) || sampleSize < 64 || sampleSize > 20_000)
    ? "Enter a whole sample size from 64 to 20,000." : undefined;
  const showOutput = outputDimension > 1 && scalar.length > 0;
  const plans = selected.map((analysis) => {
    const key = analysis.key;
    const outputTargets = SCALAR_METHODS.has(key) ? [outputTarget] : [];
    const config = isExperimentAnalysis(key) ? experiments[key] : analysisConfig(key, sampleSize, model, reliabilityConfig, targetHsic, sobol);
    const errors: string[] = [];
    const experimentError = isExperimentAnalysis(key)
      ? experimentConfigurationError(key, experiments[key], dimension, outputDimension, outputTargets) : undefined;
    if (experimentError) errors.push(experimentError);
    if (key === "sobol") {
      const error = designConfigurationError("sobol", sobol, dimension);
      if (error) errors.push(error);
    }
    if (key === "target_hsic") {
      if (!Number.isFinite(targetHsic.threshold)) errors.push("Enter a finite target threshold.");
      if (!Number.isInteger(targetHsic.permutations) || targetHsic.permutations < 0 || targetHsic.permutations > 100)
        errors.push("Choose 0–100 whole permutation replicates.");
    }
    if (key === "reliability") {
      const maximum = isSubset ? 50_000 : 2_000_000;
      if (!Number.isFinite(reliability.threshold)) errors.push("Enter the failure threshold for this output.");
      if (!Number.isInteger(reliability.maximum_evaluations) || reliability.maximum_evaluations < 100 || reliability.maximum_evaluations > maximum)
        errors.push(`Choose a whole budget from 100 to ${number(maximum)}.`);
      if (usesReliabilityPrecision(reliability.method) && !(target_coefficient_of_variation > 0 && target_coefficient_of_variation <= 1))
        errors.push("Enter a target relative error greater than 0% and at most 100%.");
      if (isSubset && (subsetReason || (!errors.length && !boundedSubsetConfigSchema.safeParse(reliabilityConfig).success)))
        errors.push(subsetReason ?? "Check the subset population size and total evaluation budget.");
    }
    const settingsPending = errors.length > 0 || (sizeError && usesSharedSampleSize(key));
    const budget = settingsPending ? "Settings need attention" : describeBudget(key, config, dimension, sobolPlan, reliability, quantile, inputDesign);
    const outputLabel = key === "space_filling_design" ? "Inputs only" : SCALAR_METHODS.has(key) ? outputName : "All outputs";
    return { analysis, config, outputTargets, errors, budget, outputLabel };
  });
  const blocked = Boolean(sizeError) || plans.some(({ errors }) => errors.length > 0);

  function methodSettings(key: string) {
    switch (key) {
      case "quantile_confidence":
        return <QuantileSettings config={quantile} onChange={setQuantile} maximum={quantileSampleLimit(dimension, outputDimension)} />;
      case "space_filling_design":
        return <InputDesignSettings config={inputDesign} onChange={setInputDesign} maximum={inputDesignPointLimit(dimension)} />;
      case "reliability":
        return <ReliabilitySettings config={reliability} onChange={setReliability} pilot={pilot} subsetReason={subsetReason} />;
      case "target_hsic":
        return <TargetHsicSettings config={targetHsic} onChange={setTargetHsic} pilot={pilot} />;
      case "sobol":
        return (
          <div className="method-fields">
            <NumberSetting label="Sobol base sample size" min={MINIMUM_SOBOL_BASE_SIZE} max={sobolPlan.maximum} step={1}
              value={sobolPlan.baseSize} onChange={setSobolSize}
              help={`The OpenTURNS design uses multiple sets of this size. This model allows up to ${number(sobolPlan.maximum)} base samples.`} />
            {interactionsAvailable && (
              <label className="method-checkbox">
                <input type="checkbox" checked={secondOrder} onChange={(event) => setSobolInteractions(event.target.checked)} />
                <span>Estimate pairwise interactions</span>
              </label>
            )}
            {secondOrder && dimension === 2 && <p className="method-note">OpenTURNS reuses the same design for the two-input interaction.</p>}
          </div>
        );
    }
  }

  return (
    <section id="direct-analyses" className="analysis-composer" aria-busy={validating}>
      <header className="composer-heading">
        <div>
          <h2>Choose what to analyse</h2>
          <p>Each selected method is a task in the same run.</p>
        </div>
        {plans.length > 0 && <a className="button secondary small" href="#run-selection">Review {plans.length} selected <ArrowDown /></a>}
      </header>
      {(sampled.length > 0 || showOutput) && (
        <section className="composer-shared" aria-labelledby="composer-shared-heading">
          <h3 id="composer-shared-heading">Shared run settings</h3>
          <div className="method-fields">
            {sampled.length > 0 && (
              <NumberSetting label="Shared sample size" min={64} max={20_000} step={1} value={sampleSize}
                onChange={setSampleSize} aria-invalid={Boolean(sizeError)}
                help={<>
                  Default 1,000. Applies to {sampled.map(({ name }) => name).join(", ")}.
                  Each card shows its effective workload after method limits.
                </>} />
            )}
            {showOutput && (
              <SelectSetting label="Output for single-output methods" value={outputTarget}
                onChange={(event) => setOutputIndex(Number(event.target.value))}
                help={`Applies to ${scalar.map(({ name }) => name).join(", ")}.`}>
                {model.metadata.outputs.map(({ index, name }) => <option value={index} key={index}>{name}</option>)}
              </SelectSetting>
            )}
            {sizeError && <p className="method-note warning" role="alert">{sizeError}</p>}
          </div>
        </section>
      )}
      {choices.length > 0 ? (
        <div className="composer-catalog">
          {[
            { title: "Uncertainty and experiment design", methods: choices.filter(({ analysis }) => UNCERTAINTY_METHODS.has(analysis.key)) },
            { title: "Sensitivity and reliability", methods: choices.filter(({ analysis }) => !UNCERTAINTY_METHODS.has(analysis.key)) },
          ].map(({ title, methods }) => (
            <section className="composer-group" key={title}>
              <h3>{title}</h3>
              <div className="analysis-methods">
                {methods.map(({ analysis, reason }) => {
                  const plan = plans.find((item) => item.analysis.key === analysis.key);
                  const expanded = expandedKey === analysis.key && Boolean(reason || plan);
                  return (
                    <AnalysisMethodCard key={analysis.key} analysis={analysis} reason={reason}
                      selected={Boolean(plan)} expanded={expanded} hasSettings={METHODS_WITH_SETTINGS.has(analysis.key)}
                      summary={plan && `${plan.outputLabel} · ${plan.budget}`} errors={plan?.errors}
                      onSelect={(checked) => selectMethod(analysis.key, checked)} onExpand={() => toggleExpanded(analysis.key)}>
                      {expanded && plan && methodSettings(analysis.key)}
                    </AnalysisMethodCard>
                  );
                })}
              </div>
            </section>
          ))}
        </div>
      ) : catalog.isPending ? (
        <p className="composer-message" role="status">Loading analysis methods…</p>
      ) : (
        <div className="composer-message">
          <EmptyState title="Catalog unavailable" body="Retry to load the methods for this model." />
          <button type="button" className="button secondary" onClick={() => void catalog.refetch()}>Retry analysis catalog</button>
        </div>
      )}
      <section className="composer-review" id="run-selection" aria-labelledby="composer-review-heading">
        <div className="composer-review-heading">
          <div>
            <h3 id="composer-review-heading">Run selection</h3>
            <p>{plans.length ? `${plans.length} ${plans.length === 1 ? "task" : "tasks"} · seed 42` : "Choose a method to start."}</p>
          </div>
          <button type="button" className="button primary run-button" disabled={!plans.length || blocked || createRun.isPending}
            onClick={() => createRun.mutate({
              modelVersionId: model.id,
              ...(surrogateId ? { surrogateModelId: surrogateId } : {}),
              analyses: plans.map(({ analysis, config, outputTargets }) => ({ analysisKey: analysis.key, config, outputTargets })),
              seed: 42,
              accuracyProfile: "standard",
              idempotencyKey: crypto.randomUUID(),
            })}>
            <Play /> {createRun.isPending ? "Queuing…" : plans.length === 1 ? "Run analysis" : "Run analyses"}
          </button>
        </div>
        {plans.length > 0 && (
          <ul className="composer-plan">
            {plans.map(({ analysis, budget, outputLabel, errors }) => (
              <li key={analysis.key}>
                <a href={`#analysis-card-${analysis.key}`} onClick={() => setExpandedKey(analysis.key)}>{analysis.name}</a>
                <span>{outputLabel}</span>
                <span className={errors.length ? "composer-plan-error" : undefined}>{budget}</span>
              </li>
            ))}
          </ul>
        )}
        {blocked && <p className="method-note warning" role="status">{sizeError ? (
          <>Check the <a href="#composer-shared-heading">shared sample size</a> before running.</>
        ) : "Resolve the marked settings before running."}</p>}
        {createRun.error && <div className="error-banner" role="alert">{createRun.error.message}</div>}
      </section>
    </section>
  );
}
