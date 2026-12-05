import type { ModelAssessment } from "@uncertaintycat/contracts";

import { ANALYSIS_DEFAULTS, type ReliabilityConfig, type ReliabilityMethod, type TargetHsicConfig } from "../analysisConfig";
import { NumberSetting, SelectSetting } from "./ComposerFields";

type PilotOutput = ModelAssessment["profile"]["pilot_outputs"][number];
export type ReliabilityDraft = Required<ReliabilityConfig>;

export const reliabilityLabels: Record<ReliabilityMethod, string> = {
  FORM: "FORM",
  SORM: "SORM",
  MONTE_CARLO: "Monte Carlo",
  DIRECTIONAL_SAMPLING: "Directional sampling",
  SUBSET_SAMPLING: "Subset sampling",
};

export function usesReliabilityPrecision(method: ReliabilityMethod) {
  return method === "MONTE_CARLO" || method === "DIRECTIONAL_SAMPLING";
}

function PilotRange({ pilot, threshold, target = false }: { pilot: PilotOutput | undefined; threshold: number; target?: boolean }) {
  if (!pilot) return null;
  const outside = threshold < pilot.minimum || threshold > pilot.maximum;
  return (
    <p className={`method-note${outside ? " warning" : ""}`}>
      <strong>Validation pilot</strong> {pilot.minimum.toPrecision(4)} to {pilot.maximum.toPrecision(4)} observed.
      {outside && (target
        ? " The threshold is outside this range. The analysis needs samples on both sides."
        : " The threshold is outside this range. Estimating a rare event may need more sampling.")}
    </p>
  );
}

export function ReliabilitySettings({ config, onChange, pilot, subsetReason }: {
  config: ReliabilityDraft;
  onChange: (config: ReliabilityDraft) => void;
  pilot: PilotOutput | undefined;
  subsetReason: string | undefined;
}) {
  const subset = config.method === "SUBSET_SAMPLING";
  const directional = config.method === "DIRECTIONAL_SAMPLING";
  const cap = subset ? 50_000 : 2_000_000;
  const capHelp = directional
    ? "Caps sampled directions. Root searches can use extra model evaluations."
    : subset
      ? "Caps model evaluations across complete populations."
      : config.method === "MONTE_CARLO"
        ? "Caps Monte Carlo draws. The run can stop at its precision target."
        : "Caps model calls in the design-point search.";

  return (
    <div className="method-fields">
      <SelectSetting label="Failure event" value={config.operator}
        onChange={(event) => onChange({ ...config, operator: event.target.value as ReliabilityConfig["operator"] })}>
        <option value=">">Output &gt; threshold</option>
        <option value=">=">Output ≥ threshold</option>
        <option value="<">Output &lt; threshold</option>
        <option value="<=">Output ≤ threshold</option>
      </SelectSetting>
      <NumberSetting label="Failure threshold" step="any" value={config.threshold} placeholder="Enter your limit"
        onChange={(threshold) => onChange({ ...config, threshold })} help="Enter the engineering limit in the selected output's units." />
      <PilotRange pilot={pilot} threshold={config.threshold} />
      <SelectSetting label="Reliability method" value={config.method}
        onChange={(event) => onChange({ ...config, method: event.target.value as ReliabilityMethod })}
        help="FORM and SORM approximate the event locally. Simulation methods estimate it from samples.">
        <option value="FORM">FORM · local approximation</option>
        <option value="SORM">SORM · curvature approximation</option>
        <option value="MONTE_CARLO">Monte Carlo simulation</option>
        <option value="DIRECTIONAL_SAMPLING">Directional sampling</option>
        <option value="SUBSET_SAMPLING" disabled={Boolean(subsetReason)}>Subset sampling</option>
      </SelectSetting>
      <NumberSetting label={directional ? "Maximum directions" : "Maximum evaluations"} min={100} max={cap} step={1}
        value={config.maximum_evaluations}
        onChange={(maximum_evaluations) => onChange({ ...config, maximum_evaluations })}
        help={`Default ${ANALYSIS_DEFAULTS.reliabilityEvaluations.toLocaleString()}. ${capHelp}`} />
      {usesReliabilityPrecision(config.method) && (
        <NumberSetting label="Target relative standard error (%)" min={0} max={100} step="any"
          value={Number((config.target_coefficient_of_variation * 100).toFixed(8))}
          onChange={(value) => onChange({ ...config, target_coefficient_of_variation: value / 100 })}
          help="Default 5% of the estimated failure probability. Smaller targets usually need more sampling." />
      )}
      {subsetReason && <p className="method-note"><strong>Subset sampling unavailable</strong> {subsetReason}</p>}
      {subset && (
        <>
          <NumberSetting label="Samples per subset level" min={100} max={5_000} step={10}
            value={config.subset_sample_size} onChange={(subset_sample_size) => onChange({ ...config, subset_sample_size })}
            help="Use 100–5,000 samples in multiples of 10, within the total evaluation limit." />
          <p className="method-note">OpenTURNS uses up to ten complete populations. It reports an estimate when it reaches your threshold. The uncertainty interval is approximate.</p>
        </>
      )}
    </div>
  );
}

export function TargetHsicSettings({ config, onChange, pilot }: {
  config: TargetHsicConfig;
  onChange: (config: TargetHsicConfig) => void;
  pilot: PilotOutput | undefined;
}) {
  return (
    <div className="method-fields">
      <SelectSetting label="Target region" value={config.operator}
        onChange={(event) => onChange({ ...config, operator: event.target.value as TargetHsicConfig["operator"] })}>
        <option value=">=">Output at or above threshold</option>
        <option value="<=">Output at or below threshold</option>
      </SelectSetting>
      <NumberSetting label="Target threshold" step="any" value={config.threshold}
        onChange={(threshold) => onChange({ ...config, threshold })}
        help="Start at the pilot mean or enter your limit in the selected output's units." />
      <PilotRange pilot={pilot} threshold={config.threshold} target />
      <NumberSetting label="Permutation replicates" min={0} max={100} step={1} value={config.permutations}
        onChange={(permutations) => onChange({ ...config, permutations })}
        help="100 is the default. More replicates cost more. Use zero to omit the permutation p-value." />
    </div>
  );
}
