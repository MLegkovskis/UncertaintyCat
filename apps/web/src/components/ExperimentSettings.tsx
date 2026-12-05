import {
  INPUT_DESIGN_DEFAULTS,
  MINIMUM_INPUT_DESIGN_POINTS,
  type InputDesignConfig,
  type QuantileConfidenceConfig,
} from "@uncertaintycat/contracts";

import { NumberSetting, SelectSetting } from "./ComposerFields";

const sobolSizes = [16, 32, 64, 128, 256];
const percent = (fraction: number) => Number((100 * fraction).toFixed(6));

export function QuantileSettings({ config, onChange, maximum }: {
  config: QuantileConfidenceConfig;
  onChange: (config: QuantileConfidenceConfig) => void;
  maximum: number;
}) {
  return (
    <div className="method-fields">
      <NumberSetting label="Population percentile (%)" min={0.01} max={99.99} step={0.01}
        value={percent(config.probability)}
        onChange={(value) => onChange({ ...config, probability: value / 100 })}
        help="99 targets the response value that 99% of the population falls at or below." />
      <NumberSetting label="Confidence level (%)" min={50} max={99.99} step={0.01}
        value={percent(config.confidence)}
        onChange={(value) => onChange({ ...config, confidence: value / 100 })}
        help="95 is the default coverage target for the calculated bound." />
      <SelectSetting label="Confidence bound" value={config.bound}
        onChange={(event) => onChange({ ...config, bound: event.target.value as typeof config.bound })}
        help="Choose an upper bound for a conservative high estimate of the percentile.">
        <option value="upper">Upper bound</option>
        <option value="lower">Lower bound</option>
        <option value="two_sided">Two-sided interval</option>
      </SelectSetting>
      <SelectSetting label="Quantile action" value={config.plan_only ? "plan" : "estimate"}
        onChange={(event) => onChange({ ...config, plan_only: event.target.value === "plan", sample_size: null })}
        help="Plan sample size to get the OpenTURNS minimum with zero model evaluations.">
        <option value="estimate">Estimate confidence bounds</option>
        <option value="plan">Plan sample size</option>
      </SelectSetting>
      {!config.plan_only && (
        <NumberSetting label="Independent samples" min={1} max={maximum} step={1} placeholder="Automatic minimum"
          value={config.sample_size}
          onChange={(value) => onChange({ ...config, sample_size: Number.isNaN(value) ? null : value })}
          help={`Leave blank to use the OpenTURNS minimum. This model allows up to ${maximum.toLocaleString()} samples.`} />
      )}
    </div>
  );
}

export function InputDesignSettings({ config, onChange, maximum }: {
  config: InputDesignConfig;
  onChange: (config: InputDesignConfig) => void;
  maximum: number;
}) {
  return (
    <div className="method-fields">
      <SelectSetting label="Input design method" value={config.method} onChange={(event) => {
        const method = event.target.value as typeof config.method;
        const size = method === "sobol" && !sobolSizes.includes(config.sample_size)
          ? INPUT_DESIGN_DEFAULTS.sample_size : config.sample_size;
        onChange({ method, sample_size: size });
      }} help="Latin hypercube stratifies each input. Shifted Sobol uses a low-discrepancy sequence.">
        <option value="lhs">Randomized Latin hypercube</option>
        <option value="sobol">Randomly shifted Sobol</option>
      </SelectSetting>
      {config.method === "sobol" ? (
        <SelectSetting label="Design points" value={config.sample_size}
          onChange={(event) => onChange({ ...config, sample_size: Number(event.target.value) })}
          help="Choose a power of two within the model's design limit.">
          {sobolSizes.filter((size) => size <= maximum).map((size) => <option value={size} key={size}>{size}</option>)}
        </SelectSetting>
      ) : (
        <NumberSetting label="Design points" min={MINIMUM_INPUT_DESIGN_POINTS} max={maximum} step={1}
          value={config.sample_size} onChange={(value) => onChange({ ...config, sample_size: value })}
          help={`Choose up to ${maximum.toLocaleString()} points. All coordinates are saved for CSV export.`} />
      )}
    </div>
  );
}
