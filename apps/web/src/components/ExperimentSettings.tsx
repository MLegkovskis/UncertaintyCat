import {
  INPUT_DESIGN_DEFAULTS,
  MINIMUM_INPUT_DESIGN_POINTS,
  type InputDesignConfig,
  type QuantileConfidenceConfig,
} from "@uncertaintycat/contracts";

const numberField = (value: number | null | undefined) => value != null && Number.isFinite(value) ? value : "";
const percentField = (fraction: number) => numberField(Number((100 * fraction).toFixed(6)));
const sobolSizes = [16, 32, 64, 128, 256];

export function QuantileSettings({ config, onChange, maximum }: {
  config: QuantileConfidenceConfig;
  onChange: (config: QuantileConfidenceConfig) => void;
  maximum: number;
}) {
  return (
    <section className="analysis-settings experiment-settings" aria-labelledby="quantile-settings-heading">
      <h4 id="quantile-settings-heading">Output quantile confidence settings</h4>
      <label>
        <span>Population percentile</span>
        <input type="number" min="0.01" max="99.99" step="0.01" value={percentField(config.probability)}
          onChange={(event) => onChange({ ...config, probability: event.target.valueAsNumber / 100 })} />
      </label>
      <label>
        <span>Confidence (%)</span>
        <input type="number" min="50" max="99.99" step="0.01" value={percentField(config.confidence)}
          onChange={(event) => onChange({ ...config, confidence: event.target.valueAsNumber / 100 })} />
      </label>
      <label>
        <span>Confidence bound</span>
        <select value={config.bound}
          onChange={(event) => onChange({ ...config, bound: event.target.value as typeof config.bound })}>
          <option value="upper">Upper bound</option>
          <option value="lower">Lower bound</option>
          <option value="two_sided">Two-sided interval</option>
        </select>
      </label>
      <label>
        <span>Quantile action</span>
        <select value={config.plan_only ? "plan" : "estimate"}
          onChange={(event) => onChange({ ...config, plan_only: event.target.value === "plan", sample_size: null })}>
          <option value="estimate">Estimate confidence bounds</option>
          <option value="plan">Plan sample size</option>
        </select>
      </label>
      {!config.plan_only && <label>
        <span>Independent samples</span>
        <input type="number" min="1" max={maximum} step="1" placeholder="Automatic minimum"
          value={numberField(config.sample_size)} aria-describedby="quantile-sample-help"
          onChange={(event) => onChange({ ...config, sample_size: event.target.value === "" ? null : event.target.valueAsNumber })} />
      </label>}
      <p className="muted-copy" id="quantile-sample-help">
        {config.plan_only
          ? "OpenTURNS calculates the minimum without evaluating any analysis samples."
          : `Leave samples blank to use the OpenTURNS minimum. This model can run up to ${maximum.toLocaleString()} independent samples.`}
      </p>
    </section>
  );
}

export function InputDesignSettings({ config, onChange, maximum }: {
  config: InputDesignConfig;
  onChange: (config: InputDesignConfig) => void;
  maximum: number;
}) {
  return (
    <section className="analysis-settings experiment-settings" aria-labelledby="input-design-settings-heading">
      <h4 id="input-design-settings-heading">Space-filling input design settings</h4>
      <label>
        <span>Input design method</span>
        <select value={config.method} onChange={(event) => {
          const method = event.target.value as typeof config.method;
          const size = method === "sobol" && !sobolSizes.includes(config.sample_size)
            ? INPUT_DESIGN_DEFAULTS.sample_size : config.sample_size;
          onChange({ method, sample_size: size });
        }}>
          <option value="lhs">Randomized Latin hypercube</option>
          <option value="sobol">Randomly shifted Sobol</option>
        </select>
      </label>
      <label>
        <span>Design points</span>
        {config.method === "sobol" ? (
          <select value={config.sample_size} onChange={(event) => onChange({ ...config, sample_size: Number(event.target.value) })}>
            {sobolSizes.filter((size) => size <= maximum).map((size) => <option value={size} key={size}>{size}</option>)}
          </select>
        ) : (
          <input type="number" min={MINIMUM_INPUT_DESIGN_POINTS} max={maximum} step="1"
            value={numberField(config.sample_size)}
            onChange={(event) => onChange({ ...config, sample_size: event.target.valueAsNumber })} />
        )}
      </label>
      <p className="muted-copy">The report retains every point in physical input units for CSV export. This design evaluates zero operating points.</p>
    </section>
  );
}
