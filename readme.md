# UncertaintyCat

UncertaintyCat is an independently developed, open-source tool for uncertainty, sensitivity and reliability analysis in a browser. It uses OpenTURNS numerical methods and keeps the model, assumptions and results together. The optional AI report assistant explains saved results with links to numerical evidence. [UncertaintyCat](https://uncertaintycat.com) · [OpenTURNS](https://openturns.github.io/openturns/latest/)

The public site serves three synthetic studies in ordinary HTML, with figures and downloadable data for Sobol sensitivity, cantilever beam reliability and calibration. Authentication through Cloudflare is required to access application models, catalogs, datasets, studies, computation and reports. [Plain-text guide](https://uncertaintycat.com/llms.txt)

## Current capabilities

- Immutable Python and symbolic-builder model versions with exact source hashes, deterministic assessment, lineage, and OpenTURNS provenance.
- Twenty-four hash-checked reference models available inside authenticated workspaces.
- Eighteen versioned analysis methods, including full Sobol sensitivity, rank-based first-order screening, Morris, FAST, HSIC, dependent-input ANCOVA, expectation convergence, reliability, calibration, and surrogate modelling.
- Multi-output propagation and exploration with explicit output targeting for scalar methods.
- D1-backed studies, datasets, runs, task state, reports, quotas, model explanations, and report conversations.
- An owner-only operations dashboard with near-real-time D1 snapshots of users, projects, runs, method health, failed work, and stale tasks; private scientific payloads remain excluded.
- R2-backed immutable model source, private uploaded data, promoted model-based surrogates, and retained data-driven OpenTURNS Gaussian-process artifacts.
- Queue-driven, idempotent computation in isolated Cloudflare Sandbox containers with retry, cancellation, and partial-result handling.
- Apache ECharts reports with exact data fallbacks, direct browser PDF downloads, ZIP/JSON/CSV exports, and authenticated read-only share links.
- Study-scoped distribution fitting, deterministic calibration with held-out validation and saved fitted models, explicit Morris-derived model versions, promoted PCE/GPR surrogates, and reliability guidance.
- Exact population quantile confidence bounds with sample-size planning, and reusable Latin hypercube and shifted Sobol operating designs with CSV export.
- OpenAI GPT-6.1 Terra for optional Model Understanding and report conversations grounded in bounded, persisted OpenTURNS results.
- OpenTURNS release discovery, pinned scientific evidence, and lightweight CI that automatically deploys successful `main` revisions.

## Product workflow

Authenticated users land on a single project index. Creating a project opens its overview; models, direct analyses, dimensionality reduction, calibration, surrogate construction, distribution fitting, and previous runs then remain visibly scoped to that project. A new model combines the 24 reference models and the editable Python model into one authoring surface; the model name starts blank, and choosing a reference loads both its name and source unless the name was already edited manually. The Guided Builder compiles its named formulas and distributions into an OpenTURNS [`SymbolicFunction`](https://openturns.github.io/openturns/latest/user_manual/_generated/openturns.SymbolicFunction.html).

`Validate & Assess` performs isolated sample evaluation and records a deterministic next-step route:

- direct analysis when the measured projection makes repeated model evaluation practical;
- Dimensionality Reduction Studio for models with at least 15 inputs, using OTMorris screening; or
- Surrogate Studio when 1,000 direct evaluations project above five seconds and baseline surrogate eligibility is established.

The threshold decision is versioned numerical metadata, not an AI decision. The workspace unlocks applicable analyses after OpenTURNS validation. Model Understanding is an optional AI brief. A retained validated model can be used directly for another analysis in the same project. Direct analysis intentionally excludes calibration, Morris, PCE, and GPR: those methods live in dedicated project studios. The direct composer includes bounded target-domain HSIC controls for asking which inputs are associated with a scalar output entering an explicit critical region; reports distinguish that screen from event probability and causal influence. Calibration Studio treats selected continuous model inputs as unknown constant parameters, conditions on named observed explanatory inputs and one observed output, and uses bounded OpenTURNS nonlinear least squares. A reduced model or promoted surrogate then offers two explicit, provenance-preserving handoffs: start another analysis in the current project, or copy the model (and surrogate artifact when applicable) into a new project.

Surrogate Studio accepts either a saved model with a declared input distribution or empirical rows containing paired inputs and outputs. The latter path fits and validates an OpenTURNS Gaussian-process regression model, retains its XML artifact in R2, and makes clear that an input distribution must still be defined before uncertainty propagation or sensitivity analysis. Distribution Fitting includes a meaningful simply-supported-beam sample (`E`, `F`, `L`, `I`) for exploration.

After calibration, open the run report and supply a separate CSV under **Use this fitted model**. The columns must match the fit, though column order may differ. The app verifies the fitted executable against the retained fit, scores the held-out rows, and saves a new model version with fixed estimates and the parent marginal distribution of the operating inputs. Use that version for propagation or reliability. The report retains the holdout diagnostics and offers a JSON download.

Each project lists original, reduced, calibrated and surrogate models with their lineage and validation evidence. On a saved Morris reduction, choose **Compare with parent** to evaluate both versions on one set of operating points. Use a seeded draw from the parent input law or supply a CSV. Add a tolerance or event threshold to inspect where the predictions would lead to different decisions.

The catalog calls generic random-sampling output analysis **Uncertainty Propagation**, not “Monte Carlo analysis.” Monte Carlo is its sampling design. OpenTURNS expectation convergence remains a separate method with a distinct stopping criterion and convergence evidence.

In the run composer, selecting an analysis opens any dedicated settings inside its card. Unavailable methods open the validation reason in the same place. **Shared run settings** name the selected methods that use each input, and **Run selection** shows the output and effective workload for each task. Enter the engineering failure threshold explicitly for reliability analysis.

## Architecture

```text
React/Vite web  ->  Hono Worker API  ->  D1 metadata
                         |           ->  R2 sources and artifacts
                         |           ->  Queue task lifecycle
                         |           ->  Selected AI provider narrative
                         v
                 Cloudflare Sandbox  ->  uncertaintycat_core  ->  OpenTURNS
```

The stable numerical extension point is `uncertaintycat_core.plugins.base.AnalysisPlugin`. Plugins declare strict configuration, applicability, assumptions, resource class, implementation version, and a common JSON-safe result envelope. The Worker and UI consume the catalog rather than importing algorithm-specific code.

Read [Architecture](docs/ARCHITECTURE.md), [operations](docs/OPERATIONS.md), [plugin development](docs/ANALYSIS_PLUGIN_GUIDE.md), [security](docs/SECURITY.md), [scientific validation](docs/SCIENTIFIC_VALIDATION.md), [testing](docs/TESTING.md), [deployment](docs/DEPLOYMENT.md), and the [dependency automation trust model](docs/DEPENDENCY_AUTOMATION.md). The upstream evaluation procedure is in the [OpenTURNS synchronization guide](docs/openturns-sync/README.md); use its [canonical scheduled ChatGPT prompt](docs/openturns-sync/CHATGPT_SCHEDULED_FEATURE_PROMPT.md) for the twice-weekly, pull-request-based capability workflow. Repository-wide agent rules are in [AGENTS.md](AGENTS.md).

## Quality gates

Prerequisites are Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22, and npm. Node 22 is pinned in both `.nvmrc` and `.node-version` so compatible version managers and agent environments resolve the same runtime. Use the package commands below when changing the numerical core or Worker.

```bash
uv sync --frozen --extra dev
npm ci
npm run check:examples
npm run check:catalog
npm run typecheck
npm run test:ts
npm run build
uv run ruff format --check uncertaintycat_core services tests test_all_examples.py
uv run ruff check uncertaintycat_core services tests test_all_examples.py
uv run mypy uncertaintycat_core services
uv run pytest
uv run python test_all_examples.py
```

Core suites cover reference models, numerical benchmarks, and private compute contracts. The deployment verifies the exact live revision and a representative unauthenticated API boundary. Exercise affected operator journeys manually in the browser.

## Model contract

Executable source defines exactly the OpenTURNS objects `model` and `problem`:

```python
import openturns as ot

model = ot.SymbolicFunction(["x1", "x2"], ["x1 + x2^2"])
model.setOutputDescription(["response"])
problem = ot.JointDistribution([ot.Normal(), ot.Uniform(-1.0, 1.0)])
problem.setDescription(["normal_input", "uniform_input"])
```

AST preflight provides useful feedback; it is not a security boundary. User-authored Python is executed only after authentication and inside the isolation controls described in [docs/SECURITY.md](docs/SECURITY.md).

## Delivery

The CI workflow checks each push to `main` and deploys the exact checked revision when it is still current. It applies forward-only D1 migrations and reuses a compute image when its inputs match an image already in Cloudflare's registry. The production smoke check verifies the revision and confirms that a private API requires authentication.

Historical Streamlit source is available on `main_bk_2026_Aug`. The advertised Streamlit URLs serve relocation notices from their own branches.

Projects can be permanently deleted only after typing the exact project name. Deletion removes the project's D1 graph and its private R2 model, dataset, and surrogate artifacts; it does not weaken account-wide quota records.

## License

MIT. See [LICENSE](LICENSE).
