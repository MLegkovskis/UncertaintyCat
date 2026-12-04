# Verification

CI checks TypeScript, the web bundle, the reference catalog, scientific evidence
manifests, and focused compute and UI configuration contracts. Pull requests
also run GitHub dependency review.

Use the broader suites locally when changing their layers.

```bash
npm ci
uv sync --locked --extra dev --python 3.12
npm run check:examples
npm run check:catalog
npm run check:scientific-change
npm run typecheck
npm run test:ts
npm run build
uv run pytest
uv run python test_all_examples.py
```

The scientific evidence command runs the declared benchmarks against the pinned
OpenTURNS version. New or changed plugins need an independent resource oracle, the
first rejected configuration, and evidence that UI defaults fit the core limits.

Exercise affected operator journeys in an authenticated browser. Use a named
disposable project and synthetic input data for production exercises. Check that
the resulting model, run, report, and export survive reload and reference the same
immutable inputs. See [Deployment](DEPLOYMENT.md) for release and rollback checks.
