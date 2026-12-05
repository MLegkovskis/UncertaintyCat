# OpenTURNS 1.28 release and design review

The stable pair reviewed on 5 December 2026 is OpenTURNS 1.28 and OTMorris 0.21.
The Linux wheels use the stable Python ABI. The same lock resolves on the 3.12 CI
interpreter and 3.14 compute interpreter. OTMorris 0.21 declares an exact dependency on
OpenTURNS 1.28. The development-branch inspection is recorded separately in [state.json](state.json).
[OpenTURNS release](https://github.com/openturns/openturns/tree/dd883c7bdea2ffd2104398060d0a4b2b8c51034d)
· [OpenTURNS package](https://pypi.org/project/openturns/1.28/)
· [OTMorris package](https://pypi.org/project/otmorris/0.21/)

## Compatibility evidence

The same fixed-seed configurations ran on OpenTURNS 1.27.post1 with OTMorris 0.20.post1 and on
the candidate pair. The Sobol two-input and Ishigami payloads, eight-input HSIC, direct
propagation and expectation convergence matched exactly in this comparison. OTMorris's
20-input effect table and retained-candidate decisions matched, with the expected module
version change in provenance. The four-input Beam ANCOVA and GPR fits agreed to rounding
precision on the reported accuracy measures. On the analytic eight-input PCE case, the
selected basis contained eight terms on the former release and four on the candidate,
with hold-out RMSE below 3e-15 on both. Version-specific evidence is retained because
selection and floating-point results can change. Old PCE and GPR XML artifacts were each
created on 1.27.post1 and used to execute a new propagation run on 1.28.

Explicit approximate artifacts keep their original version and hash. Opening a historical
report uses its stored result, including its original engine. An exact rerun through a
different engine or plugin is rejected before quota or queue admission. The report links
to a new-run composer for the same model. Candidates validated on a former engine can be
reviewed and rebuilt as a new candidate before promotion.

## Design admission

| Case | Count at the starting settings |
| --- | --- |
| One-input Sobol | 3,072 evaluations at 1,024 base points |
| Two-input Sobol | 4,096 evaluations with or without pairwise effects |
| Ishigami Sobol | 5,120 evaluations or 8,192 with pairwise effects |
| 64-input Sobol | 31,218 evaluations at 473 base points. The next base size is rejected |
| Three-input PCE | Degree 3, 20 candidate terms, 256 training and 256 hold-out points |
| 20-input PCE | Degree 2, 231 candidate terms, 462 training and 256 hold-out points |
| 64-input PCE | Degree 1, 65 candidate terms, 256 training and 256 hold-out points |
| One-input Morris | Nine distinct six-level trajectories, 18 evaluations |
| 128-input Morris | Ten starting trajectories, 1,290 evaluations. The design envelope admits at most 30 |

Saltelli design counts derive from OpenTURNS' generated A, B, and mixed blocks. The
two-input special case reuses the mixed blocks to calculate the interaction. The base
sample is now an independent control and pairwise effects are explicitly requested.
The limits on generated rows and input cells bound the application design. A costly
user model can still take longer than the Sandbox deadline.
[Sobol design implementation](https://github.com/openturns/openturns/blob/dd883c7bdea2ffd2104398060d0a4b2b8c51034d/lib/src/Uncertainty/Algorithm/Sensitivity/SobolIndicesExperiment.cxx)

The PCE basis count includes the constant and every term through the chosen total
degree. An independently enumerated test checks the term count, and the fit checks it
against the actual OpenTURNS basis. The UI and Worker reject candidate bases above 512
terms and training matrices above 1,048,576 cells. Dense fits also need more training
observations than terms. Training and hold-out evaluations use separate fixed random
streams. The hold-out score assesses the approximation on draws from the stated input
law. Rare-event or safety-critical uses need error evidence in the relevant tails.
[OpenTURNS functional chaos](https://openturns.github.io/openturns/1.28/user_manual/_generated/openturns.FunctionalChaosAlgorithm.html)

OTMorris requires distinct trajectories. At a one-dimensional grid's zero starting point,
only the increasing move is available. The other eligible starts allow either direction.
For higher dimensions OTMorris enforces its own constructor limit, and the app additionally
bounds the grid's total input cells. Source marginals are constructed once per column and
used for the same probability-space quantile transform throughout the design. The exact
trajectory count, cutoff and effects are retained. A derived version uses the retained
input marginals from the direct source model and requires explicit fixed values.
[OTMorris grid implementation](https://github.com/openturns/otmorris/blob/76e462b732535e7b119a8c1d2ca9457d4b323c45/lib/src/MorrisExperimentGrid.cxx)

Resource oracles, acceptance boundaries, and benchmark references are retained in the
[Sobol](evidence/sobol.json), [PCE](evidence/pce.json), and [Morris](evidence/morris.json) manifests.
Sobol and PCE advance to 2.1.0 and Morris to 2.2.0, all with result schema 1.0.0. All 24 executable reference models passed
on the upgraded pin. New 1.28 capabilities such as QuantileConfidence need a distinct
user workflow and benchmark before being exposed.
