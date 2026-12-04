# Dependency automation

Dependabot groups security and routine minor and patch updates for the active npm,
uv, GitHub Actions, and container dependencies. The OpenTURNS and OTMorris version
pins follow the [scientific evaluation process](openturns-sync/README.md).
The Docker Python minor remains pinned while the locked scientific packages lack
wheels for the next Python runtime. The historical Streamlit environment lives on
the archive branch.

Each pull request runs the required CI check and GitHub dependency review. Successful
Dependabot runs trigger a separate job that verifies the signed bot commits, exact
current head, and ecosystem file allowlist. That job uses GitHub's API from the
trusted default-branch workflow. GitHub enforces current-base status checks,
approvals, and signatures at squash merge time. Source changes, including
agent-authored changes, require the normal review process.

GitHub suppresses push workflows for merges made with the repository workflow token.
After merging, the bot dispatches CI for the new main SHA. CI tests that exact
revision, deploys it if still current, and checks production.

The merge job requests a fresh Dependabot rebase when another merge advances main.
A failed or conflicting update stays open for review. For a security
alert, inspect each resolved copy and verify the fixed range and relevant checks.
If a grouped update is held back, land a focused security fix or wait for a
compatible bot revision. GitHub closes fixed alerts after scanning the updated
default branch. Use the [Dependabot summary](https://github.com/MLegkovskis/UncertaintyCat/security/dependabot)
and the pull request checks to verify outstanding work.
