Status: active
Created: 2026-11-30
Updated: 2026-11-30

# basedpyright-491
## Scope
Validate and coherently adopt basedpyright <1.41 from PR #491, preserving bot attribution and a lock actually resolving 1.40.x.
## Non-goals
No #468, runtime support expansion, warehouse activity, external upstream contact, release dispatch or publishing, credentials or permissions changes. Do not repeat previously denied operations.
## Acceptance Criteria
Inspect upstream primary notes and Python/Node support. Prove actual installed 1.40.x, run repository basedpyright command plus local task test entry point (record matrix limits precisely), compare baseline if diagnostics regress. Do not merely test old lock.
Separate draft replacement if corrections needed. Minimal diff; independent review and exact-head CI on current main required before merge. Integrate separately; journal exact installed versions, commands, failures, boundaries and final disposition.
## References
AGENTS.md; Taskfile.yml; pyproject.toml; .github/workflows; .10x/tickets/2026-11-16-python-tooling-refresh.md (historical evidence, not active authority).
## Assumptions
User-ratified: standing maintenance ownership permits routine fixes, draft PR and validated merge. Current main observed 44b89f2. Existing source defines supported environments and commands.
## Journal
Parent inspected PR: only two pyproject declaration changes; lock and developer commands require audit.
## Blockers
Validation and independent review pending.
## Evidence
Pending executor observations.
## Review
Pending independent reviewer.
## Retrospective
Pending.

## Execution observations (2026-11-30)
- Isolated worktree basedpyright-nov30, branch maint/basedpyright-nov30, base 44b89f2. Fetched original #491 exact 56c2a1b10c93a06a39f1462ef3320650b1772dbe and cherry-picked as 617547d, preserving Dependabot author. Initial object lookup failed before fetch (no mutation); fetched explicitly and continued.
- Upstream primary release notes: https://github.com/DetachHead/basedpyright/releases/tag/v1.40.0 drops EOL Python 3.8/3.9 package support, compatible with repository >=3.10,<3.14. v1.40.1 incorporates Pyright 1.1.414 and docstring display fixes; v1.40.2 fixes browser npm typeshed packaging and adds Python3.15 builtin docstrings. No repository runtime support expansion.
- Upstream v1.40.0 pyproject requires Python>=3.10 and nodejs-wheel-binaries>=20.13.1; npm package engines node>=14. Local installed1.40.2 metadata confirms Python>=3.10 / nodejs-wheel-binaries>=20.13.1; locked bundled Node24.14.0 satisfies it. Sources: https://raw.githubusercontent.com/DetachHead/basedpyright/v1.40.0/pyproject.toml and https://raw.githubusercontent.com/DetachHead/basedpyright/v1.40.0/packages/pyright/package.json .
- `uv lock --upgrade-package 'basedpyright>=1.40,<1.41'` resolved182 packages. Diff contains only basedpyright1.39.4->1.40.2 artifacts and two root requirement metadata updates. `uv sync --extra dev --extra openai --extra duckdb` passed. Installed Python3.13.14, basedpyright1.40.2/Pyright1.1.414, nodejs-wheel-binaries24.14.0, dbt-core1.10.20, dbt-duckdb1.10.0.
- `.venv/bin/basedpyright --outputjson` analyzed39 files, 0 errors,2027 warnings (3.575s); raw /tmp/basedpyright-nov30-locked.json. Native exit1 reflects warnings; repository Taskfile explicitly gates errorCount only, unchanged. No regression fix indicated.
- Canonical `task test` launched unchanged; log /tmp/basedpyright-nov30-task-test.log. Uses fresh pip resolution in14 environments, not lock installs. First Python3.10/Core1.8 cell passed typecheck and reached pytest. Full completion not yet claimed.
- Original #491 lint job141092651216 raw log confirms basedpyright pre-commit hook failed because files were modified, with0 errors/2027 warnings. The uv-run hook refreshes stale lock metadata; no demonstrated source regression. Raw log /tmp/basedpyright491-original-lint.log; source https://github.com/z3z1ma/dbt-osmosis/actions/runs/46181751869/job/141092651216 .
- Fresh first task-test environment metadata explicitly confirms Python3.10.20,basedpyright1.40.2,nodejs-wheel-binaries24.19.0,dbt-core1.8.10,dbt-duckdb1.8.4. Typecheck0 errors2027 warnings. Locked environment and fresh matrix legitimately resolve different compatible Node versions.
- Retrospective so far: pre-commit marks lock auto-refresh as a hook failure even when typecheck succeeds; inspect raw job logs before assuming new diagnostics. Keep actual checker version evidence for both locked and fresh pip paths.
