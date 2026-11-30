Status: active
Created: 2026-11-30
Updated: 2026-11-30

# Investigate DuckDB schema-diff column identity

## Scope
Reproduce or falsify ASCII-case-only drift through genuine catalog-backed `diff schema` and `migration plan` CLI invocations on current main. Reuse `tests/fixtures/duckdb_column_case` and its exact producer provenance. This ticket authorizes bounded investigation, not a speculative runtime correction.

## Non-goals
No inheritance changes, consolidation of intentionally preserved equivalent YAML entries, warehouse execution, dependency/support-policy changes, upstream contact, #468 action, credentials/permissions or manual release/publication.

## Acceptance Criteria
1. Record exact main/backlog/checks and automatic release validation/publication outcomes without dispatch.
2. Compare exact-type ASCII variants with actual adds/drops/type changes, punctuation/non-ASCII distinct names, default/explicit casing and rename modes through the supported CLI; inspect migration planning without executing generated SQL.
3. Preserve raw producer bytes and unrelated YAML; distinguish derived controls from original producer evidence. Do not silently select a donor from ambiguous equivalent YAML/catalog entries.
4. Bring actual reproduction and proposed narrow contract to parent before runtime edits. If falsified, record a bounded negative. If proven, independent review, appropriate tests, exact-head normal CI and post-main verification are required before closure.

## References
`.10x/specs/duckdb-column-case-comparison.md`; `.10x/specs/duckdb-literal-column-identifiers.md`; `.10x/specs/catalog-sync-relation-identity.md`; `.10x/knowledge/maintenance-roadmap.md`; `tests/fixtures/duckdb_column_case`; `src/dbt_osmosis/core/diff.py`; `src/dbt_osmosis/core/migration.py`; `src/dbt_osmosis/cli/main.py`.

## Assumptions
Parent-authorized investigation; existing literal/output and metadata-ownership contracts remain authoritative. DuckDB ASCII-insensitive physical identity is record-backed; the schema-diff outcome and correct treatment of ambiguous existing YAML need measurement before runtime activation.

## Journal
- Fresh authenticated inventory: zero issues, only excluded draft #468. Fetched remote main `e2448740f3c7fac15fda8574656124ab7336f505` after #492/#493 into isolated `osmosis-duckdb-diff-20261130`. Original and earlier worktrees preserved.
- Main Tests46453246967 has25success/1canaryskip; lint46453247152 passed. Automatic Release46458920271 tested-commit guard passed and candidate pytest is running at first observation; publication outcomes pending, no dispatch.
- Read root/core AGENTS and complete 10x skill. Existing #489 comparison contract explicitly excludes schema diff until separately reproduced; current diff uses literal keys by default and Unicode lowercased dictionary keys under explicit casing. Any new comparison must not consolidate equivalent YAML entries or invent a donor.

## Blockers
No environment blocker observed yet. Runtime implementation awaits actual CLI evidence and contract activation.

## Evidence
Pending actual consumer observations.

## Review
Pending independent review; no runtime edit.

## Retrospective
Pending.

### Executor investigation
- Read complete 10x/root/core instructions, referenced literal/case/final-sync specs, roadmap and genuine `duckdb_column_case` provenance. Reusing unedited catalog SHA256 `69544d999a32cff750105816bbf32289ca626d5b51418692bc9e35f886d2af4a`; no fixture regeneration or runtime edit.
- Prior temporary environments were absent. Created `/tmp/osmosis-diff-core12-env` with uv/Python3.12.8 and pinned Core1.12.7, dbt-duckdb1.11.1, dbt-adapters1.24.5, dbt-common1.39.0, DuckDB2.0.0, protobuf5.29.6. Installed current repo editable without dependency/lockfile edits. Test tooling pytest9.1.1/Ruff0.17.6/basedpyright1.40.2. Core's experimental parser dependency installation is not full-v2 producer evidence; default Core parser is used.
- `/tmp/osmosis-diff-probe.py` creates temporary copies of original project and unchanged catalog, sets exact known producer types and ASCII-variant YAML names for both aliased model and identified source, and invokes actual `python -m dbt_osmosis diff schema`/`migration plan` with disabled introspection. Initial sandbox calls exited1 before CLI startup because standard `~/.dbt-osmosis/logs/dbt-osmosis.log` write was restricted. No product observation from that attempt; log `/tmp/osmosis-diff-probe.log` and root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-diff-probe-bro8wlm3`.
- Retrying exact bounded probe with ordinary scoped local-runtime access; unchanged180s per subprocess, no warehouse/database execution or permission configuration change. Output `/tmp/osmosis-diff-probe-normal.log`. Four planned invocations: default diff, no-renames diff, default migration JSON plan, explicit-lower diff with one real non-ASCII-distinct type discrepancy. All invocations assert YAML bytes/mtime, raw catalog bytes and absent consumer DB. Runtime remains unchanged pending actual output.
- Actual ordinary-access pre-fix CLI succeeded on Core1.12.7. Evidence root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-diff-probe-ib0vuerf`, log `/tmp/osmosis-diff-probe-normal.log`. Seven known physical columns with exact producer types and only ASCII letter variants in YAML yield **24 false changes** with default rename detection: each aliased model and identified source reports5adds/5removals/2renames, including `ID`→`ÄID` and `Äid`→`id`. `--no-detect-column-renames` yields **28 false changes**,7adds/7removals per node. No schema actually changed; current case comparison sends equivalent identifiers into fuzzy matching.
- Actual `migration plan --output-format json` produces **24 unnecessary steps** from that same case-only discrepancy, including ADD/DROP/RENAME statements. SQL was inspected but never executed. Known migration relation-alias and literal SQL quoting behavior are separate boundaries; no executable/alias-aware migration guarantee is made here.
- Each successful invocation returns0 and preserves all input YAML bytes/mtime, genuine catalog bytes/hash and absent consumer database. JSON stdout can have dbt parser logs before the object; probe parses from the JSON object start rather than treating log-prefix noise as product behavior.
- `diff schema` does not expose the YAML document `--output-to-lower` CLI flag; that attempted invocation exits2 before execution. Correct explicit-case controls use node `meta.dbt-osmosis-options` via the existing setting resolver. This invocation error is not a schema-diff failure. Additional bounded controls are in `/tmp/osmosis-diff-controls.py` and `/tmp/osmosis-diff-controls.log`.
- Proposed narrow correction sent to owner before runtime edits: DuckDB-only ASCII matching for buckets unique on both YAML and catalog sides, retaining literal/exact maps for ambiguous buckets. Keep original result columns/report names and all other-adapter/rename/type rules. Do not fold a dict comprehension or collapse existing equivalent YAML entries. Parent activation pending while explicit-case/type controls finish.
- Correct node-configured explicit-casing controls completed, root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-diff-probe-wjpr95sn`, log `/tmp/osmosis-diff-controls.log`. With only `Äid` YAML type intentionally changed from physical INTEGER to VARCHAR, **both output-to-lower and output-to-upper report zero changes**, hiding a genuine type discrepancy by Unicode dictionary-key folding into the distinct `äID` VARCHAR donor. Default real-change control (one physical addition, one YAML-only removal, two real type discrepancies) instead reports28adds/removals and plans28steps, losing type categories behind ASCII name mismatches.
- Parent activated focused `.10x/specs/duckdb-schema-diff-identity.md` after actual CLI evidence. New unit regressions before runtime edit: **23failed,19passed,4CLIcases deselected in0.37s**, `/tmp/osmosis-diff-before-units.log`.
- Implemented DuckDB-only comparison-map alignment: count ASCII-equivalent YAML names and group physical catalog names, align YAML to physical spelling only where both counts are exactly1. Ambiguous buckets retain literal entries and exact pairs. Original result maps, normalization, case-output transformations, rename/type classification and other adapters remain unchanged. This prevents spurious fuzzy rename input without changing fuzzy heuristics.
- Existing fixture-backed default-case test explicitly used DuckDB; updated its expected case-only result to no drift and retained separate other-adapter default/explicit-case controls in the new unit tests. No protective other-adapter coverage removed. New tests retain non-ASCII types, punctuation, both-side ambiguity, exact donors with conflicting neighbors and reversed member order; actual CLI tests reuse raw fixture for diff and migration without SQL execution.
- Ruff check/format and git diff--check passed. Core1.12 full new-file run is active, `/tmp/osmosis-diff-core12.log`; no completed-pass claim yet. Runtime is stable for independent immutable review.

### Independent immutable implementation review
- Reviewer `diff_reviewer`, independent of implementation, reviewed immutable `f799747ded4c034cea08f7375e42af440781e817` against base `e2448740f3c7fac15fda8574656124ab7336f505`, the active schema-diff identity contract, earlier literal/case/catalog contracts, CLI and migration consumers, original fixture provenance and new/existing assertions. No executor tests were rerun.
- Findings: no critical, significant or minor implementation defect found. The runtime delta is DuckDB-only: it counts ASCII-equivalent YAML names, groups physical catalog keys, and aligns a YAML comparison key to the physical spelling only when both buckets contain exactly one entry. Ambiguous buckets retain literal keys and existing exact pairs; no map value is selected by insertion order. Original `SchemaDiffResult` column maps and literal normalization remain intact. The other-adapter comparison branch, type classification, fuzzy rename heuristic and migration generator are unchanged.
- Assertion audit: the new tests cover default/upper/lower settings, rename detection on/off, all seven genuine fixture names, ASCII letters within distinct non-ASCII names, punctuation, real additions/removals/type changes and physical spelling in type reports. Constructed ambiguity controls cover YAML-side, catalog-side and both-side conflicts, exact donors with contradictory neighbors, reverse order and original metadata/map preservation. They are explicitly not presented as physical DuckDB producer claims.
- Actual CLI regressions invoke both `diff schema` and `migration plan` using the unchanged original catalog, an aliased model and identified source, with introspection disabled. They assert no case-only changes/steps, retained real change categories and non-ASCII type discrepancies, YAML bytes/mtime and raw catalog preservation, and absence of the consumer database. The existing default-case test was specifically DuckDB-backed; replacing its old false-drift expectation is the intended contract change, with PostgreSQL/Trino/BigQuery default and explicit-case controls retained separately.
- Verdict: **pass** for the immutable implementation and regression design. Passing local baseline runs, full exact-head CI and post-main verification remain execution/integration gates; this review does not claim pending runs succeeded.
- Residual risk: no migration SQL is executed or certified. Existing migration alias targeting and literal SQL quoting, fuzzy matching of genuinely unmatched names, contradictory pre-existing YAML reconciliation, inheritance and broader adapter/engine compatibility remain outside this patch. Explicit casing no longer collapses distinct DuckDB physical identities inside diff comparison; output spelling policy itself is unchanged.
