Status: active
Created: 2026-12-02
Updated: 2026-12-02

# Core 1.12.8 compatibility and bounded migration targeting audit

## Scope
First validate newly released Python dbt Core 1.12.8 against current git main, using the existing supported latest-stable lane contract and actual local DuckDB CLI. Only after that gate, reproduce or falsify logical-name versus physical-alias/identifier targeting in offline migration plan output. This ticket authorizes isolated installation, local fixtures and generated SQL inspection; no runtime patch is authorized until a reproduced contract is activated by the parent.

## Non-goals
No dependency-bound or support-policy change, prerelease workflow change, #468 action, real warehouse, SQL migration execution, cloud, credentials, permissions, upstream contact, release/tag/manual workflow dispatch or publishing. Full dbt/dbt-oss 2.x artifact consumers remain separate from Core Python API compatibility. Do not broaden SQL quoting changes without independent evidence.

## Acceptance Criteria
1. Record exact fresh main, installed Python/Core/adapter versions, source checkout path and dependency consistency. Exercise existing stable compatibility lane assertions/typecheck/parse/import/CLI and pytest with Core exactly1.12.8; record failures honestly and bounded retries only for demonstrated environment faults.
2. Exercise real local DuckDB dbt and osmosis CLI from safe temporary original/copied fixtures, preserve tracked fixtures and dependency files.
3. Inspect actual stable canary/job logs for executed version; skipped jobs are not evidence.
4. After compatibility gate, inspect actual migration plan CLI SQL with model aliases and source identifiers differing from logical names; compare ordinary names, dialect overrides and component quoting/dots. Inspect forward and rollback SQL, never execute it. Record source/artifact preservation.
5. If wrong SQL is reproduced, send minimal contract and evidence to parent before runtime edits; otherwise record bounded negative and next candidate.
6. Independent evidence review, roadmap update, exact-head CI and post-main verification for any eventual product patch.

## References
- `.10x/knowledge/maintenance-roadmap.md`
- `.10x/tickets/2026-11-30-duckdb-schema-diff.md`
- `.10x/specs/duckdb-schema-diff-identity.md`
- `.10x/specs/catalog-sync-relation-identity.md`
- `.github/workflows/tests.yml` supported `latest-core-compat` lane
- `tests/fixtures/catalog_relation_identity`, `tests/fixtures/duckdb_column_case`
- https://pypi.org/project/dbt-core/1.12.8/
- https://github.com/dbt-labs/dbt/releases/tag/v1.12.8
- https://docs.getdbt.com/reference/resource-configs/alias
- https://docs.getdbt.com/reference/resource-properties/identifier

## Assumptions
- User-ratified: bounded local compatibility and offline migration audit, no warehouse; narrow proven fixes through normal review/CI.
- Record-backed: physical model alias/source identifier defines relation identity; existing migration.py uses schema plus logical node.name; actual CLI reproduction is still required.
- Record-backed: existing dialect override and quoting helpers are observable behavior; replacing entire renderer is not this ticket's presumed solution.

## Journal
- 2026-12-02 orchestrator read full mandatory10x/root/core instructions, preserved original checkout, fetched main and created isolated `osmosis-core128-planner-20261202`, branch `maintenance/core128-planner-20261202`, at `b65ca93055a1241e44c047d8b49f72de0fd5121a`.
- Official PyPI confirms release2026-12-02. Official release notes name adapter JSONschema config recognition fixes (Databricks and others); these are not a broad compatibility claim.
- Main Tests46692949832 rechecked:25success, scheduled future canary skipped. Latest-stable Core1.12 job142805275901 log explicitly installed/executed **Core1.12.7**, dbt-duckdb1.11.1;1511passed/11skipped. It predates1.12.8 and cannot validate that release.
- Stable lane uses Python3.13, editable `.[dev,openai,duckdb]`, Core~=1.12.0, DuckDB adapter~=1.11.0 and environment DBT_ADAPTERS_CONSTRAINT. Full pytest plus typecheck/parse/import/help and absent-source-artifact assertions. No workflow edit.

## Blockers
None for the completed compatibility/probe investigation. Narrow implementation and integration are owned by `.10x/tickets/2026-12-02-migration-physical-identifier.md`.

## Evidence
Acceptance criteria1–5 map to the appended exact versions, dependency/type/parse/fullpytest, genuine local producer/importer and wrong-target public CLI observations. Criterion6 is owned by the implementation child and its integration gates.

## Review
Independent audit reviewer reports PASS: inspected harnesses/logs/editable direct_url and exact1511pass11skip, producer/importer and wrong-target evidence; no tests rerun. No significant finding. Implementation review is separate and pending its immutable head.

## Retrospective
The installed package version and source provenance must be recorded separately from prior green CI. Genuine local producer output plus parsed-node controls exposed targeting without claiming SQL executability. Keep renderer repair separate from physical-name selection.

### Execution observations
- Created isolated `/tmp/osmosis-core128-env` with Python3.13.14; installed editable checkout with `uv --no-config pip install --python /tmp/osmosis-core128-env/bin/python -e '.[dev,openai,duckdb]' 'dbt-core==1.12.8' 'dbt-duckdb~=1.11.0' 'dbt-adapters>=1.16.3,<2.0'`. Install log `/tmp/osmosis-core128-install.log`. Actual metadata: Core1.12.8, dbt-duckdb1.11.1, dbt-adapters1.24.6, dbt-common1.39.0, DuckDB2.0.1, editable Osmosis1.6.0 from this source checkout. `uv --no-config pip check` checked101packages: all compatible. No dependency file edits.
- Stable-lane harness `/tmp/osmosis-core128-validate.py` runs with installed venv PATH and disabled telemetry. Source `test.db` and `demo_duckdb/target` absent before checks. Logs `/tmp/osmosis-core128-validation.log`; evidence root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-core128-validation-9f8jd03m`. Basedpyright explicit interpreter:39files,0errors,2052warnings. Parse/help/import/fullpytest remain running, not claimed passed yet.
- Orchestrator independently checked latest executed scheduled stablecanary Tests46381908174 at44b89f2 (Nov30), job141722884144: Python3.13.18/Core1.12.7/dbt-duckdb1.11.1/adapters1.24.6;1417passed11skipped. This differs from blocking mainTests46692949832 job142805275901 (Core1.12.7;1511passed11skipped). Neither ran1.12.8. AutomaticRelease46698790184 jobs142826157156/142841523776 succeeded; PyPI/release-notes publication skipped. Latest release v1.6.0; live0issues/onlyexcluded#468. Official alias/sourceidentifier docs reaffirm physical names distinct from logical names.
- Compatibility producer `/tmp/osmosis-core128-producer.py` copied the original `duckdb_column_case/project` into `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-core128-producer-j67runam`. Real `dbt run` and `dbt docs generate` both exit0 using Core1.12.8/DuckDB2.0.1. Manifestv12 producer1.12.8 SHA256 `6baa0f9c1f51c1cfd56d55ebb8bf0f805ef75ead643f512cff0e7e1818261f97`; catalogv1 producer1.12.8 SHA256 `8442cfd10584bbe9202e9b8250f8bda1491462b7ca63ca47a8c8fe6be407dd8b`. Artifacts remain temporary; no new fixture/version support promise.
- Read-only `DESCRIBE physical_accounts` returned seven expected names/types including literal punctuation and distinct ÄID INTEGER/äID VARCHAR. Actual `dbt-osmosis yaml document --catalog-path ... --disable-introspection` on a separate temporary consumer exited0. Explicit assertions confirm exactly seven expected names/types, descriptions/sentinels and unrelated node metadata for both aliased model and identified source. Catalog bytes preserved, no consumer database created. Log `/tmp/osmosis-core128-producer.log`. This validates actual Core1.12.8 producer/importer, not Rust v2 or an external warehouse.
- Stable-lane copied-demo `dbt parse`, `dbt-osmosis --help`, package/CLI imports and dbt-version all completed0; fullpytest still active.
- Stable compatibility harness completed exit0 on unchanged main: fullpytest passed1511, skipped11, in490.30s (harness495.6s). All39typed files had0errors; real copied-demo parse, help/imports, dbt-version succeeded. Source test.db/demo_duckdb/target remained absent after suite. This is local Python3.13.14/Core1.12.8 evidence, not a claim that prior CI executed the newly released patch. Compatibility gate is clean; proceed to read-only migration output probe.
- After clean gate, actual `dbt-osmosis migration plan --catalog-path <fresh Core1.12.8 catalog> --disable-introspection --output-format json --no-detect-column-renames` exited0. Consumer temporary YAML has exact producer names/types except id VARCHAR versus actual INTEGER in each resource. It emits exactly two type changes but targets `ALTER TABLE "main"."accounts" ...` for model.accounts and `ALTER TABLE "main"."source_accounts" ...` for source.local.source_accounts, including their rollback SQL. Both parsed physical identities are `physical_accounts`. Wrong logical targeting is reproduced through public CLI, not inferred solely from source. Log `/tmp/osmosis-core128-planner-probe.log`; root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-core128-planner-probe-ui_4trcy`; harness `/tmp/osmosis-core128-planner-probe.py`.
- Probe asserted exactly one type_changed step per model/source, immutable YAML bytes/mtime and catalog bytes, and absent consumer database. No generated migration SQL was executed. Synthetic changes on actual parsed ModelNode/SourceDefinition independently exposed the same logical targeting across ADD/DROP/RENAME/TYPE output and available rollback SQL; ordinary identical logical/physical names retain expected current output, and programmatic DuckDB/BigQuery/SQLServer dialect overrides retain their existing quoting/syntax. These synthetic controls are not producer/warehouse evidence. CLI has no dialect override flag.
- Bounded recommendation awaiting parent activation: choose SourceDefinition.identifier or other parsed node.alias before existing schema-plus-name quoting; retain existing table qualification, dialect renderer, column handling, ordering/severity/plan logical labels and rollback limitations. This reuses established identity semantics in core/column_lineage.py; no fallback policy is needed for actual parsed resources.
- Separate existing renderer boundary observed directly: `_quote_identifier('main.physical.dot')` splits into three components and DuckDB `main.a"b` becomes `"main"."a"b"` without escaping. Prequoted forms follow dialect-specific existing helper rules. Alias-target correction must not claim to repair literal-dot/quote SQL generation, database qualification, quote-policy semantics, migration direction/idempotence, destructive rollback recovery or SQL executability. Follow-up owner remains this ticket's measured boundary until orchestrator records a dedicated scoped planner-rendering gate; no expansion or runtime edit made.
