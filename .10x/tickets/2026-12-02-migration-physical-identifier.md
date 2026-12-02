Status: active
Created: 2026-12-02
Updated: 2026-12-02
Parent: .10x/tickets/2026-12-02-core128-planner-audit.md
Depends-On: .10x/tickets/2026-12-02-core128-planner-audit.md

# Correct migration physical identifier selection

## Scope
Implement the activated `.10x/specs/migration-physical-identifier.md`: choose physical model alias/source identifier in existing migration table-name construction, with focused regressions and actual CLI verification. Keep the runtime patch surgical.

## Non-goals
No renderer rewrite, column escaping repair, database qualification, migration execution, cloud/warehouse, dependency/support policy, #468/prerelease, manual release/publishing, credential/permission change or upstream contact.

## Acceptance Criteria
1. Existing main wrong target is established by audit evidence; new regressions fail before fix for model/source custom identifiers and pass after, covering all4change families and generated forward/rollback references.
2. Default name controls, logical labels, ordering/severity/removal rollback limits, dialect output and overrides remain preserved. Use genuine parsed nodes; label constructed changes clearly.
3. Actual local catalog-backed migration CLI targets physical_accounts for model/source with one type difference each, preserving inputYAMLbytes/mtime/catalog and absent consumerDB. Never execute migrationSQL.
4. Core1.8 and actualCore1.12.8 focused regression + existing affected tests, Ruff/format/diff and core/CLI typecheck pass. Independent reviewer records immutable head, findings/verdict/residualrisk.
5. Draft-first PR, all exact-head blocking CI, fresh-main integration guard, guardedmerge, exact-main Tests/lint and automaticRelease validation outcomes recorded without manualpublishing.
6. Roadmap and ticket reconcile verified outcome and measured limitations, no globalcompatibility claim.

## References
- `.10x/specs/migration-physical-identifier.md`
- `.10x/tickets/2026-12-02-core128-planner-audit.md`
- `.10x/knowledge/maintenance-roadmap.md`
- `.10x/specs/duckdb-schema-diff-identity.md`
- `src/dbt_osmosis/core/migration.py`, `tests/core/test_migration.py`, `tests/test_duckdb_schema_diff.py`

## Assumptions
- User-ratified via parent2026-12-02: concrete physical-name contract activated after realCLI proof and cleanCore1.12.8 gate.
- Record-backed: dbt SourceDefinition.identifier and other supported parsed node.alias own physical name; currentrenderer owns formatting and existinglimitations.
- Record-backed: logical nodeid/name remain navigation metadata, not SQLtarget.

## Journal
- Parent activated narrowcontract after1511passed11skippedCore1.12.8 baseline and actualwrong-target CLI proof. Executor may now implement; orchestrator has not changed runtime/tests.

## Blockers
None at admission.

## Evidence
Pending implementation assertions mapped to criteria above. Baseline compatibility and wrongresult belong to parentaudit.

## Review
Pending immutable independentreview.

## Retrospective
Pending.
- New focused regression `tests/test_migration_physical_identifier.py` uses actual dbt-parsed ModelNode/SourceDefinition from isolated original project, with explicitly constructed planner changes. It covers default/custom names for all four change families under native DuckDB and programmatic BigQuery/SQLServer overrides, unchanged logical labels/order/breaking flags/comment-only removal rollback, and real CLI JSON/SQL output with immutable YAML/catalog/no consumerDB.
- Pre-fix exact new-file run on Core1.12.8:8failed/6passed in6.03s. Six custom model/source/dialect cases and both actualCLI outputs fail on wrong table; six default-name controls pass. Log `/tmp/osmosis-migration-prefix.log`.
- Surgical runtime delta imports SourceDefinition and selects `node.identifier if isinstance(node, SourceDefinition) else node.alias` before existing schema/name quoting. No renderer or unrelated behavior changed. Post-fix validation pending.
- Core1.8 environment `/tmp/osmosis-migration-core18-env`: Python3.12.8/Core1.8.10/dbt-duckdb1.8.4/adapters1.16.3/common1.27.1/DuckDB2.0.1; pipcheck96packages all compatible. Core1.12.8 environment retained unchanged from audit.
- Ruff check/format and git diff--check passed. Core1.12.8 typecheck explicit interpreter:39files,0errors,2052warnings. Focused/new/existing migration/diff/CLI runs pending; full exact-head remote CI and independent review pending. Stable implementation ready for immutable review; no claim of integration.
