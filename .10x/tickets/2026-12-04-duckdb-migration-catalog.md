Status: active
Created: 2026-12-04
Updated: 2026-12-04

# Catalog identity and incomplete migration metadata

## Scope and acceptance
Implement the active `.10x/specs/duckdb-migration-catalog.md` and `.10x/specs/migration-required-metadata.md` contracts as separately reviewed focused changes. Preserve normal #499/#500 SQL and YAML behavior; validate real local CLI, old/current Core, read-only input hashes and exact integration gates.

## Non-goals
No upstream producer repair/contact, other dialect expansion, migration execution, real warehouse/cloud, dependency bounds/lock changes, manual release, credentials/permissions or excluded #468.

## Assumptions and references
The parent activated both bounded contracts on 2026-12-04 after actual CLI wrong results. DuckDB ATTACH and USE are distinct operations; default database/schema search paths do not erase a node's catalog identity. Primary links are in the specs. No filename-stem inference is used.

## Journal and evidence
- Clean isolated main `b8fc3df776ec87e30dca411fb13918246f09d4e7`; authenticated inventory: zero issues and only excluded #468. Main Tests47136864527 and lint47136864371 succeeded. Automatic Release47142886131 validated successfully; PyPI and release-notes steps skipped. Latest release remains v1.6.0.
- The parent reproduced on Core1.10.20/dbt-duckdb1.10.0/DuckDB1.4.3: live local external INTEGER metadata generated SQL targeting primary VARCHAR; a genuine catalog omitted the attached source and was additionally misattributed by the producer. These are separate defects.
- Independent current-Core executor reproduced external model/source wrong target via actual dbt run/docs generate and live migration CLI JSON/SQL. YAML/database bytes and mtimes remained unchanged. Initial synthetic control construction omitted required Attachment.path; corrected as a test setup issue, not a product defect.
- Initial uv installation accidentally applied the repository protobuf<6 override: pip check identified three current-stack incompatibilities. Corrected isolated installs use `uv --no-config pip install` as CI does; no repository dependency files changed. Final installed versions and check receipts follow after validation.

## Review and integration
Implementation and local gates completed; final independent rereview, exact-head normal CI and fresh-main guarded integration remain required. The canonical PR will hold final integration receipts rather than triggering documentation-only CI afterward.

## Blockers and boundaries
No current blocker. The metadata consumer cannot establish correctness of nonempty upstream catalog contents misattributed to another relation; this pass must document that boundary separately and use genuine live metadata for target proof.

## Retrospective
The independent review found an accepted-but-ignored test setting before publication. Querying the effective adapter mode strengthens the test contract. Metadata availability and catalog identity remain separate from upstream producer accuracy.


## Implementation and bounded local findings
- Metadata guard is local commit `5ca6e2d`: migration-only strict SchemaDiff rejects empty metadata before classification/severity filtering; CLI translates IntrospectionError without rendering/exporting partial results. Public MigrationPlanner also rejects YAML-nonempty/database-empty results. Other diff/YAML collection behavior remains unchanged.
- Catalog rendering is local commit `3110ccb360750f3d9d62cf2bdd429a12f375fd4d`: DuckDB prepends separately quoted raw database when any attachments exist or the actual configured primary is unknown/ASCII-different. Ordinary no-attachment primary remains schema/table. No path-derived guessing, Unicode folding or other-dialect change.
- Final environments use Python3.12.16/DuckDB2.0.1. Current: Core1.12.8/dbt-duckdb1.11.1/adapters1.25.0/common1.39.0/protobuf6.33.6; old: Core1.8.10/dbt-duckdb1.8.4/adapters1.16.3/common1.27.1/protobuf5.29.6. Corrected `uv --no-config pip check --python <env>/bin/python` passes92/current and90/old packages.
- Renderer focused suite:27 passed current in36.63s;26 passed/1 skipped old in28.37s. The skip is actual adapter1.8.4 rejection of database=attachmentalias, not a silently passed feature. Supported session `settings.schema=ext_catalog.main` and alias-free attachment controls pass on both baselines. Read-only SELECTs prove primary VARCHAR versus external INTEGER and the changed default; forward/rollback SQL retains the intended catalog. YAML/database bytes and mtimes remain unchanged.
- An attempted ATTACH option DEFAULT was structurally accepted by adapter1.11.1 but rejected by actual DuckDB2.0.1 (unrecognized option). This is a bounded negative; positive default testing uses the supported session schema setting.
- Metadata tests initially exposed fixture issues: ignore-all vars had been supplied through a different config path, and one copied retained-producer database changed hash during live startup. The cause of that earlier hash change is not established. A closed producer plus plain read-only/read-write SELECT and default-read-write missing-source planner controls all preserved the same database bytes/mtime. The initial consumer read_only profile key was ignored by the adapter; independent review caught the unsupported read-only claim. The corrected fixture uses config_options.access_mode=read_only and asserts the actual adapter connection setting plus DuckDB catalog readonly flag. Committed tests close the producer and assert all YAML/database hashes and mtimes; corrected final receipts follow. No hash assertion was waived.
- Current type gate with explicit `--pythonpath` analyzes39files:0errors/2055warnings. An initial invocation without the isolated interpreter produced missing-import errors; corrected invocation resolves the installed dependencies. Changed-file Ruff check/format and git diff whitespace checks pass.

## Upstream catalog producer boundary
Separate genuine local source-only attachment experiments preserve a primary model table with VARCHAR id and an attached source table with INTEGER id. Core1.12.8/adapter1.11.1 catalog correctly emits both identities/types; Core1.8.10/adapter1.8.4 emits primary-tagged INTEGER metadata and no sources. Read-only physical SELECTs confirm the actual tables in both experiments. The old dual-model fixture also misattributes its catalog, whereas current dual-model catalog includes both models and source. No upstream producer repair or broad parity claim follows. Renderer regression uses live local introspection, which returns the correct donors; migration metadata guard prevents missing-source YAML-only destructive output but cannot detect nonempty misattributed catalog contents.

Local evidence: `/tmp/osmosis-catalog-renderer-{current,old}.log`, `/tmp/osmosis-metadata-{current,old}-final.log`, `/tmp/osmosis-catalog-source-only-{current,old}.log`, `/tmp/osmosis-metadata-closed-planner.log`, and `/tmp/osmosis-catalog-typecheck.json`. These are ephemeral receipts, not committed producer artifacts or remote CI receipts.


## Independent review progress
Runtime review of `3110ccb360750f3d9d62cf2bdd429a12f375fd4d` / tree `2fb9a4cad40645ea7afde6612fa5ba32badc9fa2` found no runtime defects. The independent reviewer parsed56 generated forward/supported rollback statements with DuckDB and checked SQLGlot AST catalog/schema/table identity across dots, embedded/boundary quotes, spaces, semicolon/comment text, newline and distinct Ä/ä. No migration was executed. Review caught the ignored read_only test profile key and an overstatement in CLI documentation about catalog misses; both require correction and final rereview before publication. Catalog misses still permit successful live introspection, while an empty collected result must fail migration planning.


## Final local gates
- Final corrected metadata fixture:14 passed current in48.27s and14 passed old in45.13s (21old deprecation warnings). Each baseline queries the actual adapter connection and asserts access_mode=read_only plus duckdb_databases.readonly=True before empty/error/filter controls. Receipt paths: `/tmp/osmosis-metadata-{current,old}-readonly.log`.
- Existing affected regressions:161 passed current in129.78s;161 passed old in105.18s (123warnings). Includes prior physical identifier, raw DuckDB component, DuckDB schema diff, core migration/diff and CLI suites. Combined with new renderer/metadata coverage:202 distinct tests passed current;201 passed/1 explicit unsupported-profile skip old. No generated migration SQL executed.
- Final changed Python lint/format and git whitespace checks pass. Runtime typecheck remains39files/0errors/2055warnings; no runtime edits followed that gate.
- Fresh authenticated main before final review remains `b8fc3df776ec87e30dca411fb13918246f09d4e7`. Final review/publication/exact-head CI/merge/main receipts belong to the canonical PR; none is claimed complete by this local record.
