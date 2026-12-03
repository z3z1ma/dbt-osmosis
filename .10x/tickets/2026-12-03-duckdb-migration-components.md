Status: active
Created: 2026-12-03

# Preserve DuckDB migration identifier components

## Scope and acceptance
Implement `.10x/specs/duckdb-migration-components.md` after independently reproducing the actual CLI failure. Preserve #499 alias/source identity and all other dialects. Exercise raw components in every change family and forward/rollback output, actual producer/catalog/CLI, input immutability, Core 1.8/current Core, review and exact CI.

## Non-goals
No warehouse or generated migration execution, database qualification expansion, global renderer rewrite, dependency/lock/support-policy edits, credentials/permissions, upstream contact, manual release or excluded #468.

## References and assumptions
- `.10x/specs/migration-physical-identifier.md`; `.10x/tickets/2026-12-02-migration-physical-identifier.md`.
- [DuckDB identifier contract](https://duckdb.org/docs/2.0/sql/dialect/keywords_and_identifiers), checked 2026-12-03: escape literal double quotes by repetition; qualification joins separately identified components.
- Parent explicitly activated this narrow contract following real local wrong SQL; no speculative dialect expansion is authorized.

## Journal and evidence
- Clean public checkout main `a797074b3ae923f50833cfc3158bc05085a2e769`, separate branch/workspace. Main Tests46913482824 and lint46913482543 succeeded. Parent verified automatic Release46918851338: validation succeeded, PyPI/release-notes publication steps skipped; latest release remains v1.6.0. Zero issues and only excluded draft #468.
- Independent original local Core1.12.8/dbt-duckdb1.11.1/DuckDB2.0.1 run/docs generate creates table `physical.accounts` with six distinct INTEGER columns: `id`, `field.name`, `q"id`, `"id"`, `Äid`, `äid`. YAML requests VARCHAR for model/source. Actual migration CLI JSON and SQL output incorrectly splits table/column dots and fails to escape quotes; no migration is executed.
- Test setup initially attempted mutation of frozen SchemaChange objects; corrected to dataclasses.replace before recording the focused pre-fix result. This test construction failure was not a product defect.
- Environments use Python3.12.16 and isolated temporary caches without changing HOME or repo dependency files. Current Core1.12.8/adapters1.24.6/common1.39.0; old Core1.8.10/dbt-duckdb1.8.4 resolves adapters1.16.3/common1.27.1. Explicitly requesting adapters1.24.6 with old Core exposed incompatible protobuf constraints; normal CI constraint resolves correctly. Both use DuckDB2.0.1.

## Review and integration
Pending immutable independent review, exact-head CI, merge and post-main verification. Canonical PR will carry final receipts.

## Remaining boundaries
No generated SQL was executed. Literal quote-bearing schema/table metadata has parsed-node synthetic coverage, not a claim that upstream dbt's relation renderer successfully creates every such physical name. Real producer evidence covers dotted physical table and literal quote/dot/non-ASCII columns. Full/OSS Rust dbt artifacts are a separate support boundary.

- Corrected pre-fix regression run on unchanged runtime: 10 failures in 15.55s, including JSON/SQL actual CLI. Ordinary table controls intentionally include a dotted renamed column and therefore also fail before this correction. Existing #499 tests separately preserve fully ordinary targets/columns.
- Runtime change stays inside `migration.py`: DuckDB table construction quotes schema and physical identifier separately; DuckDB identifier quoting treats its argument as a raw component and doubles literal double quotes. Existing private helper test now expresses this deliberate DuckDB raw-component contract. Other dialect paths are byte-for-byte unchanged and seven explicit dialect controls retain their existing output.
- Both environments pass pip check (100 current / 96 old packages). Current core/CLI typecheck analyzes 39 files with zero errors and 2052 existing warnings. Ruff check/format pass for changed Python files.

## Local validation receipts
- Immutable implementation candidate: `50f380e15b37a52108cfcd7b0c752a928c952ed6`, tree `9a72f75ad659f99d1acbd5222d124cdea06f689b`, based on exact main `a797074b3ae923f50833cfc3158bc05085a2e769`.
- Current Core1.12.8: **161 passed in 149.67s**. Old Core1.8.10: **161 passed, 123 deprecation warnings in 125.24s**. Both ran `tests/test_migration_duckdb_identifiers.py`, `tests/test_migration_physical_identifier.py`, `tests/test_duckdb_schema_diff.py`, `tests/core/test_migration.py`, `tests/core/test_diff.py`, and `tests/core/test_cli.py` with their actual environment interpreter.
- Each baseline independently executes real local dbt run/docs generate and actual migration CLI JSON/SQL. Each actual output contains two logical plans (model/source), six correctly quoted INTEGER forward statements and VARCHAR rollback statements. YAML/catalog bytes and mtimes are preserved and the isolated consumer database stays absent. Existing #499 ordinary alias/source controls, schema-diff identity and core CLI coverage pass.
- Temporary receipts: `/tmp/dbt-quote-before.log`, `/tmp/dbt-quote-core112-tests.log`, `/tmp/dbt-quote-core18-tests.log`, `/tmp/dbt-quote-typecheck.json`. They are local evidence, not redistributable fixture or CI receipts.
- Runtime and tests are frozen at the candidate for independent review; this follow-up adds only measured documentation. Independent review and normal remote integration gates remain pending; no claim of merge or full cross-dialect SQL executability.

## Independent review
PASS with no findings on immutable final candidate `cb7fd6655492174fcfca904041ca2caab28c95d5`, tree `5871706c545549634d8dc4208194de00e1af8fb2` (runtime/tests unchanged from `50f380e15b37a52108cfcd7b0c752a928c952ed6`). The independent reviewer inspected the complete diff and validation evidence, then used a detached candidate to generate 70 forward/supported rollback statements across ten raw-name sets. DuckDB `extract_statements` parsed each as exactly one statement; SQLGlot AST checks preserved schema/table identity. Names covered dots, embedded/boundary/lone quotes, Ä/ä, semicolon/comment text, newline, brackets and backticks. No generated migration was executed.

Residual boundary: parsing and AST identity checks do not certify execution against arbitrary existing relations or other dialects. Real producer evidence remains the bounded local fixture documented above. Exact-head remote CI, guarded integration and post-merge main verification remain pending and belong to the integration owner; no release or publication claim is made here.
