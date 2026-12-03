Status: active
Created: 2026-12-03

# Raw DuckDB identifier components in migration SQL

## Contract
For DuckDB only, MigrationPlanner MUST quote raw schema and physical table identifiers separately, then join those two quoted components with a namespace separator. Each raw column name MUST likewise be quoted as one component. Literal dots remain inside their component; every literal double quote is doubled, including quotes at either end of a name. Metadata is not prequoted SQL. Forward and supported rollback SQL MUST use the same rules.

Physical model alias/source identifier selection from #499, logical plan labels, ordering/severity, schema-only qualification, and removal's comment-only rollback remain intact. Other dialect rendering MUST remain unchanged. No migration SQL is executed.

## Acceptance
- Actual local dbt run/docs generate artifacts and actual disabled-introspection migration CLI reproduce and then correct model/source dotted-table and dot/quote-column SQL in JSON and SQL formats.
- Parsed-node controls with explicitly synthetic changes cover all four change families, schema dots, embedded/boundary quotes, ordinary names and rollback.
- YAML bytes/mtime and catalog bytes/mtime remain unchanged; no consumer database is created.
- Core 1.8.10 and 1.12.8 affected regressions, lint/type checks, immutable independent review, exact-head normal CI and post-merge main validation gate integration.

## Evidence and boundaries
Official [DuckDB identifier rules](https://duckdb.org/docs/2.0/sql/dialect/keywords_and_identifiers) specify double-quote escaping and qualified component syntax. The parent activated this contract after a real local producer/CLI wrong-result reproduction; the executor independently reproduced it on current Core before runtime edits. Owner: `.10x/tickets/2026-12-03-duckdb-migration-components.md`.

This is output correctness for a bounded renderer, not SQL execution certification, full engine compatibility, database qualification redesign, inheritance work, dependency/support policy changes or a fix for upstream dbt generic-test quoting.
