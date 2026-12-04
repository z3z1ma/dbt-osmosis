Status: active
Created: 2026-12-04
Updated: 2026-12-04

# Preserve DuckDB catalog identity in migration plans

## Contract
For DuckDB only, migration table targets MUST include the raw node database as a separately quoted component whenever attachments are configured or the node database does not equal the configured database under DuckDB ASCII comparison. Schema-only targets remain for the ordinary no-attachment primary database. No filesystem basename inference or Unicode case folding is permitted. Literal dots and embedded quotes retain the #500 raw-component rules. Physical model alias/source identifier selection, logical labels, change ordering and supported rollback remain intact. Other dialect rendering is unchanged.

The conservative attachment rule is required because an attachment alias can be configured as dbt's database without changing the SQL session default, while session schema/search-path settings can change that default. Catalog-qualified output retains identity in both cases.

## Acceptance
Actual local dbt producers and migration CLI on Core 1.8.10 and 1.12.8 must distinguish a primary VARCHAR donor from a same-name attached INTEGER donor for models and sources. Test session-default/attachment-alias profiles where supported, ordinary no-attachment output, ASCII case equivalence, non-ASCII distinctions and raw punctuation; cover forward and supported rollback. YAML and database bytes/mtime remain unchanged during planning. No migration SQL is executed.

## Boundaries and owner
No cross-dialect qualification, dependency/support-policy changes, external warehouse, credentials, releases or #468 work. Upstream generated-catalog misattribution remains a separate producer boundary. Owner: `.10x/tickets/2026-12-04-duckdb-migration-catalog.md`. Primary references: [DuckDB ATTACH](https://duckdb.org/docs/2.0/sql/statements/attach), [USE](https://duckdb.org/docs/2.0/sql/statements/use), [identifier rules](https://duckdb.org/docs/2.0/sql/dialect/keywords_and_identifiers) and actual installed adapter credentials/connection code.
