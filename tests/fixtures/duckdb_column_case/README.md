# Original DuckDB ASCII column-comparison fixture

Generated 2026-11-28 with Python 3.12.8, dbt-core 1.12.7,
dbt-duckdb 1.11.1, dbt-adapters 1.24.5, dbt-common 1.39.0 and DuckDB 2.0.0.
The original SQL/YAML contains no private data or credentials. The profile
is changed only to use the relative local path `fixture.duckdb`.

Reproduce with those isolated versions:

```sh
cd project
dbt run --project-dir . --profiles-dir .
dbt docs generate --project-dir . --profiles-dir .
```

Both producer commands succeeded. The model `accounts` creates the aliased
physical table `physical_accounts`; source `source_accounts` uses that identifier.
Read-only `DESCRIBE physical_accounts` confirms the seven literal names and types:
`id` INTEGER, `QuotedName` BIGINT, `[id]` SMALLINT, backtick-bearing `id` INTEGER,
double-quote-bearing `id` VARCHAR, `ÄID` INTEGER, and `äID` VARCHAR.
`select ID, "quotedname", "[ID]", "Äid", "äid" from physical_accounts`
returns `(1, 2, 3, 6, '7')`: ASCII comparison works inside quoted/non-ASCII names,
while the distinct non-ASCII letters still select distinct physical columns.

The unedited catalog v1 artifact has SHA256
`69544d999a32cff750105816bbf32289ca626d5b51418692bc9e35f886d2af4a`.
No database, binary or macro-bearing manifest is redistributed.

Consumer regressions alter only temporary YAML spellings and use disabled
introspection with no consumer database. Source-only/reordered inputs, if used,
are derived tests rather than independent producer evidence. This proves only
the recorded Python Core/DuckDB boundary, not full dbt v2/OSS parity or a warehouse.
