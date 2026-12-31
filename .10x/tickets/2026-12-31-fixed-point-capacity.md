Status: active
Created: 2026-12-31
Updated: 2026-12-31

# Schema diff: compare both parts of explicit fixed-point types

Compare fractional digits (scale) and whole digits (precision minus scale) for
the existing DECIMAL, NUMERIC, DEC and NUMBER family with explicit nonnegative
scale. Losing either capacity should use the same moderate severity as other
numeric narrowing. Preserve widening, unresolved forms, raw type strings, name
resolution, migration SQL and the breaking-change threshold. Do not guess an
adapter's default scale, change package support or execute migration SQL.

Evidence: the catalog-backed DuckDB model and source comparison on cd1ea27
reported DECIMAL(10,2) to DECIMAL(10,0) and DECIMAL(11,4) as safe. Verify
both directions, aliases, whitespace and nonnumeric controls with the CLI.
See [PostgreSQL numeric](https://www.postgresql.org/docs/current/datatype-numeric.html)
and [Snowflake NUMBER](https://docs.snowflake.com/en/sql-reference/data-types-numeric).

## Validation on Python 3.12 / Core 1.10.20 / dbt-duckdb 1.10.0

Four failing tests before the change; all eight cases pass after it. In a
temporary copy of the DuckDB case fixture with synthetic column types,
`diff schema --disable-introspection` kept all 14 change identities and
corrected six severities across a model and a source. The corresponding
`migration plan` steps, SQL and rollback SQL matched after ignoring ordering
and timestamps. Inputs retained their bytes and mtimes. No database was created.

An independent representability check compared the largest value and smallest
step of both types across 46,656 pairs (precisions 1–9, scales 0–precision,
all four spellings on each side). The only narrowing severity was moderate.
