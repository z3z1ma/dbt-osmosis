Status: active
Created: 2027-01-02
Updated: 2027-01-02

# Schema diff: match complete scalar types

On 2c36016, comparing INTEGER with INTERVAL, INTEGER[] or STRUCT(id INTEGER)
reported a safe change. INTERVAL to BIGINT did too. The classifier matched
`int` anywhere, including inside a field name or element type. The planner
then marked those steps non-breaking. Separately, INT to INTEGER was moderate
while the reverse was safe.

## Contract

- Compare whole scalar names with optional precision and scale. An exact
  normalized match still produces no change. Different declarations outside
  recognized families require review, including changed composite types.
  This is conservative classification, not a parser for arbitrary SQL types.
- Rank INT and INTEGER together. Resolve signed integer suffixes according to
  [DuckDB](https://duckdb.org/docs/2.0/sql/data_types/numeric) and
  [PostgreSQL](https://www.postgresql.org/docs/current/datatype.html).
  Do not transfer DuckDB's INT64 to INTEGER narrowing to BigQuery.
- Preserve the reported type strings, physical names, generated SQL and
  rollback SQL. Only severity and the flags/counts derived from it change.

## Evidence

- A temporary copy of the DuckDB case fixture used types from in-memory
  `typeof` queries in catalog metadata. On both model and source the CLI
  now flags four incompatible steps per node instead of zero. All 14 pairs
  of statements matched the baseline, without executing them. YAML and
  catalog bytes and modification times were unchanged.
- Compared all 196 ordered pairs of 14 signed integer spellings against
  DuckDB's reported storage sizes, plus 256 scalar versus unrelated or
  nested cases. Checked DuckDB 1.4.3 with Core 1.10.20 and the installed
  wheel with Core 1.12.8 on Python 3.10 (DuckDB 1.5.6) and 3.13 (2.0.1).
- On the 3.13 wheel the recorded full dbt 2.0.12 and OSS 2.0.11 catalogs
  each retained all eight baseline changes. This tests catalog consumption,
  not running the CLI on those engines.
