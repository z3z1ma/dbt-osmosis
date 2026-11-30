Status: active
Created: 2026-11-30
Updated: 2026-11-30

# DuckDB schema-diff identity

## Contract
For adapter type exactly `duckdb`, schema diff MUST align names using the existing ASCII-only comparison key when the corresponding identity bucket is unique on both YAML and catalog sides. Alignment occurs before additions/removals, optional fuzzy renames and type comparison. An ASCII-case-only spelling difference with equal types MUST yield no schema change and no migration step, whether rename detection is enabled or disabled. Node output-case settings MUST NOT cause Unicode folding to merge distinct physical identities in this comparison.

Comparison MUST preserve literal punctuation and non-ASCII characters. `ÄID` matches `Äid`, not `äid`; names containing brackets, backticks or literal double quotes remain distinct. Normalization and emitted spelling are not changed. Original `SchemaDiffResult` column maps remain intact, and type/addition reporting retains physical column spelling; removal reports retain existing YAML naming behavior.

If either side has multiple names in one ASCII-equivalent bucket, schema diff MUST retain literal/exact matching for that bucket rather than select a new donor or consolidate entries. This bounds ambiguity and preserves the default prior exact comparisons; it does not claim that contradictory pre-existing YAML definitions are reconciled or that migration plans for such ambiguity are executable. Unmatched real additions/removals and real type differences MUST continue to be reported. Other adapters retain current comparison and casing behavior.

## Scenarios and acceptance
- Given the unchanged original `tests/fixtures/duckdb_column_case/catalog.json` and temporary YAML containing seven ASCII variants with exactly corresponding types for the aliased model and identified source, actual `diff schema` returns zero changes and `migration plan` returns no steps. Exercise rename detection on/off and node-configured explicit casing (these settings are not direct diff CLI flags).
- Genuine added/dropped/type-changed controls retain correct categories, types and physical naming, including distinct non-ASCII and punctuation identities. Migration planning produces only the expected change categories; no generated SQL is executed.
- Duplicate-equivalent YAML/catalog controls preserve literal entries, exact donors and deterministic behavior without a new arbitrary winner. No original column map or unrelated YAML is mutated.
- Raw producer bytes, YAML bytes/mtime and absent consumer DB files are preserved. Actual CLI uses disabled introspection; no warehouse fallback is introduced.
- Core1.8/1.12 targeted observations, existing diff/migration/normalization regressions, independent immutable review, full exact-head normal CI and post-main verification gate integration.

## Authority
README promises schema drift reporting and migration planning from schema diffs. Official DuckDB identifier rules specify ASCII-insensitive comparison for quoted/unquoted identifiers with stored spelling preserved: https://duckdb.org/docs/stable/sql/dialect/keywords_and_identifiers (resolved to2.0 docs on2026-11-30). Existing genuine producer and read-only query provenance is in `tests/fixtures/duckdb_column_case/README.md`.

Actual pre-fix CLI on main `e244874` with exact-type ASCII-variant YAML reported24false changes with rename detection,28without, and24bogus migration steps. Parent explicitly activated this bounded contract after that reproduction. Evidence owner: `.10x/tickets/2026-11-30-duckdb-schema-diff.md`.

## Limits
This is a focused schema-diff extension of `.10x/specs/duckdb-column-case-comparison.md`, leaving its YAML metadata ownership and normalization contract unchanged. No inheritance correction, duplicate-YAML reconciliation, broad fuzzy-rename redesign, migration alias/SQL-escaping repair, SQL execution, support-policy change, dependencies, upstream contact, #468 work, credentials/permissions or manual release.
