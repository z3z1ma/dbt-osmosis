Status: active
Created: 2026-11-28
Updated: 2026-11-28

# DuckDB column comparison during YAML documentation

## Contract
For adapter type exactly `duckdb`, YAML-document column identity comparison MUST fold ASCII A–Z only, including ASCII letters inside mixed non-ASCII strings. Quoted and unquoted identifier values use the same comparison. Literal punctuation and non-ASCII characters MUST remain unchanged. `ÄID` compares equal to `Äid` and distinct from `äid`.

Comparison MUST be separate from normalization and emitted spelling. `normalize_column_name` remains literal-preserving for DuckDB. Existing YAML column spellings MUST survive by default; newly discovered columns retain physical spelling. Explicit output-to-upper/lower settings retain their existing spelling transformation. Other adapters retain their existing normalization, comparison and output-setting behavior; callers MUST NOT normalize already-normalized names again.

Missing-column injection, removal, database-order sorting, data-type synchronization and final catalog-backed type selection MUST agree on this comparison. An ASCII-equivalent existing column MUST NOT acquire a new physical-spelling duplicate, be removed as absent, lose its physical ordinal, or keep a stale type merely because its ASCII spelling differs. Raw ignore matching and skip settings remain operative.

Type lookup MUST prefer the existing exact donor. With no exact donor, only one ASCII-equivalent donor may supply the type; multiple equivalent donors in an adversarial artifact MUST NOT select an arbitrary winner. The missing-donor path retains existing fallback/current metadata. This is not new global artifact validation or a claim that physical DuckDB tables permit equivalent duplicate columns.

YAML metadata ownership remains literal/exact. Pre-existing `ID`/`id` entries MUST remain individually represented with their own descriptions, quote flags, metadata and unrendered values; this change MUST NOT collapse them, choose a documentation winner or transfer metadata between them. Preventing new duplicates does not repair ambiguous pre-existing YAML. Explicit output-case transformations can themselves collide non-ASCII spellings; this existing output policy is not redefined here.

## Scenarios and acceptance
- An original local Core/DuckDB producer supplies `id`, `QuotedName`, punctuation-bearing names and distinct `ÄID`/`äID` columns. Actual CLI `yaml document --catalog-path ... --disable-introspection` starts with different ASCII YAML spellings and stale types for an aliased model and a source with identifier. It MUST retain exactly the intended seven entries, each original spelling and metadata, correct physical type and order, without creating a consumer database.
- A real read-only local query MUST establish ASCII-equivalent quoted/unquoted references and distinct non-ASCII donors; unedited producer catalog bytes and provenance remain recorded. Derived and constructed tests are explicitly identified separately.
- Actual CLI dry-run preserves bytes/mtime; repeated ordinary runs are byte-stable. Unrelated YAML and model/source metadata survive. Skip-add-columns, skip-add-data-types, raw ignore and explicit output/order controls retain their meanings.
- Focused controls cover removal/order, ASCII letters within non-ASCII names, literal punctuation, exact/unique/ambiguous type donors and pre-existing equivalent YAML entries with different documentation. Existing alias/catalog identity, PostgreSQL quoted/unquoted and other-adapter normalization regressions retain their expectations.
- Supported Core1.8/1.12 consumer observations, independent immutable-patch review, full normal exact-head CI and post-main verification precede integration closure.

## Authority and limits
Official DuckDB documentation describes ASCII-insensitive comparison with preserved spelling, including quoted identifiers: https://duckdb.org/docs/stable/sql/dialect/keywords_and_identifiers (resolved2026-11-28 to2.0 documentation). The original producer and actual pre-fix CLI observation are recorded in `.10x/tickets/2026-11-27-duckdb-column-case-comparison.md`: seven physical columns become twelve YAML entries for both model and source while existing variants retain stale types.

This contract narrowly refines the ordinary-case preservation clause of `.10x/specs/duckdb-literal-column-identifiers.md` for the matching operations named above; its literal/output preservation contract remains in force. `.10x/specs/catalog-sync-relation-identity.md` continues to govern relation selection. Parent activated this bounded correction2026-11-28 after actual producer and CLI evidence. Inheritance's existing fuzzy matching and schema-diff behavior are outside this patch unless separately reproduced and authorized. No warehouse, full/OSS parity, new support policy, dependencies, upstream contact, #468 action, credentials/permissions or manual release.
