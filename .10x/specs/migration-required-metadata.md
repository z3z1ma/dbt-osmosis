Status: active
Created: 2026-12-04
Updated: 2026-12-04

# Require observed columns before migration comparison

## Contract
The migration CLI MUST request nonempty observed database/catalog columns for each selected node before classifying changes or applying severity filters. An empty result is insufficient evidence to infer removed columns, including when YAML is empty. Raise an actionable IntrospectionError naming the node/relation and catalog coverage or introspection remedy; translate it into a concise nonzero CLI error. No partial multi-node plan may be rendered or written, and existing output files remain unchanged on failure.

Ordinary SchemaDiff and get_columns/YAML workflows retain their established behavior. The public MigrationPlanner MUST also reject a result with nonempty YAML columns and empty database columns, protecting ordinary non-strict comparison callers. Known-column comparisons and legitimate removals with remaining observed columns continue to work. Synthetic change-only planner inputs are not falsely presented as producer evidence.

## Acceptance
Prove actual offline catalog miss and local missing-relation CLI errors, adapter failure/empty/filter controls, all output formats, severity filters, multi-node output atomicity and existing-file preservation. Valid generated offline catalogs and live local metadata retain normal plans, including additions, type changes and genuine removals. Core 1.8.10/current 1.12.8 tests, independent review, exact-head CI and fresh-main verification gate integration.

## Boundaries and owner
No claim that an upstream catalog's nonempty but misattributed metadata is corrected. An actual zero-column relation cannot be distinguished safely with this metadata API and is conservatively incomplete for migration planning. No generated migration execution or global YAML policy change. Owner: `.10x/tickets/2026-12-04-duckdb-migration-catalog.md`.
