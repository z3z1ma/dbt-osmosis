Status: active
Created: 2026-12-02
Updated: 2026-12-02

# Physical relation identifiers in migration plans

## Contract
MigrationPlanner MUST select a parsed source's `identifier`, or another supported parsed node's `alias`, as the table identifier when generating migration steps. A logical dbt resource name MUST NOT substitute for this physical identifier. Selection MUST precede the existing schema/name quoting helper. Existing schema-only qualification, dialect detection/override and rendering, column quoting, change ordering/severity, step descriptions and rollback limitations remain unchanged except for the corrected table target. Plan `node_id` and `node_name` MUST remain logical resource identifiers for user navigation.

## Scenarios and acceptance
- Given parsed model `accounts` with alias `physical_accounts` and source `source_accounts` with identifier `physical_accounts`, actual catalog-backed `migration plan` CLI MUST emit forward and supported rollback statements targeting `"main"."physical_accounts"`, never either logical resource name.
- Given model/source with default physical names equal to logical names, output remains unchanged.
- Given each of addition, removal, rename and type change, all generated relation references use the selected physical identifier. Removal's comment-only rollback remains unchanged; this contract does not promise data restoration.
- Existing supported dialect rendering and programmatic dialect overrides remain operative. The alias fix MUST NOT replace the SQL renderer with adapter rendering, add database qualification, execute SQL or mutate parsed nodes/catalog/YAML.
- Real CLI evidence MUST preserve YAML bytes/mtime, input catalog and absent consumer database. Tests use actual parsed model/source nodes plus explicitly synthetic schema changes; no synthetic artifact may be presented as producer evidence.
- Core1.8 and1.12 focused regressions, existing migration/diff/CLI tests, type/lint checks, independent immutable review, exact-head blocking CI and post-merge main validation gate integration.

## Authority and observations
Official dbt [alias](https://docs.getdbt.com/reference/resource-configs/alias) and [source identifier](https://docs.getdbt.com/reference/resource-properties/identifier) contracts define the physical table name independently of logical resource name. Existing `core/column_lineage.py` already selects `SourceDefinition.identifier` versus node.alias. CLI docs state migration planning generates SQL but does not execute it.

The owning audit `.10x/tickets/2026-12-02-core128-planner-audit.md` records a clean Core1.12.8 stable-lane validation on original mainb65ca930, real local producer/importer and actual wrong CLI SQL for both model/source: one true type difference each targets logical names in forward and rollback output. Parent explicitly activated this bounded correction on2026-12-02 after reviewing those results.

## Limits
No general SQL executability certification. Existing literal-dot/embedded-quote rendering, database qualification, SQLServer rollback syntax, migration direction/type validity, live warehouse, dependencies, support policy, Rust2.x engine compatibility, #468/prerelease workflows, releases, permissions and credentials are outside this correction. Existing literal-name renderer limitations are owned by the audit's explicit bounded follow-up rather than repaired here.
