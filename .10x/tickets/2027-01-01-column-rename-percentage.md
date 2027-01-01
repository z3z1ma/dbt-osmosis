Status: active
Created: 2027-01-01
Updated: 2027-01-01

# Schema diff: show the actual column rename similarity

A catalog-backed DuckDB model and source both reproduced the same mismatch
on f6672fc: renaming `QuotedNames` to `QuotedName` gave 9523.8% in the
description but 95.2% in the separate text and Markdown similarity line.
The JSON output only had the inflated description.

The detector already reports points on the 0–100 scale used by the matching
threshold. Format that value once, without rescaling it. Keep the raw score,
matching threshold, rename candidates and severity unchanged.

## Validation

Two assertions failed before the change and passed after it. The installed
CLI now shows 95.2% consistently across all three formats. Disabling rename
detection preserved the separate additions and removals, and migration plans
including forward and rollback SQL were unchanged apart from timestamps.
The test used a temporary copy of the DuckDB case fixture, no introspection
and no SQL execution. The YAML and catalog retained their bytes and mtimes.
