Status: active
Created: 2026-12-01
Updated: 2026-12-01

# Independently reproduce and resolve description-position formatting (#495)

## Scope
Investigate the report by @kkawazoe at https://github.com/z3z1ma/dbt-osmosis/issues/495 against fresh main `629701c496152ecc839ffb62122072431c1b9c99`. Prove actual ruamel behavior and supported `yaml refactor` output before activating a minimal runtime correction.

## Non-goals
No dependency edits (#496/#497 separately owned), #468 action, warehouse access, release publication, broad YAML style redesign, or changes to multiline text semantics.

## Acceptance Criteria
1. Independently reproduce short descriptions changing style with sibling count or position, including model/source and first/later columns.
2. Establish true traversal/indentation evidence from installed ruamel implementation; preserve width wrapping, configured indentation, and #311 nested long descriptions.
3. After parent contract activation, test the minimal correction through direct dump/read/write and real local `yaml refactor`, including repeated round trips, long/multiline values, unrelated YAML and formatting settings.
4. Independent immutable review, normal exact-head CI, fresh main/head merge guard, post-main and automatic release validation before claiming integration complete.

## References
https://github.com/z3z1ma/dbt-osmosis/issues/495; https://github.com/z3z1ma/dbt-osmosis/issues/311; `.10x/knowledge/maintenance-roadmap.md`; root/core AGENTS; `core/schema/parser.py`, `reader.py`, `tests/core/test_schema.py`.

## Assumptions
User authorized narrow issue reproduction/fix; reporter diagnosis is a hypothesis until verified. Source currently uses cumulative-looking `object_keeper` to infer ancestry. Existing width, quote and multiline contracts remain authority.

## Journal
- Fresh main fetched to isolated `osmosis-formatter-495-20261201`; original checkouts preserved. Report fetched from owner connector; author @kkawazoe. #311 report by @ryan-pip describes 80–83 character nested descriptions wrapping with trailing spaces. Root requests parent activation after actual reproduction and bounded contract.

## Blockers
Local implementation and scoped verification complete; independent implementation review passes. Normal exact-head CI, fresh merge guard, post-main and automatic release verification remain integration gates.

## Evidence
Observed before/after formatter and real CLI results are journaled below; local acceptance evidence is complete within the offline boundaries.

## Review
Independent immutable implementation review passed; details below.

## Retrospective
Ruamel alias retention is cumulative, not traversal state. A one-model/one-column fixture accidentally made retention size resemble indentation, masking both sibling-position noise and later-column under-detection. Measure actual emitted indentation at exact fit and one character beyond it; sequence indentation and mapping indentation are different settings. Reader normalization and representer style decisions must share that geometry. Preserve key/value ownership explicitly when equal strings reuse an object, restore temporary traversal state in finally blocks, and retain ruamel serialization and explicit scalar-style behavior instead of rewriting them.

### Executor investigation
- Read full 10x, root/core AGENTS, ticket and schema parser/reader/writer/tests. Installed Core1.12 environment `/tmp/osmosis-diff-core12-env` has ruamel.yaml0.19.1. First sandbox import failed opening the standard `~/.dbt-osmosis/logs/dbt-osmosis.log`; ordinary scoped execution permitted the reproduction without changing home, dependencies or runtime.
- Direct dump on fresh main reproduces **45 plain / 5 folded** `Soft delete flag` descriptions for ten models each with five columns; ten source tables in one source likewise produce45/5. No runtime edit.
- Installed ruamel `BaseRepresenter.represent_data` appends alias-bearing objects to `object_keeper`; `represent()` clears it only after full representation and serialization. Therefore it is cumulative retention, not ancestry. Emitter coordinates are not available during string representation because serialization follows representation.
- Custom indent probe `(mapping=4, sequence=4, offset=2)` emits actual column-description indent8 but folds a79character single-line description because the current mapping-depth estimate is16. `(3,5,2)` actual description indent10, estimate12. Mapping-depth reuse from reader would not model configurable sequence indentation correctly.
- `/tmp/osmosis-495-repro.py` builds an original disposable ten-model/ten-source-table project, invokes actual `python -m dbt_osmosis yaml refactor --disable-introspection --auto-apply --skip-add-columns --skip-add-data-types --skip-inherit-descriptions` twice under bounded180second subprocess deadlines. No warehouse/catalog construction. Current root `/var/folders/m0/1lt4df1s78xgj4s6yk5c9wp00000gp/T/osmosis-495-mw5b7qp1`; results pending.
- Actual supported refactor completed twice with exit0. Both outputs contain85 plain and15 folded short descriptions across100 model/source columns; second output remains incorrectly folded but stable. Consumer `absent.duckdb` does not exist. Per-run stdout/stderr preserved under the recorded temp root. This independently establishes caller-visible noise beyond the direct dump helper.

### Activated implementation and focused verification
- Read active `.10x/specs/description-position-formatting.md` after parent activation. Implemented live container ancestry in a small `RoundTripRepresenter` subclass with `finally` cleanup, independent of alias retention. Live mapping-key context distinguishes description values from identical scalar objects reused in names or other fields. Only nested column-description width changes; model-level legacy threshold, multiline/explicit scalar representers, emitter whitespace handling and ordinary serialization remain.
- Actual block ancestry transitions now contribute sequence indent after sequence parents, mapping indent for nested mapping values, and zero for indentless sequence values. Reader quote normalization uses corresponding path transitions with configured sequence indentation; no blanket block-style stripping.
- New tests cover10×5short descriptions for models/sources, sibling removal, reused handler and parsed round trip; exact-fit/+1 widths60/100 measured from actual emitted short-description column under four mapping/sequence/offset configurations; quoted read/write convergence; aliases/MappingProxy/exception/key cleanup; explicit folded/literal/multiline/boolean and87character model threshold controls; #31180–87characters at every position; identical strings in description/name/meta; and actual `yaml refactor` dry-run/two ordinary runs over an original model/source project with unrelated exposure and absent DB.
- First focused new-unit run: `PYTHONPATH=src /tmp/osmosis-diff-core12-env/bin/python -m pytest tests/test_description_position.py -k 'not through_cli' -q`: **36passed,1deselected**, `/tmp/osmosis-495-units.log`. Core1.12 actual CLI regression separately **1passed in7.08s**, `/tmp/osmosis-495-cli12.log`; this preceded the additional key-context guard.
- After key-context guard, new unit controls plus complete existing `tests/core/test_schema.py`: **85passed,1deselected in1.60s** on Core1.12, `/tmp/osmosis-495-schema12.log`. Runtime/test immutable commit `667939bf56a6d59de2a9dc3e0e6a24ff9d066a9a` handed to independent review. Core1.8 complete scoped suite and final Core1.12 CLI remain pending at this observation.


### Independent immutable implementation review, 2026-12-01
Reviewer: `review_495`, independent of execution. Reviewed immutable `667939bf56a6d59de2a9dc3e0e6a24ff9d066a9a` against main `629701c496152ecc839ffb62122072431c1b9c99`, active `description-position-formatting.md`, existing parser/reader tests, and installed ruamel representer/emitter source. No executor tests were rerun.

- Findings: no critical, significant or minor implementation defect found. `OsmosisRepresenter` tracks live mapping/list ancestors separately from alias retention and restores container/key context with `finally`. Its key/value guard prevents a shared string object in `name`, `description` and nested metadata from inheriting column-description formatting incorrectly. MappingProxy remains a mapping; aliases return through the same cleanup. No emitter-position inference or ruamel implementation copy was introduced.
- Indentation review: block mapping-to-sequence values are indentless; sequence-to-child uses configured sequence indentation, and mapping-to-mapping uses mapping indentation. Reader path calculation applies the corresponding transitions. Tests derive exact available width from actual emitted `description` position, independently of the new helpers, for models/sources with `(2,4,2)`, `(3,5,2)`, `(4,4,2)`, `(2,6,3)` and widths60/100. This avoids merely restating the implementation formula. Offset affects dash placement, while tested description-key positioning remains correctly measured.
- Assertion audit: short descriptions stay plain at first/later positions across50-column resources and after preceding siblings disappear; exact-width remains ordinary and one-over folds; quoted read/write agrees and preserves unrelated quoted YAML; explicit folded/literal scalars, multiline/boolean handling, model-level87/88 threshold and same-handler round trips remain covered. #311 lengths80–87 fold at every tested model/source position without trailing whitespace. Alias identity, MappingProxy, exception cleanup and shared scalar identity have explicit controls. Actual CLI regression uses ten models and ten source tables, dry-run bytes/mtime, two normal refactor runs,100plain short descriptions, long/multiline content/style, preserved exposure and absent consumer database.
- Verdict: **pass** for immutable implementation and regression design. Recorded Core1.12 new-unit/existing-schema result is85passed with the real CLI case deselected; pending real CLI/Core1.8, exact-head CI and post-main validation remain integration gates and are not inferred from this review.
- Residual risk: no blanket normalization of authored block styles, no new multiline-value policy and no dependency/adapter changes. Indentation evidence covers the named valid block-layout configurations; it is not certification of every possible ruamel flow/comment layout. Existing flow/whitespace tests remain unchanged. No warehouse invocation or release publication is part of this fix.

### Final local verification
- On immutable implementation `667939bf56a6d59de2a9dc3e0e6a24ff9d066a9a`, Core1.8.10 command `PYTHONPATH=src /tmp/osmosis-diff-core18-env/bin/python -m pytest tests/test_description_position.py tests/core/test_schema.py -q` completed **86passed in8.30s**, `/tmp/osmosis-495-schema18.log`. This includes37newunitcases,1actualCLIcase (dry-run plus two ordinary refactors), and48existing schema cases. No warehouse was used or consumer DB created.
- Final Core1.12.7 CLI command `PYTHONPATH=src /tmp/osmosis-diff-core12-env/bin/python -m pytest tests/test_description_position.py::test_refactor_preserves_short_description_style_through_cli -q` completed **1passed in7.18s**, `/tmp/osmosis-495-cli12-final.log`. Together with the85passing final unit/existing cases above, all86distinct scoped tests have passing observations on each baseline. No full local repository matrix is claimed; normal remote CI remains required.
- Final Ruff check, Ruff format--check and git diff--check passed on parser.py, reader.py and new tests. Basedpyright with explicit Core1.12 interpreter examined39files: **0errors,2052warnings**, `/tmp/osmosis-495-types.json`; process exit1 is warning-policy, not a successful exit claim. New representer-boundary warning categories observed are dynamic `Any`, implicit overrides, unannotated class attribute and deprecated `typing.Mapping` use; no type error or suppression was introduced. This is not a baseline-warning-delta claim.
- Tests prove direct dump, loaded quoted read/write, real model/source refactor, same-handler and repeated round-trip behavior. Explicit folded/literal blocks, boolean-like quoting, unrelated exposure data and default legacy model threshold are retained. General arbitrary flow constructs, live adapters/warehouses and all possible YAML indentation configurations beyond exercised settings are not certified.
- Runtime/test files remain unchanged after immutable review. Integration owner controls remote publication, exact-head CI and merge/main/release receipts.

### Integration refresh after #497
- Integration owner fetched new main `ab6ed105be9ec04c428be712040c6237afcec645` and requested bounded revalidation before merging. Rebased the three formatter commits cleanly onto it. Main's intervening delta contains only `.10x/tickets/2026-12-01-anthropic-496.md`, synthesis docs, `core/llm.py` and its tests; these files were not edited by this executor.
- Rebased implementation is `82c130f`; integrated validation head `54839f9d7228fdd3e22f62e217f0402cc3621b5b`, tree `4fac766c35ee2ea049a33b832df6c5bfc17ba27f`. `git diff 667939bf56a6d59de2a9dc3e0e6a24ff9d066a9a HEAD -- src/dbt_osmosis/core/schema/parser.py src/dbt_osmosis/core/schema/reader.py tests/test_description_position.py` is empty: reviewed formatter source/tests are unchanged.
- Re-ran the exact bounded86test suite sequentially on both baselines using `PYTHONPATH=src <interpreter> -m pytest tests/test_description_position.py tests/core/test_schema.py -q`. Core1.12 interpreter `/tmp/osmosis-diff-core12-env/bin/python`: **86passed in9.41s**, `/tmp/osmosis-495-integrated-core12.log`. Core1.8 interpreter `/tmp/osmosis-diff-core18-env/bin/python`: **86passed in8.43s**, `/tmp/osmosis-495-integrated-core18.log`. An initial invocation used a mistyped workdir and created no process; the corrected command is the one recorded here.
- `git diff --check` passes. Formatter Ruff/type evidence above still covers byte-identical source; no redundant type/lint run was added. Independent integration review and fresh exact-head full CI remain required; no remote action or workflow cancellation was performed by this executor.
