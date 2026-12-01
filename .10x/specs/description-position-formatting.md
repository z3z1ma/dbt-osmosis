Status: active
Created: 2026-12-01
Updated: 2026-12-01

# Position-independent nested description formatting

## Contract and provenance
Issue #495 by @kkawazoe is independently reproduced on main629701c: direct ruamel0.19.1 dump produces45plain/5folded short descriptions in10models×5columns and in10source tables×5columns. Real `yaml refactor` produces85plain/15folded among100short descriptions, repeats the wrong style stably, and creates no consumer database. Installed ruamel retains alias objects cumulatively and serializes only after representation; neither keeper length nor emitter position is live ancestry. Parent activated this bounded correction on2026-12-01.

Nested column description style MUST depend on scalar content, configured width and actual block indentation, not preceding objects, sibling count or first/later column position. Real traversal ancestry MAY be tracked during representation, but MUST be restored on normal and exceptional return, including alias paths. Quote normalization and representation MUST agree on nested column indentation.

At exact available width a short single-line column description MUST retain ordinary scalar style; one character beyond it MUST retain the established folded style behavior. The #311 nested80–83character description protection and whitespace-cleanup convergence MUST remain. Mapping/sequence/offset settings MUST be checked against actual emitted indentation, not just mapping-depth arithmetic.

The established model-level description threshold, non-description behavior, scalar semantics, explicit folded/literal styles, multiline handling, boolean-like quoting, aliases and MappingProxy support MUST remain. Existing author block styles MUST NOT be blanket stripped to solve the bug.

## Scenarios and acceptance
- Given model/source resources with multiple preceding siblings and columns, identical short descriptions retain identical plain style at first and later positions.
- Given nested long descriptions at first and later positions, default and configured width/indent combinations preserve correct folded style at the measured boundary without line-end whitespace.
- Given loaded YAML with quoted managed descriptions or explicit block scalars, read/write and real `yaml refactor` preserve existing contracts and converge on repeat runs; unrelated sections remain semantically unchanged.
- Given reused handlers, aliases, MappingProxy and an exceptional representation path, traversal state does not leak into subsequent scalar formatting.

## Errors and exclusions
Existing serialization errors remain errors; cleanup MUST NOT mask them. No dependency, warehouse, publishing, general YAML policy or adapter changes. Tests use safe original local inputs. No new claim about all possible ruamel flow-style constructs is implied beyond exercised behavior; ordinary non-nested formatting remains unchanged.

## References
`.10x/tickets/2026-12-01-description-position.md`; https://github.com/z3z1ma/dbt-osmosis/issues/495; https://github.com/z3z1ma/dbt-osmosis/issues/311; parser.py/reader.py and tests/core/test_schema.py.
