import io
import re
import typing as t
from types import MappingProxyType

import ruamel.yaml
from ruamel.yaml.emitter import RoundTripEmitter
from ruamel.yaml.representer import RoundTripRepresenter

from dbt_osmosis.core import logger

__all__ = [
    "OsmosisYAML",
    "create_yaml_instance",
]


MANAGED_RESOURCE_TOP_LEVEL_KEYS = frozenset({
    "models",
    "sources",
    "seeds",
    "unit_tests",
    "data_tests",
})
MANAGED_TOP_LEVEL_KEYS = frozenset({"version", *MANAGED_RESOURCE_TOP_LEVEL_KEYS})


class OsmosisEmitter(RoundTripEmitter):
    """Keep plain-scalar wrapping compatible with whitespace cleanup hooks."""

    def write_plain(self, text: t.Any, split: t.Any = True) -> None:
        stream, encoding = self.stream, self.encoding
        with io.StringIO() as staging:
            self.stream, self.encoding = staging, None
            try:
                super().write_plain(text, split)
            finally:
                self.stream, self.encoding = stream, encoding
            # Plain scalar line-end spaces are separation, unlike quoted or block content.
            rendered = re.sub(r" +(?=[\r\n])", "", staging.getvalue())
        stream.write(rendered.encode(encoding) if encoding else rendered)


class OsmosisRepresenter(RoundTripRepresenter):
    """Track live containers separately from ruamel's cumulative alias retention."""

    def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
        super().__init__(*args, **kwargs)
        self.containers: list[t.Any] = []
        self.representing_key = False
        self.mapping_key: t.Any = None

    def represent_data(self, data: t.Any) -> t.Any:
        if not isinstance(data, (t.Mapping, list)):
            return super().represent_data(data)
        previous_key = self.mapping_key
        self.mapping_key = None
        self.containers.append(data)
        try:
            return super().represent_data(data)
        finally:
            self.containers.pop()
            self.mapping_key = previous_key

    def represent_key(self, data: t.Any) -> t.Any:
        previous = self.representing_key
        self.representing_key = True
        try:
            node = super().represent_key(data)
        finally:
            self.representing_key = previous
        self.mapping_key = data
        return node


def _is_nested_column_description_value(
    dumper: OsmosisRepresenter,
    data: str,
) -> bool:
    if dumper.representing_key or dumper.mapping_key != "description" or len(dumper.containers) < 3:
        return False

    grandparent_mapping, parent_sequence, current_mapping = dumper.containers[-3:]
    if not isinstance(current_mapping, t.Mapping):
        return False
    if not isinstance(parent_sequence, list):
        return False
    if not isinstance(grandparent_mapping, t.Mapping):
        return False
    if not any(key == "description" and value is data for key, value in current_mapping.items()):
        return False
    return any(
        key == "columns" and value is parent_sequence for key, value in grandparent_mapping.items()
    )


def _partition_yaml_top_level_sections(
    data: t.Mapping[str, t.Any],
) -> tuple[dict[str, t.Any], dict[str, t.Any]]:
    """Split top-level YAML sections into dbt-osmosis-managed and preserved keys.

    dbt-osmosis only mutates a bounded subset of schema YAML sections. Every other
    top-level key must survive read/modify/write cycles unchanged so mixed schema
    files do not silently lose information.
    """
    managed: dict[str, t.Any] = {}
    preserved: dict[str, t.Any] = {}

    for key, value in data.items():
        target = managed if key in MANAGED_TOP_LEVEL_KEYS else preserved
        target[key] = value

    return managed, preserved


def _filter_yaml_content(data: dict[str, t.Any]) -> dict[str, t.Any]:
    """Filters a parsed YAML dictionary to only include keys relevant to dbt-osmosis.

    This prevents the tool from processing or being aware of semantic_models, macros, etc.
    """
    # Create a new dictionary containing only the allowed keys from the parsed file
    filtered_data, preserved_data = _partition_yaml_top_level_sections(data)

    # Log which keys were ignored for debugging and transparency
    ignored_keys = set(preserved_data.keys())
    if ignored_keys:
        logger.debug(
            ":magnifying_glass_left: Parser ignoring irrelevant top-level keys in YAML: %s",
            ignored_keys,
        )

    return filtered_data


class OsmosisYAML(ruamel.yaml.YAML):
    """A custom ruamel.yaml.YAML subclass that filters loaded data.

    This class extends ruamel.yaml to automatically filter out YAML keys that
    are not relevant to dbt-osmosis, such as semantic_models, macros, etc.
    This prevents the tool from accidentally processing or modifying content
    it shouldn't touch.

    The following keys are managed directly: version, models, sources, seeds,
    unit_tests, and data_tests. Other top-level keys are preserved on write but
    intentionally excluded from dbt-osmosis mutations.
    """

    def load(self, stream: t.Any) -> t.Any:
        """Loads a YAML stream and filters it for relevant dbt-osmosis content.

        Args:
            stream: The YAML stream to load (file-like object or string)

        Returns:
            The filtered YAML content, with only relevant keys preserved

        """
        # First, parse the YAML file into a standard dictionary using the parent method
        raw_data = super().load(stream)

        # If the parsed data is a dictionary, pass it through our content filter
        if isinstance(raw_data, dict):
            return _filter_yaml_content(raw_data)

        # If it's not a dictionary (e.g., an empty file parsing to None), return it as-is
        return raw_data


def create_yaml_instance(
    indent_mapping: int = 2,
    indent_sequence: int = 4,
    indent_offset: int = 2,
    width: int = 100,
    preserve_quotes: bool = False,
    default_flow_style: bool = False,
    encoding: str = "utf-8",
) -> ruamel.yaml.YAML:
    """Returns a ruamel.yaml.YAML instance configured with the provided settings."""
    logger.debug(":notebook: Creating ruamel.yaml.YAML instance with custom formatting.")
    y = OsmosisYAML()
    y.Emitter = OsmosisEmitter
    y.Representer = OsmosisRepresenter
    y.indent(mapping=indent_mapping, sequence=indent_sequence, offset=indent_offset)
    y.width = width
    y.preserve_quotes = preserve_quotes
    y.default_flow_style = default_flow_style
    y.encoding = encoding

    def str_representer(dumper: OsmosisRepresenter, data: str) -> t.Any:
        """Custom string representer for ruamel.yaml with intelligent multi-line formatting.

        This representer applies different YAML scalar styles based on string content:
        - Quoted style (double quotes) for YAML boolean-like values (yes/no/on/off)
        - Folded style (>) for long single-line strings exceeding configured width
        - Literal style (|) for multi-line strings to preserve newlines
        - Plain style for all other strings

        The function prevents ambiguous YAML values from being misinterpreted as booleans
        and applies sensible formatting rules for dbt model descriptions and documentation.

        Args:
            dumper: The ruamel.yaml RoundTripDumper instance
            data: The string value to represent

        Returns:
            A YAML scalar node with appropriate style

        """
        # https://github.com/commx/ruamel-yaml/blob/280677cf647912c599d8886000020d6ffbbb4216/resolver.py#L32
        if re.match(r"^(y|Y|yes|Yes|YES|n|N|no|No|NO|on|On|ON|off|Off|OFF)$", data):
            return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')
        newlines = len(data.splitlines())
        description_indent = 0
        if _is_nested_column_description_value(dumper, data):
            description_indent = sum(
                indent_sequence
                if isinstance(parent, list)
                else indent_mapping
                if isinstance(child, t.Mapping)
                else 0  # Block sequences used as mapping values are indentless.
                for parent, child in zip(dumper.containers, dumper.containers[1:])
            )
        description_threshold = (
            width - description_indent - len(f"description{y.prefix_colon or ''}: ")
        )
        if newlines == 1 and len(data) > description_threshold:
            return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=">")
        if newlines > 1:
            # Ensure the string ends with exactly one newline so ruamel.yaml emits
            # clip-chomp style (|) rather than strip-chomp style (|-).  A trailing
            # \n is the YAML literal-block convention and is not added to the Python
            # value on round-trip parse.
            normalized = data if data.endswith("\n") else data + "\n"
            return dumper.represent_scalar("tag:yaml.org,2002:str", normalized, style="|")
        return dumper.represent_scalar("tag:yaml.org,2002:str", data)

    def mapping_proxy_representer(
        dumper: ruamel.yaml.RoundTripDumper,
        data: MappingProxyType[str, t.Any],
    ) -> t.Any:
        """Representer for MappingProxyType to allow dumping read-only dicts.

        MappingProxyType is used internally by dbt-osmosis to provide read-only
        views of YAML data (e.g., from _get_node_yaml()). This representer converts
        it to a regular dict for YAML serialization.
        """
        return dumper.represent_mapping(
            "tag:yaml.org,2002:map",
            dict(data),
        )

    y.representer.add_representer(str, str_representer)
    y.representer.add_representer(MappingProxyType, mapping_proxy_representer)

    logger.debug(":notebook: YAML instance created => %s", y)
    return y
