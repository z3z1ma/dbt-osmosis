"""Dbt project configuration and context management.

This module provides a high-level interface to dbt-core for dbt-osmosis.
It wraps dbt-core-interface to provide a cleaner API and reduce coupling to
internal dbt-core modules.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import threading
import time
import typing as t
from dataclasses import dataclass, field
from pathlib import Path
from threading import get_ident
from types import ModuleType

# Type imports for compatibility
from dbt.adapters.base.impl import BaseAdapter
from dbt.contracts.graph.manifest import Manifest
from dbt.contracts.graph.nodes import ModelNode

# Import from dbt-core-interface instead of internal dbt modules
from dbt_core_interface import DbtConfiguration as InterfaceDbtConfiguration
from dbt_core_interface import DbtProject as InterfaceDbtProject
from packaging.version import parse as parse_version
from typing_extensions import Self

from dbt_osmosis.core import logger

# Import dbt version for compatibility checking
# Use a try/except in case the version module structure changes
try:
    from dbt.version import get_installed_version

    _raw_version = str(get_installed_version())
    # Version may be returned as "=1.10.17" or similar, strip the prefix
    _dbt_version = _raw_version.lstrip("=")
except (ImportError, AttributeError):
    try:
        from dbt import version as _dbt_version_module

        _dbt_version = getattr(_dbt_version_module, "__version__", "1.8.0")
    except (ImportError, AttributeError):
        _dbt_version = "1.8.0"

# Regex to extract version number from manifest schema URL
# Matches "/v12.json" at the end of "https://schemas.getdbt.com/dbt/manifest/v12.json"
_SCHEMA_VERSION_RE = re.compile(r"/v(\d+)(?:\.json)?$")
_KNOWN_FUSION_MANIFEST_SCHEMA_VERSIONS = {20}


def _set_project_manifest(project: InterfaceDbtProject, manifest: Manifest) -> None:
    """Replace a dbt-core-interface project manifest through a narrow shim.

    dbt-core-interface exposes ``DbtProject.manifest`` as read-only in supported
    versions. Until it provides a public mutation API, isolate the private
    storage write here so compatibility debt is explicit and easy to audit.
    """
    manifest_property = getattr(type(project), "manifest", None)
    if isinstance(manifest_property, property) and manifest_property.fset is not None:
        manifest_property.fset(project, manifest)
        return

    object.__setattr__(project, "_DbtProject__manifest", manifest)  # noqa: PLC2801 - bypass the read-only interface shim


def _cleanup_stale_adapter(registered_adapter: object, adapter_type: str) -> None:
    """Release connections held by a stale adapter before rebinding the factory.

    dbt adapter implementations do not expose one stable cleanup method across
    supported versions. Prefer the modern ``cleanup_connections`` method when it
    exists, but fall back to ``close_all_connections`` for older adapters.
    """
    cleanup = getattr(registered_adapter, "cleanup_connections", None)
    if callable(cleanup):
        cleanup()
        return

    close_all = getattr(registered_adapter, "close_all_connections", None)
    if callable(close_all):
        close_all()
        return

    logger.debug(
        ":information_source: Stale adapter '%s' exposes no known cleanup hook; rebinding directly",
        adapter_type,
    )


def _detect_fusion_manifest(project_dir: str) -> bool:
    """Check if the target directory contains a manifest produced by dbt Fusion.

    dbt Fusion is a standalone Rust-based engine with known manifest evidence
    distinct from dbt-core's manifest schema history. When teams run both
    dbt-core and Fusion side by side, this detection ensures dbt-osmosis outputs
    Fusion-compatible YAML even if the installed dbt-core is older.

    The check reads the existing manifest.json before osmosis re-parses the
    project, since parsing via dbt-core would overwrite it with a v12 manifest.

    Args:
        project_dir: Path to the dbt project root.

    Returns:
        True if an existing manifest proves the project was last parsed by dbt Fusion.
    """
    manifest_path = Path(project_dir) / "target" / "manifest.json"
    if not manifest_path.exists():
        # PATH contents are not project evidence: a globally installed Fusion binary
        # does not mean this project was parsed with Fusion.
        return False

    try:
        with open(manifest_path) as f:
            # Read only the first 4KB — metadata is always near the top of the manifest,
            # and full manifests can be 100MB+ for large projects.
            header = f.read(4096)
        schema_match = re.search(r'"dbt_schema_version"\s*:\s*"([^"]+)"', header)
        schema_version = schema_match.group(1) if schema_match else ""
        match = _SCHEMA_VERSION_RE.search(schema_version)
        if match:
            version_num = int(match.group(1))
            if version_num in _KNOWN_FUSION_MANIFEST_SCHEMA_VERSIONS:
                logger.info(
                    ":rocket: Fusion manifest detected (schema v%d) at %s",
                    version_num,
                    manifest_path,
                )
                return True
            if version_num > 12:
                logger.debug(
                    ":information_source: Manifest schema v%d at %s is not known Fusion evidence; %s",
                    version_num,
                    manifest_path,
                    "leaving fusion_compat auto-detection to dbt version or explicit override",
                )
    except Exception as e:  # noqa: BLE001
        logger.debug(":information_source: Could not check manifest for Fusion: %s", e)

    return False


__all__ = [
    "DEFAULT_CONNECTION_TTL",
    "MAX_PREVIEW_LENGTH",
    "DbtConfiguration",
    "DbtProjectContext",
    "_reload_manifest",
    "config_to_namespace",
    "create_dbt_project_context",
    "discover_profiles_dir",
    "discover_project_dir",
]


def discover_project_dir() -> str:
    """Return the directory containing a dbt_project.yml if found, else the current dir. Checks DBT_PROJECT_DIR first if set."""
    if "DBT_PROJECT_DIR" in os.environ:
        project_dir = Path(os.environ["DBT_PROJECT_DIR"])
        if project_dir.is_dir():
            logger.info(":mag: DBT_PROJECT_DIR detected => %s", project_dir)
            return str(project_dir.resolve())
        logger.warning(":warning: DBT_PROJECT_DIR %s is not a valid directory.", project_dir)
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if (p / "dbt_project.yml").exists():
            logger.info(":mag: Found dbt_project.yml at => %s", p)
            return str(p.resolve())
    logger.info(":mag: Defaulting to current directory => %s", cwd)
    return str(cwd.resolve())


def discover_profiles_dir(project_dir: str | os.PathLike[str] | None = None) -> str:
    """Return the directory containing a profiles.yml if found, else ~/.dbt.

    Search order:
    1. DBT_PROFILES_DIR when set to a valid directory
    2. The current working directory
    3. The provided or discovered dbt project root
    4. ~/.dbt
    """
    if "DBT_PROFILES_DIR" in os.environ:
        profiles_dir = Path(os.environ["DBT_PROFILES_DIR"])
        if profiles_dir.is_dir():
            logger.info(":mag: DBT_PROFILES_DIR detected => %s", profiles_dir)
            return str(profiles_dir.resolve())
        logger.warning(":warning: DBT_PROFILES_DIR %s is not a valid directory.", profiles_dir)
    cwd = Path.cwd().resolve()
    if (cwd / "profiles.yml").exists():
        logger.info(":mag: Found profiles.yml in current directory.")
        return str(cwd)
    resolved_project_dir = (
        Path(project_dir).resolve() if project_dir is not None else Path(discover_project_dir())
    )
    if resolved_project_dir != cwd and (resolved_project_dir / "profiles.yml").exists():
        logger.info(":mag: Found profiles.yml in project root => %s", resolved_project_dir)
        return str(resolved_project_dir)
    home_profiles = str(Path.home() / ".dbt")
    logger.info(":mag: Defaulting to => %s", home_profiles)
    return home_profiles


@dataclass
class DbtConfiguration:
    """Configuration for a dbt project.

    This is a simplified configuration class that maps to dbt-core-interface's
    DbtConfiguration while maintaining dbt-osmosis-specific settings.
    """

    project_dir: str = field(default_factory=discover_project_dir)
    profiles_dir: str = field(default_factory=discover_profiles_dir)
    target: str | None = None
    profile: str | None = None
    threads: int | None = None
    single_threaded: bool | None = None
    vars: dict[str, t.Any] = field(default_factory=dict)
    quiet: bool = True
    disable_introspection: bool = False  # Internal

    def __post_init__(self) -> None:
        if self.threads and self.threads > 1:
            self.single_threaded = False

    def to_interface_config(self) -> InterfaceDbtConfiguration:
        """Convert to dbt-core-interface DbtConfiguration."""
        return InterfaceDbtConfiguration(
            project_dir=self.project_dir,
            profiles_dir=self.profiles_dir,
            target=self.target,
            profile=self.profile,
            threads=self.threads or 1,
            vars=self.vars,
            quiet=self.quiet,
            use_experimental_parser=True,
            static_parser=True,
            partial_parse=True,
            defer=True,
            favor_state=False,
        )


# Constants
MAX_PREVIEW_LENGTH = 100
DEFAULT_CONNECTION_TTL = 3600.0


@dataclass
class DbtProjectContext:
    """A data object that includes references to the dbt project.

    This class wraps dbt-core-interface's DbtProject to provide a cleaner
    API for dbt-osmosis while maintaining backwards compatibility.

    Lazy Adapter Initialization:
        The DbtProject uses lazy initialization for the adapter property to defer
        connection overhead until actually needed. This pattern avoids establishing
        database connections during context creation when they may not be used,
        improving startup performance and reducing resource consumption. The
        connection_ttl field implements TTL-based connection recycling on top of
        this lazy initialization to refresh stale connections in long-running
        processes.

    Thread-safety: The underlying DbtProject handles thread safety for
    adapter and manifest access. Additional mutexes protect manifest reload
    operations to prevent concurrent modifications.

    Resource Management:
        The context manager should be used to ensure connections are properly closed:
            with create_dbt_project_context(config) as context:
                ...  # use context
        Or explicitly call close() when done:
            context = create_dbt_project_context(config)
            try:
                ...  # use context
            finally:
                context.close()
    """

    config: DbtConfiguration
    """The configuration for the dbt project"""

    _project: InterfaceDbtProject | None = field(default=None, init=False, repr=False)
    """The underlying dbt-core-interface DbtProject instance"""

    connection_ttl: float = DEFAULT_CONNECTION_TTL
    """Max time in seconds to keep a db connection alive before recycling it.

    Defaults to DEFAULT_CONNECTION_TTL. Connection recycling ensures stale connections
    are refreshed, preventing timeouts and connection leaks in long-running processes.
    """

    _manifest_mutex: threading.RLock = field(default_factory=threading.RLock, init=False)
    """Lock protecting manifest reload operations.

    Thread-safety: Use this lock to synchronize manifest reload operations.
    The underlying DbtProject has its own thread-safety mechanisms; this
    additional lock provides extra protection for manifest reloads.

    Uses RLock (reentrant lock) to allow nested acquisitions within the same thread,
    which is necessary because the adapter property may be accessed while holding
    this lock (e.g., in compile_sql_code).
    """

    _connection_created_at: dict[int, float] = field(default_factory=dict, init=False)
    """Per-thread connection creation timestamps for TTL tracking.

    Thread-safety: Protected by DbtProject's internal locks. Keys are thread IDs.
    """

    _closed: bool = field(default=False, init=False, repr=False)
    """Track whether the context has been closed to prevent double-cleanup.

    Thread-safety: Protected by _manifest_mutex when checking/setting.
    """

    dbt_version: str = field(init=False, repr=True)
    """The dbt-core version being used (e.g., "1.10.0")."""

    is_dbt_v1_9_6_or_greater: bool = field(init=False, repr=False)
    """Whether the dbt version is 1.9.6 or higher.

    This is used for Fusion-compatible YAML output where meta/tags can be
    nested inside the config block at the column level. Below 1.9.6, column-
    level config is silently ignored by dbt-core, causing data loss.
    """

    is_fusion_manifest: bool = field(init=False, repr=False)
    """Whether a dbt Fusion manifest was detected in the target directory.

    dbt Fusion is a standalone Rust-based engine with known manifest evidence
    (for example schema v20). When True, fusion_compat should be enabled
    regardless of the installed dbt-core version, since the project is being
    actively built with Fusion.
    """

    is_dbt_v1_10_or_greater: bool = field(init=False, repr=False)
    """Whether the dbt version is 1.10.0 or higher.

    This is used for compatibility handling of the meta/tags namespace change
    in dbt 1.10, where these fields moved from top-level to the config block.
    """

    def __enter__(self) -> Self:
        """Enter the context manager.

        Returns:
            self for use in with statements

        """
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        """Exit the context manager, ensuring connections are closed.

        Args:
            _exc_type: Exception type if an exception was raised
            _exc_val: Exception value if an exception was raised
            _exc_tb: Exception traceback if an exception was raised

        """
        self.close()

    def close(self) -> None:
        """Close the adapter connections and cleanup resources.

        This method is idempotent - calling it multiple times is safe.
        It should be called when the DbtProjectContext is no longer needed
        to prevent connection leaks.

        Thread-safety: This method is thread-safe and can be called from any thread.
        """
        with self._manifest_mutex:
            if self._closed:
                return

            try:
                if self._project is not None and hasattr(self._project, "adapter"):
                    adapter = self._project.adapter
                    if hasattr(adapter, "connections"):
                        logger.debug(":lock: Closing adapter connections")
                        # Use cleanup_all() instead of close() because close() requires
                        # a connection parameter. cleanup_all() closes all open connections.
                        if hasattr(adapter.connections, "cleanup_all"):
                            adapter.connections.cleanup_all()
                        elif hasattr(adapter.connections, "close_all_connections"):
                            # Fallback for adapters that have close_all_connections
                            adapter.connections.close_all_connections()  # pyright: ignore[reportAttributeAccessIssue]
            except Exception as e:  # noqa: BLE001
                logger.warning(":warning: Error closing adapter connections: %s", e)
            finally:
                self._closed = True

    @classmethod
    def from_project(
        cls,
        config: DbtConfiguration,
        project: InterfaceDbtProject,
        *,
        is_fusion_manifest: bool = False,
    ) -> DbtProjectContext:
        """Create a DbtProjectContext from an existing DbtProject instance.

        This is used internally to avoid creating the DbtProject twice.

        Args:
            config: The dbt project configuration
            project: The already-created DbtProject instance
            is_fusion_manifest: Whether a Fusion manifest was detected before parsing

        Returns:
            A DbtProjectContext wrapping the DbtProject

        """
        instance = cls(config=config)
        instance._project = project
        instance.dbt_version = _dbt_version
        instance.is_dbt_v1_9_6_or_greater = parse_version(_dbt_version) >= parse_version("1.9.6")
        instance.is_dbt_v1_10_or_greater = parse_version(_dbt_version) >= parse_version("1.10.0")
        instance.is_fusion_manifest = is_fusion_manifest
        return instance

    @property
    def runtime_cfg(self):
        """Get the dbt runtime config.

        Delegates to the underlying DbtProject's runtime_config.
        """
        assert self._project is not None, "DbtProjectContext not initialized"
        return self._project.runtime_config

    @property
    def manifest(self) -> Manifest:
        """Get the dbt project manifest.

        Delegates to the underlying DbtProject's manifest.
        """
        assert self._project is not None, "DbtProjectContext not initialized"
        return self._project.manifest

    @manifest.setter
    def manifest(self, value: Manifest) -> None:
        """Set the dbt project manifest.

        This allows manifest reloading while maintaining the same DbtProject instance.
        """
        assert self._project is not None, "DbtProjectContext not initialized"
        _set_project_manifest(self._project, value)

    @property
    def sql_parser(self):
        """Get the SQL parser.

        Delegates to the underlying DbtProject's sql_parser property.
        """
        assert self._project is not None, "DbtProjectContext not initialized"
        return self._project.sql_parser

    @property
    def macro_parser(self):
        """Get the macro parser.

        Delegates to the underlying DbtProject's macro_parser property.
        """
        assert self._project is not None, "DbtProjectContext not initialized"
        return self._project.macro_parser

    @property
    def adapter(self) -> BaseAdapter:
        """Get the dbt adapter instance.

        Delegates to the underlying DbtProject's adapter property.
        Implements TTL-based connection recycling.
        """
        with self._manifest_mutex:
            if not hasattr(self, "_connection_created_at"):
                self._connection_created_at = {}

            ident = get_ident()
            current_time = time.time()
            last_created = self._connection_created_at.get(ident, 0.0)

            if current_time - last_created > self.connection_ttl:
                logger.info(
                    ":hourglass_flowing_sand: Connection expired for thread => %s, refreshing",
                    ident,
                )
                # Force adapter refresh by clearing and reacquiring
                assert self._project is not None, "DbtProjectContext not initialized"
                adapter = self._project.adapter
                # Trigger connection refresh by accessing connections
                if hasattr(adapter, "connections"):
                    try:
                        adapter.connections.release()
                        adapter.connections.clear_thread_connection()
                        adapter.acquire_connection()
                    except Exception:  # noqa: BLE001, S110
                        # If refresh fails, continue with existing adapter
                        pass
                self._connection_created_at[ident] = current_time

            assert self._project is not None, "DbtProjectContext not initialized"
            return self._project.adapter

    @property
    def manifest_mutex(self) -> threading.RLock:
        """Return the manifest mutex for thread safety.

        Thread-safety: Use this lock to synchronize manifest reload operations.
        """
        return self._manifest_mutex


def _add_cross_project_references(
    manifest: Manifest,
    dbt_loom: ModuleType,
    project_name: str,
) -> Manifest:
    """Add cross-project references to the dbt manifest from dbt-loom defined manifests.

    Wraps dbt_loom API calls with error handling to prevent failures from breaking
    the manifest loading process.
    """
    loom_manifests = _load_loom_manifests(dbt_loom, project_name)
    if loom_manifests is None:
        return manifest

    logger.info(":arrows_counterclockwise: Loaded dbt loom manifests!")
    loomnodes: list[ModelNode] = []
    for name, loom_manifest in loom_manifests.items():
        if not loom_manifest.get("nodes"):
            continue
        loomnodes.extend(_parse_exposed_loom_nodes(loom_manifest))
        _merge_loom_nodes(manifest, loomnodes)
        logger.info(
            f":arrows_counterclockwise: added {len(loomnodes)} exposed nodes from {name} to the dbt manifest!",
        )
    return manifest


def _load_loom_manifests(dbt_loom: ModuleType, project_name: str) -> t.Mapping[str, t.Any] | None:
    try:
        loom = dbt_loom.dbtLoom(project_name)
        return loom.manifests
    except (AttributeError, KeyError, TypeError) as e:
        logger.warning(":warning: Failed to load dbt loom manifests: %s", e)
    except Exception as e:  # noqa: BLE001
        logger.warning(":warning: Unexpected error loading dbt loom manifests: %s", e)
    return None


def _iter_exposed_loom_model_dicts(
    loom_manifest: t.Mapping[str, t.Any],
) -> t.Iterator[t.Mapping[str, t.Any]]:
    for node in (loom_manifest.get("nodes") or {}).values():
        if (
            node.get("access")
            and node.get("access") != "protected"
            and node.get("resource_type") == "model"
        ):
            yield node


def _parse_exposed_loom_nodes(
    loom_manifest: t.Mapping[str, t.Any],
) -> list[ModelNode]:
    nodes: list[ModelNode] = []
    for node in _iter_exposed_loom_model_dicts(loom_manifest):
        try:
            nodes.append(ModelNode.from_dict(node))
        except Exception as e:  # noqa: BLE001
            logger.warning(
                ":warning: Failed to parse node %s from dbt loom: %s",
                node.get("unique_id", "unknown"),
                e,
            )
    return nodes


def _merge_loom_nodes(manifest: Manifest, nodes: t.Iterable[ModelNode]) -> None:
    for node in nodes:
        manifest.nodes[node.unique_id] = node


def _bind_project_adapter(project: InterfaceDbtProject) -> None:
    """Bind the current project adapter into dbt's global adapter registry.

    dbt-core-interface is responsible for creating the live adapter instance.
    dbt parser code still resolves adapters via the global AdapterFactory, so
    bootstrap must ensure that registry points at the adapter owned by the
    current project context instead of any stale adapter from a previous run.
    """
    from dbt.adapters.factory import FACTORY

    adapter_type = project.runtime_config.credentials.type
    project_adapter = getattr(project.runtime_config, "adapter", None)

    if project_adapter is None:
        raise RuntimeError(
            f"dbt-core-interface did not initialize adapter '{adapter_type}' during project bootstrap.",
        )

    registered_adapter = FACTORY.adapters.get(adapter_type)
    if registered_adapter is project_adapter:
        return

    if registered_adapter is not None:
        try:
            _cleanup_stale_adapter(registered_adapter, adapter_type)
        except Exception as e:  # noqa: BLE001
            logger.debug(
                ":information_source: Could not clean up stale adapter '%s' before rebinding: %s",
                adapter_type,
                e,
            )

    FACTORY.adapters[adapter_type] = project_adapter

    if registered_adapter is None:
        logger.info(
            ":white_check_mark: Registered project adapter '%s' in FACTORY.adapters",
            adapter_type,
        )
    else:
        logger.info(
            ":white_check_mark: Rebound FACTORY.adapters['%s'] to the current project adapter",
            adapter_type,
        )


def create_dbt_project_context(config: DbtConfiguration) -> DbtProjectContext:
    """Build a DbtProjectContext from a DbtConfiguration.

    This creates a DbtProject instance using dbt-core-interface and wraps it
    in a DbtProjectContext for backwards compatibility with existing dbt-osmosis code.

    Args:
        config: The dbt project configuration

    Returns:
        A DbtProjectContext with initialized manifest, adapter, and parsers

    """
    logger.info(":wave: Creating DBT project context using config => %s", config)

    # Check for a Fusion-generated manifest BEFORE parsing, since dbt-core's
    # parser will overwrite it with a v12 manifest. This allows teams running
    # both dbt Fusion and dbt-core to get fusion_compat=True automatically.
    is_fusion = _detect_fusion_manifest(config.project_dir)

    # Create the interface config
    interface_config = config.to_interface_config()

    # Create DbtProject instance (this loads the manifest)
    project = InterfaceDbtProject.from_config(interface_config)
    _bind_project_adapter(project)

    # Handle dbt-loom cross-project references if available
    try:
        dbt_loom = importlib.import_module("dbt_loom")
    except ImportError:
        logger.debug(
            ":information_source: dbt_loom not available, skipping cross-project references",
        )
    else:
        try:
            manifest = _add_cross_project_references(
                project.manifest,
                dbt_loom,
                project.project_name,
            )
            _set_project_manifest(project, manifest)
        except Exception as e:  # noqa: BLE001
            logger.warning(":warning: Failed to add cross-project references from dbt_loom: %s", e)

    logger.info(":sparkles: DbtProjectContext successfully created!")

    # Create the context wrapper with the existing project
    return DbtProjectContext.from_project(
        config=config, project=project, is_fusion_manifest=is_fusion
    )


def _reload_manifest(context: DbtProjectContext) -> None:
    """Reload the dbt project manifest. Useful for picking up mutations.

    This uses DbtProject's parse_project method to reload the manifest
    from disk, ensuring all changes are picked up.

    Args:
        context: The DbtProjectContext to reload the manifest for

    """
    logger.info(":arrows_counterclockwise: Reloading the dbt project manifest!")
    with context.manifest_mutex:
        assert context._project is not None, "DbtProjectContext not initialized"
        # Use DbtProject's parse_project to reload
        context._project.parse_project(write_manifest=False)
        logger.info(":white_check_mark: Manifest reloaded => %s", context.manifest.metadata)


def config_to_namespace(config: DbtConfiguration) -> argparse.Namespace:
    """Convert a DbtConfiguration to an argparse.Namespace for backwards compatibility.

    This function is maintained for backwards compatibility with code that expects
    an argparse.Namespace object. The dbt-core-interface uses DbtConfiguration directly.

    Args:
        config: The DbtConfiguration to convert

    Returns:
        An argparse.Namespace with the same attributes as the config

    """
    return argparse.Namespace(
        project_dir=config.project_dir,
        profiles_dir=config.profiles_dir,
        target=config.target,
        profile=config.profile,
        threads=config.threads,
        single_threaded=config.single_threaded,
        vars=config.vars,
        quiet=config.quiet,
        disable_introspection=config.disable_introspection,
    )
