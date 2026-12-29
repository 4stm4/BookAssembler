"""Plugin loader — discover, verify, and load plugins (RFC 0010 §4)."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.errors import ErrorCategory, KAEError
from src.plugins.manifest import PluginManifest
from src.plugins.semver import satisfies
from src.plugins.signing import (
    MAX_PLUGIN_PACKAGE_BYTES,
    PluginFiles,
    build_plugin_payload_from_files,
    read_plugin_files,
    verify_plugin_with_trusted_key,
)
from src.version import KAE_CORE_VERSION

log = logging.getLogger(__name__)


class PluginLoadError(KAEError):
    category = ErrorCategory.PLUGIN_LOAD_FAILURE


@dataclass(frozen=True)
class PluginPackage:
    """A discovered plugin manifest paired with its real on-disk directory."""

    manifest: PluginManifest
    path: Path
    # Immutable captured bytes authenticated during discovery. Runtime never
    # imports code from the subsequently mutable installation directory.
    files: PluginFiles = ()


class PluginRegistry:
    """Discovers and verifies plugins from a directory."""

    def __init__(self, plugins_dir: Path, trusted_keys_dir: Optional[Path] = None) -> None:
        self._plugins_dir = plugins_dir
        self._trusted_keys_dir = trusted_keys_dir or (plugins_dir / "trusted_keys")
        self._manifests: Dict[str, PluginManifest] = {}
        self._packages: Dict[str, PluginPackage] = {}

    def discover(self) -> List[PluginManifest]:
        return [package.manifest for package in self.discover_packages()]

    def discover_packages(self, *, deduplicate: bool = True) -> List[PluginPackage]:
        if not self._plugins_dir.is_dir():
            return []
        packages: List[PluginPackage] = []
        seen_ids: set[str] = set()
        for entry in sorted(self._plugins_dir.iterdir()):
            if entry.is_symlink():
                log.warning("Plugin directory %s is a symlink, skipping", entry.name)
                continue
            if not entry.is_dir():
                continue
            if (
                entry.name == "trusted_keys"
                or entry.resolve() == self._trusted_keys_dir.resolve()
            ):
                continue
            manifest_path = entry / "plugin.yaml"
            if manifest_path.is_symlink():
                log.warning("Plugin manifest %s is a symlink, skipping", manifest_path)
                continue
            if not manifest_path.is_file():
                log.warning("Plugin dir %s has no plugin.yaml, skipping", entry.name)
                continue
            try:
                with manifest_path.open("rb") as stream:
                    raw_manifest = stream.read(MAX_PLUGIN_PACKAGE_BYTES + 1)
                if len(raw_manifest) > MAX_PLUGIN_PACKAGE_BYTES:
                    raise ValueError("plugin.yaml exceeds package size limit")
                manifest = PluginManifest.from_yaml(raw_manifest.decode("utf-8"))
                _validate_manifest(manifest)
            except Exception as e:
                log.warning("Failed to parse %s: %s", manifest_path, e)
                continue
            if not manifest.id:
                log.warning("Plugin manifest %s has no id, skipping", manifest_path)
                continue
            if deduplicate:
                if manifest.id in seen_ids:
                    log.warning("Duplicate plugin id %s, skipping %s", manifest.id, entry)
                    continue
                seen_ids.add(manifest.id)
            package = PluginPackage(manifest=manifest, path=entry.resolve())
            packages.append(package)
        return packages

    def discover_verified(self) -> List[PluginPackage]:
        self._manifests = {}
        self._packages = {}
        verified: List[PluginPackage] = []
        verified_ids: set[str] = set()
        # Deduplicate only after signature verification so an unsigned package
        # sorted earlier cannot shadow a validly signed plugin with the same id.
        for package in self.discover_packages(deduplicate=False):
            if package.manifest.id in verified_ids:
                log.warning("Duplicate verified plugin id %s, skipping %s", package.manifest.id, package.path)
                continue
            try:
                files = read_plugin_files(package.path)
                snapshot_manifest = PluginManifest.from_yaml(
                    dict(files)["plugin.yaml"].decode("utf-8")
                )
                _validate_manifest(snapshot_manifest)
                if snapshot_manifest != package.manifest:
                    raise ValueError("plugin.yaml changed during discovery")
                payload = build_plugin_payload_from_files(files)
            except Exception as exc:
                log.warning("Cannot build payload for plugin %s: %s", package.manifest.id, exc)
                continue
            if self.verify_and_register(package.manifest, payload):
                authenticated = PluginPackage(package.manifest, package.path, files)
                verified_ids.add(package.manifest.id)
                self._packages[package.manifest.id] = authenticated
                verified.append(authenticated)
        return verified

    def verify_and_register(self, manifest: PluginManifest, plugin_bytes: bytes) -> bool:
        try:
            _validate_manifest(manifest)
            compatible = satisfies(KAE_CORE_VERSION, manifest.kae_core_version)
        except ValueError as e:
            log.warning("Plugin %s has a malformed manifest: %s", manifest.id, e)
            return False
        if not compatible:
            log.warning(
                "Plugin %s requires kae_core_version %s, core is %s, rejecting",
                manifest.id,
                manifest.kae_core_version,
                KAE_CORE_VERSION,
            )
            return False

        if not manifest.signature or not manifest.pubkey_id:
            log.warning("Plugin %s has no signature, rejecting", manifest.id)
            return False
        ok = verify_plugin_with_trusted_key(
            plugin_bytes,
            manifest.signature,
            manifest.pubkey_id,
            self._trusted_keys_dir,
        )
        if not ok:
            log.warning("Plugin %s signature verification failed", manifest.id)
            return False
        self._manifests[manifest.id] = manifest
        log.info("Plugin %s v%s registered", manifest.id, manifest.version)
        return True

    def get_manifest(self, plugin_id: str) -> Optional[PluginManifest]:
        return self._manifests.get(plugin_id)

    def get_package(self, plugin_id: str) -> Optional[PluginPackage]:
        return self._packages.get(plugin_id)

    @property
    def registered_plugins(self) -> Dict[str, PluginManifest]:
        return dict(self._manifests)


def _validate_manifest(manifest: PluginManifest) -> None:
    """Reject malformed YAML values before they enter runtime factory logic."""
    for name in (
        "id", "name", "version", "kae_core_version", "author", "license",
        "signature", "pubkey_id",
    ):
        if not isinstance(getattr(manifest, name), str):
            raise ValueError(f"Manifest {name} must be a string")
    if not manifest.id.strip():
        raise ValueError("Manifest id must not be empty")
    permissions = manifest.permissions
    for name in ("krm_permissions", "rg_permissions", "kg_permissions"):
        values = getattr(permissions, name)
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError(f"Manifest {name} must be a list of strings")
    if not isinstance(permissions.allow_network, bool):
        raise ValueError("Manifest allow_network must be a boolean")
    for name, minimum in (("max_memory_mb", 0), ("timeout_seconds", 1)):
        value = getattr(permissions, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Manifest {name} must be an integer >= {minimum}")
    for category, entries in manifest.entry_points.items():
        if not isinstance(category, str):
            raise ValueError("Manifest entry point category must be a string")
        for entry in entries:
            if not isinstance(entry.class_path, str) or not isinstance(entry.target_recipe, str):
                raise ValueError("Manifest entry point class and target_recipe must be strings")
