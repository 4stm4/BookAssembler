"""Ed25519 plugin signing and verification (RFC 0020 §3)."""

import base64
import hashlib
import re
from pathlib import Path
from typing import Optional, Tuple

import yaml

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

_TRUSTED_KEYS_DIR = Path("plugins/trusted_keys")
_PAYLOAD_PREFIX = b"KAE-PLUGIN-PACKAGE-V1\0"
MAX_PLUGIN_PACKAGE_BYTES = 32 * 1024 * 1024
MAX_PLUGIN_PACKAGE_FILES = 4096
PluginFiles = Tuple[Tuple[str, bytes], ...]


def build_plugin_payload(plugin_dir: Path) -> bytes:
    """Return the deterministic digest signed for a plugin package.

    The signature field is blanked before canonicalizing ``plugin.yaml`` so a
    signature can be stored in the manifest without signing itself.  Every
    other regular file is covered too: changing executable plugin code after
    signing therefore invalidates the package.
    """
    return build_plugin_payload_from_files(read_plugin_files(plugin_dir))


def read_plugin_files(plugin_dir: Path) -> PluginFiles:
    """Capture a bounded, data-only snapshot of every signed package file.

    Python caches are not package content and are never copied to execution
    snapshots. Sourceless bytecode outside those caches is rejected: silently
    ignoring it would let Python import executable bytes not covered by a
    signature. Symlinks are rejected too.
    """
    if plugin_dir.is_symlink():
        raise ValueError("Plugin package directory must not be a symlink")
    root = plugin_dir.resolve()
    manifest_path = root / "plugin.yaml"
    if not manifest_path.is_file():
        raise ValueError(f"Plugin package {root} has no plugin.yaml")

    files = []
    total_bytes = 0
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts:
            continue
        if path.name == ".DS_Store":
            continue
        if path.is_symlink():
            raise ValueError(f"Plugin package contains a symlink: {relative}")
        if path.suffix.lower() in {".pyc", ".pyo"}:
            raise ValueError(f"Plugin package contains sourceless bytecode: {relative}")
        if path.is_file():
            if len(files) >= MAX_PLUGIN_PACKAGE_FILES:
                raise ValueError("Plugin package has too many files")
            # Bound the read itself; a changed file size cannot allocate an
            # unbounded buffer between stat() and read().
            with path.open("rb") as stream:
                raw = stream.read(MAX_PLUGIN_PACKAGE_BYTES - total_bytes + 1)
            total_bytes += len(raw)
            if total_bytes > MAX_PLUGIN_PACKAGE_BYTES:
                raise ValueError("Plugin package exceeds its size limit")
            files.append((relative.as_posix(), raw))
    return tuple(sorted(files))


def build_plugin_payload_from_files(files: PluginFiles) -> bytes:
    """Hash the exact captured bytes later used to launch the plugin."""
    if not any(relative == "plugin.yaml" for relative, _ in files):
        raise ValueError("Plugin package snapshot has no plugin.yaml")

    digest = hashlib.sha256()
    digest.update(_PAYLOAD_PREFIX)
    for relative, raw in sorted(files):
        if relative == "plugin.yaml":
            data = yaml.safe_load(raw.decode("utf-8")) or {}
            if not isinstance(data, dict):
                raise ValueError("plugin.yaml must contain a YAML mapping")
            data["signature"] = ""
            raw = yaml.safe_dump(
                data,
                allow_unicode=True,
                sort_keys=True,
            ).encode("utf-8")
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.digest()


def generate_keypair() -> Tuple[bytes, bytes]:
    private_key = Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption()
    )
    public_bytes = private_key.public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw
    )
    return private_bytes, public_bytes


def sign_plugin(plugin_bytes: bytes, private_key_bytes: bytes) -> bytes:
    private_key = Ed25519PrivateKey.from_private_bytes(private_key_bytes)
    return private_key.sign(plugin_bytes)


def verify_signature(
    plugin_bytes: bytes, signature: bytes, public_key_bytes: bytes
) -> bool:
    try:
        public_key = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        public_key.verify(signature, plugin_bytes)
        return True
    except Exception:
        return False


def load_trusted_key(pubkey_id: str, keys_dir: Optional[Path] = None) -> Optional[bytes]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pubkey_id):
        return None
    d = keys_dir or _TRUSTED_KEYS_DIR
    key_path = d / f"{pubkey_id}.pub"
    if key_path.is_symlink() or not key_path.is_file():
        return None
    try:
        root_real = d.resolve()
        key_real = key_path.resolve()
        if not key_real.is_relative_to(root_real):
            return None
        with key_path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            return None
        raw = raw.strip()
    except OSError:
        return None
    try:
        return base64.b64decode(raw, validate=True)
    except Exception:
        return raw


def verify_plugin_with_trusted_key(
    plugin_bytes: bytes,
    signature_b64: str,
    pubkey_id: str,
    keys_dir: Optional[Path] = None,
) -> bool:
    pub_bytes = load_trusted_key(pubkey_id, keys_dir)
    if pub_bytes is None:
        return False
    try:
        sig_bytes = base64.b64decode(signature_b64, validate=True)
    except Exception:
        return False
    return verify_signature(plugin_bytes, sig_bytes, pub_bytes)
