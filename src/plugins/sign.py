"""CLI tool for signing plugins with Ed25519 (RFC 0020 §3).

Usage:
    python -m src.plugins.sign generate-keys <key_id>
    python -m src.plugins.sign sign <plugin.yaml> <private_key_file>
    python -m src.plugins.sign verify <plugin.yaml> <pubkey_id> [--keys-dir DIR]
"""

import argparse
import base64
import sys
from pathlib import Path

from src.plugins.signing import (
    build_plugin_payload,
    generate_keypair,
    sign_plugin,
    verify_plugin_with_trusted_key,
)


def cmd_generate_keys(args: argparse.Namespace) -> None:
    priv, pub = generate_keypair()
    priv_path = Path(f"{args.key_id}.key")
    pub_path = Path(f"{args.key_id}.pub")
    import os
    priv_fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(priv_fd, "wb") as fh:
        fh.write(base64.b64encode(priv))
    pub_path.write_bytes(base64.b64encode(pub))
    print(f"Private key: {priv_path}")
    print(f"Public key:  {pub_path}")


def _manifest_path(raw_path: str) -> Path:
    path = Path(raw_path).resolve()
    if path.name != "plugin.yaml" or not path.is_file():
        print(f"Expected an existing plugin.yaml file, got: {raw_path}", file=sys.stderr)
        sys.exit(1)
    return path


def cmd_sign(args: argparse.Namespace) -> None:
    manifest_path = _manifest_path(args.plugin_yaml)
    plugin_bytes = build_plugin_payload(manifest_path.parent)
    priv_b64 = Path(args.private_key).read_bytes().strip()
    priv_bytes = base64.b64decode(priv_b64)
    sig = sign_plugin(plugin_bytes, priv_bytes)
    sig_b64 = base64.b64encode(sig).decode()
    print(f"signature: \"{sig_b64}\"")


def cmd_verify(args: argparse.Namespace) -> None:
    from src.plugins.manifest import PluginManifest

    manifest_path = _manifest_path(args.plugin_yaml)
    yaml_text = manifest_path.read_text(encoding="utf-8")
    manifest = PluginManifest.from_yaml(yaml_text)
    if manifest.pubkey_id and manifest.pubkey_id != args.pubkey_id:
        print(
            f"Signature INVALID (manifest pubkey_id {manifest.pubkey_id!r} != {args.pubkey_id!r})"
        )
        sys.exit(1)
    plugin_bytes = build_plugin_payload(manifest_path.parent)
    keys_dir = Path(args.keys_dir) if args.keys_dir else None
    ok = verify_plugin_with_trusted_key(
        plugin_bytes, manifest.signature, args.pubkey_id, keys_dir
    )
    if ok:
        print("Signature valid")
    else:
        print("Signature INVALID")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="KAE Plugin Signing Tool")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate-keys")
    gen.add_argument("key_id")

    sign = sub.add_parser("sign")
    sign.add_argument("plugin_yaml")
    sign.add_argument("private_key")

    ver = sub.add_parser("verify")
    ver.add_argument("plugin_yaml")
    ver.add_argument("pubkey_id")
    ver.add_argument("--keys-dir", default=None)

    args = parser.parse_args()
    if args.command == "generate-keys":
        cmd_generate_keys(args)
    elif args.command == "sign":
        cmd_sign(args)
    elif args.command == "verify":
        cmd_verify(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
