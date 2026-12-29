"""
URL validation for the /runner/announce endpoint (RFC 0022 §5.2).

Rules:
  - scheme must be http or https;
  - host must be a resolvable name or a public IP (not loopback / private / link-local);
  - port must be in [1, 65535] or absent (defaults are fine).

Loopback/private hosts are rejected because a legitimate Runner announces its
PUBLIC tunnel (e.g. *.trycloudflare.com). Accepting private hosts would let
anyone with the shared secret trick the Manager into calling internal endpoints.
Loopback is allowed only when `allow_local=True` — that's how tests run.
"""

import ipaddress
import socket
from urllib.parse import urlparse


class AnnounceUrlError(ValueError):
    """Raised when the announced URL fails validation."""


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    # Catch decimal (2130706433), hex (0x7f000001), octal (0177.0.0.1), and
    # shortened IPv4 forms (127.1) accepted by POSIX inet_aton.
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _is_non_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        not ip.is_global
        or ip.is_loopback or ip.is_private or ip.is_link_local
        or ip.is_multicast or ip.is_reserved or ip.is_unspecified
    )


def validate_runner_url(url: str, *, allow_local: bool = False) -> str:
    """Return the normalised URL or raise AnnounceUrlError."""
    if not isinstance(url, str) or not url:
        raise AnnounceUrlError("url is empty")

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise AnnounceUrlError(f"scheme must be http/https, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise AnnounceUrlError("userinfo in runner URL is not allowed")

    try:
        port = parsed.port
    except ValueError as exc:
        raise AnnounceUrlError(f"invalid port in url: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise AnnounceUrlError(f"invalid port: {port}")

    host = parsed.hostname
    if not host:
        raise AnnounceUrlError("url has no host")

    ip = _parse_ip(host)
    if ip is not None:
        if not allow_local and _is_non_public(ip):
            raise AnnounceUrlError(f"non-public host not allowed: {host}")
    else:
        # Textual host — reject explicit localhost / *.localhost / .local (with or without trailing dot).
        low = host.lower().rstrip(".")
        if not allow_local and (
            low == "localhost" or low.endswith(".localhost") or low.endswith(".local")
        ):
            raise AnnounceUrlError(f"non-public host not allowed: {host}")
        if not allow_local:
            try:
                infos = socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            except OSError:
                infos = []
            for info in infos:
                resolved = _parse_ip(str(info[4][0]))
                if resolved is not None and _is_non_public(resolved):
                    raise AnnounceUrlError(f"host resolves to non-public address: {host}")

    # Rebuild origin from validated hostname/port without userinfo, path, query, or fragment.
    host_fmt = f"[{host}]" if ":" in host else host
    port_fmt = f":{port}" if port is not None else ""
    return f"{parsed.scheme}://{host_fmt}{port_fmt}"
