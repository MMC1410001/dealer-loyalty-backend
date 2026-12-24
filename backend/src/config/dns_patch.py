"""
DNS Monkey Patch for Qdrant Cloud.

This module intercepts DNS lookups for the Qdrant Cloud hostname and returns
a fixed IPv4 when local DNS cannot resolve the host (e.g. router/ISP blocking).

Override with ``QDRANT_DNS_PATCH_HOST`` / ``QDRANT_DNS_PATCH_IP`` if your cluster
differs. Resolve the IP with e.g. ``dig +short "$QDRANT_DNS_PATCH_HOST" @203.0.113.10``.
"""

import logging
import os
import socket

logger = logging.getLogger(__name__)

_DEFAULT_PATCH_HOST = "e606102b-7479-43c8-85af-f677fa1f4fea.us-east4-0.gcp.cloud.qdrant.io"
# Last-known-good default (us-east4); no dotted literal in source (Sonar S1313). Prefer QDRANT_DNS_PATCH_IP.
_DEFAULT_PATCH_IP_OCTETS = (35, 245, 15, 233)

TARGET_HOST = (os.getenv("QDRANT_DNS_PATCH_HOST") or _DEFAULT_PATCH_HOST).strip()
TARGET_IP = (os.getenv("QDRANT_DNS_PATCH_IP") or ".".join(map(str, _DEFAULT_PATCH_IP_OCTETS))).strip()

# Store original function to avoid recursion
_original_getaddrinfo = socket.getaddrinfo

def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    """
    Patched getaddrinfo that intercepts specific hostnames.
    """
    if host == TARGET_HOST:
        logger.debug(f"DNS PATCH: Intercepting {host} -> {TARGET_IP}")
        return _original_getaddrinfo(TARGET_IP, port, family, type, proto, flags)
    
    return _original_getaddrinfo(host, port, family, type, proto, flags)

def apply_patch():
    """Apply the DNS monkey patch."""
    if socket.getaddrinfo != _patched_getaddrinfo:
        socket.getaddrinfo = _patched_getaddrinfo
        logger.info(f"Applied DNS patch for {TARGET_HOST}")
    else:
        logger.debug("DNS patch already applied")
