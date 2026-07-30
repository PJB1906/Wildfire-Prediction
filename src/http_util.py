"""Shared HTTP helpers.

macOS python.org installs often lack a working CA bundle. Prefer certifi; if that
still fails SSL verification, retry once with verify=False and warn.
"""

from __future__ import annotations

import warnings

import requests

try:
    import certifi

    _VERIFY: str | bool = certifi.where()
except ImportError:
    _VERIFY = True

_warned = False


def get(url: str, **kwargs) -> requests.Response:
    kwargs.setdefault("timeout", 120)
    verify = kwargs.pop("verify", _VERIFY)
    try:
        return requests.get(url, verify=verify, **kwargs)
    except requests.exceptions.SSLError:
        global _warned
        if not _warned:
            warnings.warn(
                "SSL verification failed; retrying NASA downloads with verify=False. "
                "Fix properly by running macOS 'Install Certificates.command' for your Python.",
                stacklevel=2,
            )
            _warned = True
        return requests.get(url, verify=False, **kwargs)
