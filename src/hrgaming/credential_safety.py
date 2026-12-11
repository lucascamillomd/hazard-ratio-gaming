"""Classify mapping key names that look like credentials."""

from __future__ import annotations

import re
from itertools import pairwise

_CAMEL_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_WORD_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALPHANUMERIC = re.compile(r"[^A-Za-z0-9]+")
_ALWAYS_SENSITIVE_TOKENS = frozenset(
    {"authorization", "credential", "credentials", "passwd", "password", "secret"}
)
_SCIENTIFIC_TOKEN_NAMES = frozenset({"tokencount", "tokentypeids"})
_SENSITIVE_COLLAPSED = frozenset(
    {
        "apikey",
        "apisecret",
        "accesskey",
        "accesstoken",
        "authtoken",
        "authorization",
        "awsaccesskeyid",
        "clientsecret",
        "privatekey",
        "proxyauthorization",
        "secretaccesskey",
        "signingkey",
        "token",
    }
)
_SENSITIVE_SUFFIXES = ("file", "path", "value")
_SENSITIVE_PAIRS = frozenset(
    {("access", "key"), ("api", "key"), ("private", "key"), ("signing", "key")}
)


def is_sensitive_key_name(value: str) -> bool:
    """Return whether a key name contains a credential word or word pair.

    The function splits the name at camelCase and non-alphanumeric boundaries before
    matching, and exempts the scientific names ``token_count`` and ``token_type_ids``.
    """
    separated = _CAMEL_ACRONYM_BOUNDARY.sub(r"\1 \2", value)
    separated = _CAMEL_WORD_BOUNDARY.sub(r"\1 \2", separated)
    tokens = tuple(token.lower() for token in _NON_ALPHANUMERIC.split(separated) if token)
    collapsed = "".join(tokens)
    if collapsed in _SCIENTIFIC_TOKEN_NAMES:
        return False
    if any(token in _ALWAYS_SENSITIVE_TOKENS for token in tokens):
        return True
    if any(pair in _SENSITIVE_PAIRS for pair in pairwise(tokens)):
        return True
    if "token" in tokens:
        return True
    if tokens == ("auth",):
        return True
    return collapsed in _SENSITIVE_COLLAPSED or any(
        collapsed == f"{name}{suffix}"
        for name in _SENSITIVE_COLLAPSED
        for suffix in _SENSITIVE_SUFFIXES
    )


__all__ = ["is_sensitive_key_name"]
