"""Canonical SHA-256 checksums (SPEC.md §1.2) and RFC 8785 JCS (RUNTIME.md §5.2 rule 5)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from typing import Any


def format_shortest_decimal(value: float | str) -> str:
    """Format a version or JSON number per SPEC.md §1.2 / RFC 8785 (ES6 shortest decimal)."""
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid numeric value for decimal formatting")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Non-finite float is invalid in RFC 8785 / OMP: {value!r}")
        if value == 0.0:
            return "0"
        return _es6_number_to_string(value)
    raise TypeError(f"Unsupported type for shortest decimal formatting: {type(value).__name__}")


def _es6_number_to_string(value: float) -> str:
    """ECMAScript / RFC 8785 Section 3.2.2.3 number serialization."""
    if value == 0.0:
        return "0"
    sign = "-" if value < 0 else ""
    av = abs(value)
    # Python 3 repr() uses David Gay's shortest round-trip decimal representation.
    s = repr(av)
    if "e" in s or "E" in s:
        mantissa, exp_str = s.lower().split("e")
        exp = int(exp_str)
        digits = mantissa.replace(".", "")
        if "." in mantissa:
            dec_pos = mantissa.index(".")
            n = exp + dec_pos
        else:
            n = exp + len(digits)
    elif "." in s:
        int_part, frac_part = s.split(".")
        if int_part == "0":
            stripped = frac_part.lstrip("0")
            zeros = len(frac_part) - len(stripped)
            digits = stripped.rstrip("0")
            n = -zeros
        else:
            digits = (int_part + frac_part).rstrip("0")
            n = len(int_part)
    else:
        digits = s.rstrip("0")
        n = len(s)

    digits = digits.rstrip("0") or "0"
    k = len(digits)

    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    exp_val = n - 1
    exp_sign = "+" if exp_val >= 0 else "-"
    if k == 1:
        return f"{sign}{digits}e{exp_sign}{abs(exp_val)}"
    return f"{sign}{digits[0]}.{digits[1:]}e{exp_sign}{abs(exp_val)}"


def canonical_json_rfc8785(obj: Any) -> str:
    """Serialize JSON value according to RFC 8785 (JSON Canonicalization Scheme)."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float not permitted in RFC 8785: {obj!r}")
        return _es6_number_to_string(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if isinstance(obj, list):
        return "[" + ",".join(canonical_json_rfc8785(item) for item in obj) + "]"
    if isinstance(obj, dict):
        # RFC 8785 §3.2.3: sort property names by UTF-16 code units
        sorted_items = sorted(obj.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        parts = [
            f"{json.dumps(str(k), ensure_ascii=False)}:{canonical_json_rfc8785(v)}"
            for k, v in sorted_items
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 canonical JSON: {type(obj).__name__}")


def extract_origin_scope_access(memory: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct minting origin's `{scope, access}` per RUNTIME.md §5.2 rule 5 & L543."""
    access = memory.get("access")
    if isinstance(access, dict) and isinstance(access.get("imported"), dict):
        imported = access["imported"]
        sa: dict[str, Any] = {}
        if "scope" in imported and imported["scope"] is not None:
            sa["scope"] = imported["scope"]
        orig_access = {k: v for k, v in imported.items() if k != "scope"}
        if orig_access:
            sa["access"] = orig_access
        return sa

    sa = {}
    if "scope" in memory and memory["scope"] is not None:
        sa["scope"] = memory["scope"]
    if isinstance(access, dict):
        cleaned = {k: v for k, v in access.items() if k != "imported"}
        if cleaned:
            sa["access"] = cleaned
    return sa


def compute_checksum(memory: dict[str, Any], *, shared_memory: bool = False) -> str:
    """Compute sha256:<hex> per SPEC.md §1.2 (L60), optionally with RUNTIME.md §5.2 rule 5."""
    hasher = hashlib.sha256()

    hasher.update(str(memory["identifier"]).encode("utf-8"))
    hasher.update(b"\n")

    if "version" in memory and memory["version"] is not None:
        hasher.update(format_shortest_decimal(memory["version"]).encode("utf-8"))
        hasher.update(b"\n")

    hasher.update(str(memory["created_at"]).encode("utf-8"))
    hasher.update(b"\n")

    if "updated_at" in memory and memory["updated_at"] is not None:
        hasher.update(str(memory["updated_at"]).encode("utf-8"))
        hasher.update(b"\n")

    hasher.update(str(memory["media_type"]).encode("utf-8"))
    hasher.update(b"\n")

    if shared_memory:
        sa = extract_origin_scope_access(memory)
        hasher.update(canonical_json_rfc8785(sa).encode("utf-8"))
        hasher.update(b"\n")

    body = memory["body"]
    if memory.get("stub") is True:
        body_bytes = body.encode("utf-8")
    elif memory.get("body_encoding") == "base64":
        body_bytes = base64.b64decode(body, validate=True)
    else:
        body_bytes = body.encode("utf-8")

    hasher.update(body_bytes)
    return f"sha256:{hasher.hexdigest()}"


def verify_checksum(memory: dict[str, Any], *, shared_memory: bool = False) -> bool:
    """Verify a memory object's sha256 checksum."""
    recorded = memory.get("checksum")
    if not isinstance(recorded, str) or not recorded.startswith("sha256:"):
        return False
    return recorded == compute_checksum(memory, shared_memory=shared_memory)


def compute_bytes_checksum(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"
