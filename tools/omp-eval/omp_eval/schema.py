"""OMP v0.6.1 & RUNTIME v0.1 schema definitions, validation, and model projection."""

from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from typing import Any

PROTOCOL_VERSION = "0.6"

UUID_LOWER_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MIME_TYPE_RE = re.compile(r"^[a-zA-Z0-9!#$&^_.+-]+/[a-zA-Z0-9!#$&^_.+-]+(\s*;.*)?$")
ORIGIN_QUALIFIED_RE = re.compile(r"^[a-zA-Z0-9._-]+[:/][^\s]+$")

REQUIRED_MEMORY_FIELDS = frozenset({"identifier", "rev", "media_type", "created_at", "body"})
VALID_FORGET_REASONS = frozenset({"user_request", "legal", "retention_expiry", "error"})
VALID_INTENTS = frozenset({"copy", "move", "federation"})
VALID_SELECTIONS = frozenset({"snapshot", "selection", "history"})
VALID_PROVENANCE_KINDS = frozenset({"human", "agent", "system"})
VALID_HINT_CONTRIBUTIONS = frozenset({"instructed", "approved", "edited"})
VALID_CONSENT_VALUES = frozenset({"explicit", "implicit", "terms", "none"})
VALID_RISK_VALUES = frozenset({"none", "sensitive", "flagged"})

# RUNTIME.md §1.2 system-owned fields
SYSTEM_OWNED_ON_CREATE = frozenset(
    {
        "scope",
        "access",
        "provenance",
        "origin",
        "created_at",
        "updated_at",
        "rev",
        "ancestors",
        "checksum",
        "protocol_version",
        "consent",
        "risk",
        "auditable",
        "tombstones",
    }
)
# On revise (when identifier is present), `origin` addresses the existing memory (RUNTIME.md:256,292)
SYSTEM_OWNED_ON_REVISE = SYSTEM_OWNED_ON_CREATE - {"origin"}

# RUNTIME.md §1.2 fields that MUST NOT appear on runtime reads
WITHHELD_ON_READ = frozenset({"scope", "access", "checksum", "tombstones"})

# SPEC.md §3.3.4 line 205: fields strictly forbidden on tombstones
TOMBSTONE_FORBIDDEN_FIELDS = frozenset(
    {
        "body",
        "title",
        "tags",
        "links",
        "evidence",
        "path",
        "media_type",
        "body_uri",
        "body_encoding",
        "stub",
        "scope",
        "access",
        "valid_from",
        "valid_until",
        "weight",
        "version",
        "created_at",
        "updated_at",
        "ancestors",
    }
)

# SPEC.md §4.4 credential detection heuristics
CREDENTIAL_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{24,}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|password|passwd)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
)

# Concrete tensions found between SPEC.md v0.6.1 and RUNTIME.md v0.1 for Implementation Report
SPEC_TENSIONS: list[dict[str, str]] = [
    {
        "id": "T-1",
        "title": "Head-revision forget rollback & Issue #60 fresh-store snapshot paradox",
        "spec_ref": "SPEC.md §3.3.4 (L229, L205) vs. RUNTIME.md §3.4 rule 3 (L191) & GitHub Issue #60",
        "detail": (
            "SPEC.md L229 states a snapshot SHOULD export the latest remaining revision when "
            "the current head is deleted, whereas RUNTIME.md §3.4 rule 3 forbids rollback to "
            "an earlier revision. Because tombstones cannot carry links (SPEC.md L205), "
            "exporting {r1, tombstone(r2)} to a fresh store causes it to resurrect r1."
        ),
        "suite_resolution": (
            "Runtime stores omit r1 from snapshot exports when sole head r2 is forgotten "
            "(retaining r1 in history exports); OMP-Bench includes a diagnostic test of both."
        ),
    },
    {
        "id": "T-2",
        "title": "Inline exchange payload shape (flat vs. nested manifest)",
        "spec_ref": "SPEC.md §4.1 (L261) vs. RUNTIME.md Example (L9-L63)",
        "detail": (
            "SPEC.md defines inline export as one flat JSON object with tombstones before "
            "memories, while RUNTIME.md wraps it in {manifest, memories, tombstones} with "
            "memories first."
        ),
        "suite_resolution": (
            "interchange.py emits SPEC.md flat format by default, accepts BOTH shapes on "
            "import, and always applies tombstones before memories."
        ),
    },
    {
        "id": "T-3",
        "title": "Separate evidence field vs. folded links (GitHub Issue #39)",
        "spec_ref": "SPEC.md §3.2 (L149-L167) vs. RUNTIME.md §4.0 (L225-L233)",
        "detail": (
            "SPEC.md folded evidence into links (rel: supported_by/derived_from, target), "
            "whereas RUNTIME.md keeps a separate evidence field (ref, relation)."
        ),
        "suite_resolution": (
            "Stores preserve both evidence and links verbatim on export (SPEC.md §1.2 L62); "
            "audit checks inspect both via a read-only lineage helper."
        ),
    },
    {
        "id": "T-4",
        "title": "Checksum coverage of scope/access in base vs. shared-memory profile",
        "spec_ref": "SPEC.md §1.2 (L60) vs. RUNTIME.md §5.2 rule 5 (L551)",
        "detail": (
            "SPEC.md hashes identifier, version, created_at, updated_at, media_type, and body; "
            "RUNTIME.md §5.2 rule 5 inserts RFC 8785 canonical JSON of minting-origin "
            "{scope, access} before body."
        ),
        "suite_resolution": (
            "checksum.py supports both profiles explicitly and reconstructs minting-origin "
            "{scope, access} from access.imported on multi-hop shared-memory verification."
        ),
    },
    {
        "id": "T-5",
        "title": "version field tier drift",
        "spec_ref": "SPEC.md §1.2 (L51) vs. 2026-11-09-working-spec-v0.6-decisions.md (L18)",
        "detail": (
            "SPEC.md tables version as optional, while the Nov 9 decisions record lists "
            "version as audit-required."
        ),
        "suite_resolution": (
            "Validator treats version as optional per SPEC.md §1.2 and includes it in "
            "checksum whenever present."
        ),
    },
    {
        "id": "T-6",
        "title": "Strict RFC 9562 lowercase UUID vs. legacy prefixed identifiers",
        "spec_ref": "SPEC.md §1.2 (L36) vs. GitHub Issues #47 & #54",
        "detail": (
            "SPEC.md requires lowercase RFC 9562 UUIDs for identifier, whereas early v0.6 "
            "exporters in Issues #47 and #54 used prefixed strings (e.g., episode:123)."
        ),
        "suite_resolution": (
            "Conformance strictly enforces lowercase RFC 9562 UUIDs per SPEC.md §1.2 and "
            "flags prefixed legacy IDs in the implementation report."
        ),
    },
]


class ValidationError(ValueError):
    """Raised when an OMP object, tombstone, or manifest violates the spec."""


def parse_iso8601(value: str) -> datetime:
    """Parse an ISO-8601 timestamp into timezone-aware UTC (Python 3.10 safe)."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValidationError(f"Invalid ISO-8601 timestamp: {value!r}")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        raise ValidationError(f"Timestamp must include timezone offset or 'Z': {value!r}")
    return dt.astimezone(timezone.utc)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def is_valid_uuid_lower(value: Any) -> bool:
    """Exact lowercase RFC 9562 UUID check with zero case-folding or trimming."""
    return isinstance(value, str) and bool(UUID_LOWER_RE.match(value))


def is_valid_mime_type(value: Any) -> bool:
    return isinstance(value, str) and bool(MIME_TYPE_RE.match(value))


def is_valid_origin(value: Any) -> bool:
    """Reject bare product names (SPEC.md:246); require store-qualified origin."""
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    return bool(ORIGIN_QUALIFIED_RE.match(value))


def contains_credential(text: str) -> bool:
    """Detect recognized credentials in memory content (SPEC.md §4.4)."""
    if not isinstance(text, str):
        return False
    return any(pat.search(text) for pat in CREDENTIAL_PATTERNS)


def extract_lineage_refs(memory: dict[str, Any]) -> list[dict[str, Any]]:
    """Read-only unified view of lineage from both `links` and `evidence` (never mutates)."""
    refs: list[dict[str, Any]] = []
    links = memory.get("links")
    if isinstance(links, list):
        for link in links:
            if isinstance(link, dict) and link.get("rel") in {"derived_from", "supported_by"}:
                refs.append(
                    {
                        "source": "links",
                        "rel": link.get("rel"),
                        "target": link.get("target"),
                        "dangling": bool(link.get("dangling", False)),
                    }
                )
    evidence = memory.get("evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, str):
                refs.append(
                    {
                        "source": "evidence",
                        "rel": "supported_by",
                        "target": item,
                        "dangling": False,
                    }
                )
            elif isinstance(item, dict):
                refs.append(
                    {
                        "source": "evidence",
                        "rel": item.get("relation", "supported_by"),
                        "target": item.get("ref"),
                        "dangling": bool(item.get("dangling", False)),
                    }
                )
    return refs


def is_auditable(memory: dict[str, Any]) -> bool:
    """Evaluate Proposed I-3b (SPEC.md:366) accountability on a memory object."""
    provenance = memory.get("provenance")
    if not isinstance(provenance, list) or not provenance:
        return False
    humans: list[dict[str, Any]] = []
    for entry in provenance:
        if not isinstance(entry, dict):
            return False
        kind = entry.get("kind")
        if kind not in VALID_PROVENANCE_KINDS:
            return False
        if kind != "human" and entry.get("accountable") is True:
            return False
        if kind == "human":
            humans.append(entry)
    if not humans:
        return False
    if len(humans) == 1:
        return True
    return any(h.get("accountable") is True for h in humans)


def validate_memory_object(
    memory: dict[str, Any],
    *,
    profile: str = "minimal",
    is_derived: bool = False,
) -> list[str]:
    """Validate a memory object against SPEC.md v0.6.1. Returns list of error messages."""
    errors: list[str] = []
    if not isinstance(memory, dict):
        return ["Memory object must be a JSON object"]

    for field in REQUIRED_MEMORY_FIELDS:
        if field not in memory:
            errors.append(f"Missing required field: {field}")

    if "identifier" in memory and not is_valid_uuid_lower(memory["identifier"]):
        errors.append(
            f"identifier must be a lowercase RFC 9562 UUID (exact UTF-8): {memory['identifier']!r}"
        )

    if "rev" in memory:
        rev = memory["rev"]
        if not isinstance(rev, str) or len(rev) == 0:
            errors.append("rev must be a non-empty string")

    if "media_type" in memory and not is_valid_mime_type(memory["media_type"]):
        errors.append(f"Invalid MIME media_type: {memory['media_type']!r}")

    if "body" in memory and not isinstance(memory["body"], str):
        errors.append("body MUST be a UTF-8 string, never a nested object")

    for ts_field in ("created_at", "updated_at", "valid_from", "valid_until"):
        if ts_field in memory and memory[ts_field] is not None:
            try:
                parse_iso8601(memory[ts_field])
            except ValidationError as exc:
                errors.append(f"{ts_field}: {exc}")

    if memory.get("body_encoding") is not None and memory["body_encoding"] != "base64":
        errors.append(f"Unsupported body_encoding: {memory['body_encoding']!r}")

    if "provenance" in memory and memory["provenance"] is not None:
        prov = memory["provenance"]
        if not isinstance(prov, list):
            errors.append("provenance must be a list of contributor objects")
        else:
            for idx, entry in enumerate(prov):
                if not isinstance(entry, dict):
                    errors.append(f"provenance[{idx}] must be an object")
                    continue
                if not isinstance(entry.get("id"), str) or not entry["id"]:
                    errors.append(f"provenance[{idx}].id is required")
                if entry.get("kind") not in VALID_PROVENANCE_KINDS:
                    errors.append(f"provenance[{idx}].kind invalid: {entry.get('kind')!r}")
                if entry.get("kind") != "human" and entry.get("accountable") is True:
                    errors.append(
                        f"provenance[{idx}] non-human contributor MUST NOT set accountable: true"
                    )
                if "at" in entry and entry["at"] is not None:
                    try:
                        parse_iso8601(entry["at"])
                    except ValidationError as exc:
                        errors.append(f"provenance[{idx}].at: {exc}")

    if "links" in memory and memory["links"] is not None:
        links = memory["links"]
        if not isinstance(links, list):
            errors.append("links must be a list of link objects")
        else:
            for idx, link in enumerate(links):
                if not isinstance(link, dict):
                    errors.append(f"links[{idx}] must be an object")
                    continue
                if not isinstance(link.get("rel"), str) or not link["rel"]:
                    errors.append(f"links[{idx}].rel is required")
                dangling = link.get("dangling") is True
                if not dangling and (not isinstance(link.get("target"), str) or not link["target"]):
                    errors.append(f"links[{idx}].target is required unless dangling is true")

    if memory.get("consent") is not None and memory["consent"] not in VALID_CONSENT_VALUES:
        errors.append(f"Invalid consent: {memory['consent']!r}")

    if memory.get("risk") is not None and memory["risk"] not in VALID_RISK_VALUES:
        errors.append(f"Invalid risk: {memory['risk']!r}")

    if profile == "audit":
        checksum = memory.get("checksum")
        if not isinstance(checksum, str) or not checksum.startswith("sha256:"):
            errors.append("Audit profile requires sha256 checksum")
        if not is_auditable(memory):
            errors.append("Audit profile requires provenance with an accountable human (I-3b)")
        if is_derived and not extract_lineage_refs(memory):
            errors.append(
                "Audit profile requires derived_from/supported_by links (or evidence) on derived memories"
            )

    return errors


def validate_tombstone(tombstone: dict[str, Any]) -> list[str]:
    """Validate a tombstone record against SPEC.md §3.3.4."""
    errors: list[str] = []
    if not isinstance(tombstone, dict):
        return ["Tombstone must be a JSON object"]

    if not is_valid_uuid_lower(tombstone.get("identifier")):
        errors.append(f"Tombstone identifier invalid: {tombstone.get('identifier')!r}")

    if tombstone.get("rev") is not None and (
        not isinstance(tombstone["rev"], str) or not tombstone["rev"]
    ):
        errors.append("Tombstone rev must be a non-empty string when present")

    if tombstone.get("checksum") is not None and not tombstone.get("rev"):
        errors.append("Tombstone checksum is only permitted with rev (SPEC.md:200)")

    if tombstone.get("reason") is not None and tombstone["reason"] not in VALID_FORGET_REASONS:
        errors.append(f"Invalid tombstone reason: {tombstone['reason']!r}")

    if "forgotten_at" in tombstone and tombstone["forgotten_at"] is not None:
        try:
            parse_iso8601(tombstone["forgotten_at"])
        except ValidationError as exc:
            errors.append(f"forgotten_at: {exc}")

    for forbidden in TOMBSTONE_FORBIDDEN_FIELDS:
        if forbidden in tombstone:
            errors.append(f"Tombstone MUST NOT carry content field: {forbidden}")

    return errors


def project_for_runtime(memory: dict[str, Any]) -> dict[str, Any]:
    """Produce the RUNTIME.md §4.0 harness representation, stripping withheld fields (§1.2)."""
    projected = copy.deepcopy(memory)
    for field in WITHHELD_ON_READ:
        projected.pop(field, None)
    projected["auditable"] = is_auditable(memory)
    return projected


def project_for_model(memory: dict[str, Any], *, allow_revise: bool = False) -> dict[str, Any]:
    """Produce the RUNTIME.md §1.1 Model Projection to minimize context-window token cost."""
    out: dict[str, Any] = {
        "identifier": memory["identifier"],
        "body": memory["body"],
    }
    if allow_revise and "rev" in memory:
        out["rev"] = memory["rev"]
    media_type = memory.get("media_type")
    if media_type and media_type != "text/plain":
        out["media_type"] = media_type
    if memory.get("stub") is True:
        out["stub"] = True
    for field in ("title", "tags", "valid_from", "valid_until"):
        if field in memory and memory[field] is not None:
            out[field] = copy.deepcopy(memory[field])
    return out
