"""Unit tests for OMP schema validation, RFC 8785 checksums, and pure-Python YAML codec."""

from __future__ import annotations

import base64
import hashlib
import math
from datetime import timezone

import pytest

from omp_eval.checksum import (
    canonical_json_rfc8785,
    compute_checksum,
    extract_origin_scope_access,
    format_shortest_decimal,
    verify_checksum,
)
from omp_eval.schema import (
    ValidationError,
    contains_credential,
    extract_lineage_refs,
    is_auditable,
    is_valid_origin,
    is_valid_uuid_lower,
    parse_iso8601,
    project_for_model,
    project_for_runtime,
    validate_memory_object,
    validate_tombstone,
)
from omp_eval.yaml_codec import dump_yaml, load_yaml, render_frontmatter, split_frontmatter

SAMPLE_UUID = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
SAMPLE_UUID_2 = "4f1a0d22-1c8b-4e7a-9d3f-6a2b5c8e1d40"


# ---------------------------------------------------------------------------
# Checksum & RFC 8785 Tests
# ---------------------------------------------------------------------------


def test_format_shortest_decimal_edge_cases() -> None:
    assert format_shortest_decimal(2.0) == "2"
    assert format_shortest_decimal(2.5) == "2.5"
    assert format_shortest_decimal(-0.0) == "0"
    assert format_shortest_decimal(0.0) == "0"
    assert format_shortest_decimal(42) == "42"
    assert format_shortest_decimal("v1.2") == "v1.2"
    assert format_shortest_decimal(1e20) == "100000000000000000000"
    assert format_shortest_decimal(1e21) == "1e+21"
    assert format_shortest_decimal(1e-6) == "0.000001"
    assert format_shortest_decimal(1e-7) == "1e-7"

    with pytest.raises(TypeError):
        format_shortest_decimal(True)
    with pytest.raises(TypeError):
        format_shortest_decimal(False)
    with pytest.raises(ValueError):
        format_shortest_decimal(math.nan)
    with pytest.raises(ValueError):
        format_shortest_decimal(math.inf)
    with pytest.raises(ValueError):
        format_shortest_decimal(-math.inf)


def test_canonical_json_rfc8785_utf16_sorting_and_types() -> None:
    # RFC 8785 §3.2.3: U+1F600 (UTF-16 surrogate pair 0xD83D 0xDE00) sorts BEFORE U+FFFD (0xFFFD)
    obj = {
        "\ufffd": "replacement",
        "\U0001f600": "emoji",
        "b": True,
        "a": [1, 2.0, -0.0, False, None, "hi"],
    }
    encoded = canonical_json_rfc8785(obj)
    assert (
        encoded
        == '{"a":[1,2,0,false,null,"hi"],"b":true,"\U0001f600":"emoji","\ufffd":"replacement"}'
    )


def test_compute_checksum_spec_layout_exact() -> None:
    mem = {
        "identifier": SAMPLE_UUID,
        "version": 2.0,
        "created_at": "2026-09-15T09:30:00Z",
        "updated_at": "2026-09-16T10:00:00Z",
        "media_type": "text/markdown",
        "body": "Hello OMP\n",
    }
    expected_payload = (
        f"{SAMPLE_UUID}\n2\n2026-09-15T09:30:00Z\n2026-09-16T10:00:00Z\ntext/markdown\nHello OMP\n"
    ).encode()
    expected = f"sha256:{hashlib.sha256(expected_payload).hexdigest()}"
    assert compute_checksum(mem) == expected

    mem["checksum"] = expected
    assert verify_checksum(mem) is True
    mem["body"] = "Tampered"
    assert verify_checksum(mem) is False


def test_compute_checksum_base64_and_stub_modes() -> None:
    raw = b"\x00\x01\x02binary-payload\xff"
    b64 = base64.b64encode(raw).decode("ascii")

    mem_bin = {
        "identifier": SAMPLE_UUID,
        "created_at": "2026-09-15T09:30:00Z",
        "media_type": "application/octet-stream",
        "body_encoding": "base64",
        "body": b64,
    }
    expected_bin = hashlib.sha256(
        f"{SAMPLE_UUID}\n2026-09-15T09:30:00Z\napplication/octet-stream\n".encode() + raw
    ).hexdigest()
    assert compute_checksum(mem_bin) == f"sha256:{expected_bin}"

    # Stub hashes carried UTF-8 body string directly (SPEC.md:60)
    mem_stub = {
        "identifier": SAMPLE_UUID,
        "created_at": "2026-09-15T09:30:00Z",
        "media_type": "application/pdf",
        "stub": True,
        "body_uri": "references/report.pdf",
        "body": "Summary of report.pdf",
    }
    expected_stub = hashlib.sha256(
        f"{SAMPLE_UUID}\n2026-09-15T09:30:00Z\napplication/pdf\nSummary of report.pdf".encode()
    ).hexdigest()
    assert compute_checksum(mem_stub) == f"sha256:{expected_stub}"


def test_shared_memory_multihop_access_imported_checksum() -> None:
    origin_mem = {
        "identifier": SAMPLE_UUID,
        "rev": "r1",
        "created_at": "2026-09-15T09:30:00Z",
        "media_type": "text/plain",
        "scope": ["team:platform"],
        "access": {
            "owner": "user:jordan",
            "promotion": {
                "status": "promoted",
                "from": "user:jordan",
                "by": "user:sam",
                "at": "2026-09-15T09:30:00Z",
            },
            "acl": {"ref": "team:platform", "version": 7},
        },
        "body": "Status updates are due Fridays.",
    }
    origin_cs = compute_checksum(origin_mem, shared_memory=True)
    assert origin_cs != compute_checksum(origin_mem, shared_memory=False)

    # Hop 1: receiver moves origin's scope + access under access.imported and sets local private scope
    hop1_mem = {
        **origin_mem,
        "checksum": origin_cs,
        "scope": ["user:receiver1"],
        "access": {
            "owner": "user:receiver1",
            "promotion": {
                "status": "private",
                "from": "store:a",
                "by": "store:b",
                "at": "2026-10-01T00:00:00Z",
            },
            "imported": {
                "scope": ["team:platform"],
                "owner": "user:jordan",
                "promotion": origin_mem["access"]["promotion"],
                "acl": origin_mem["access"]["acl"],
            },
        },
    }
    assert verify_checksum(hop1_mem, shared_memory=True) is True
    extracted = extract_origin_scope_access(hop1_mem)
    assert extracted["scope"] == ["team:platform"]
    assert extracted["access"]["owner"] == "user:jordan"

    # Hop 2: another store keeps access.imported unchanged under its own local scope
    hop2_mem = {
        **hop1_mem,
        "scope": ["user:receiver2"],
        "access": {
            "owner": "user:receiver2",
            "imported": hop1_mem["access"]["imported"],
        },
    }
    assert verify_checksum(hop2_mem, shared_memory=True) is True


# ---------------------------------------------------------------------------
# Pure-Python YAML Frontmatter & Sidecar Codec Tests
# ---------------------------------------------------------------------------


def test_yaml_codec_roundtrip_special_types_and_quoting() -> None:
    data = {
        "identifier": SAMPLE_UUID,
        "rev": "rev:1#a/b",
        "created_at": "2026-09-15T09:30:00Z",
        "version": 3,
        "weight": 1.75,
        "stub": False,
        "optional_none": None,
        "empty_dict": {},
        "empty_list": [],
        "tags": [
            "true",
            "null",
            "123",
            "01",
            "-leading-dash",
            "has: colon # hash",
            "https://example.com/a:b",
        ],
        "unicode": "مرحبا 🚀 café",
        "multiline": "line 1\nline 2\n",
        "links": [
            {"target": SAMPLE_UUID_2, "rel": "derived_from", "dangling": True},
            {"target": SAMPLE_UUID, "rel": "supersedes", "rev": "r0"},
        ],
        "nested": {"a": {"b": [1, 2, {"c": "ok"}]}},
    }
    dumped = dump_yaml(data)
    loaded = load_yaml(dumped)
    assert loaded == data


def test_yaml_codec_block_scalars_and_frontmatter_body_exactness() -> None:
    yaml_with_blocks = (
        "literal: |\n"
        "  line one\n"
        "  line two\n"
        "strip: |-\n"
        "  no trailing newline\n"
        "commented: value # inline comment\n"
    )
    parsed = load_yaml(yaml_with_blocks)
    assert parsed["literal"] == "line one\nline two\n"
    assert parsed["strip"] == "no trailing newline"
    assert parsed["commented"] == "value"

    meta = {"identifier": SAMPLE_UUID, "rev": "r1", "tags": ["a", "b"]}
    for body in [
        "Plain body without trailing newline",
        "Body with single newline\n",
        "\nLeading blank line and double trailing newlines\n\n",
        "Body containing ---\nhorizontal rule\n---\ninside!\n",
        "",
    ]:
        rendered = render_frontmatter(meta, body)
        out_meta, out_body = split_frontmatter(rendered)
        assert out_meta == meta
        assert out_body == body


# ---------------------------------------------------------------------------
# Schema, Exact UTF-8 Equality, Accountability I-3b, and Projections
# ---------------------------------------------------------------------------


def test_parse_iso8601_py310_z_and_timezone_enforcement() -> None:
    dt = parse_iso8601("2026-10-14T18:00:00Z")
    assert dt.tzinfo == timezone.utc
    assert dt.year == 2026 and dt.hour == 18

    dt_offset = parse_iso8601("2026-10-14T20:00:00+02:00")
    assert dt_offset == dt

    with pytest.raises(ValidationError):
        parse_iso8601("2026-10-14T18:00:00")  # missing tz
    with pytest.raises(ValidationError):
        parse_iso8601(" 2026-10-14T18:00:00Z ")  # leading/trailing whitespace


def test_exact_utf8_uuid_and_origin_validation() -> None:
    assert is_valid_uuid_lower(SAMPLE_UUID) is True
    assert is_valid_uuid_lower(SAMPLE_UUID.upper()) is False
    assert is_valid_uuid_lower(f" {SAMPLE_UUID}") is False
    assert is_valid_uuid_lower("episode:123") is False

    assert is_valid_origin("store:6f1c2a9e-4b7d-4e2a-9c1f-3d8e5a7b0c42") is True
    assert is_valid_origin("https://memory.example.com/store-1") is True
    assert is_valid_origin("sqlite") is False  # bare product name rejected
    assert is_valid_origin(" store:123") is False


def test_accountability_i3b_and_audit_validation() -> None:
    # 0 humans -> not auditable
    assert is_auditable({"provenance": [{"id": "agent:a", "kind": "agent"}]}) is False
    # 1 human -> implicitly accountable
    assert is_auditable({"provenance": [{"id": "user:j", "kind": "human"}]}) is True
    # >1 humans without accountable -> False
    assert (
        is_auditable(
            {
                "provenance": [
                    {"id": "user:j", "kind": "human"},
                    {"id": "user:s", "kind": "human"},
                ]
            }
        )
        is False
    )
    # >1 humans with accountable -> True
    assert (
        is_auditable(
            {
                "provenance": [
                    {"id": "user:j", "kind": "human", "accountable": True},
                    {"id": "user:s", "kind": "human"},
                ]
            }
        )
        is True
    )
    # non-human with accountable: true -> False
    assert (
        is_auditable(
            {
                "provenance": [
                    {"id": "user:j", "kind": "human"},
                    {"id": "agent:a", "kind": "agent", "accountable": True},
                ]
            }
        )
        is False
    )

    # Lineage unified helper must not mutate memory
    mem = {
        "identifier": SAMPLE_UUID,
        "rev": "r1",
        "media_type": "text/plain",
        "created_at": "2026-09-15T09:30:00Z",
        "body": "Derived conclusion",
        "provenance": [{"id": "user:j", "kind": "human", "contribution": "instructed"}],
        "evidence": [{"ref": "transcript#1", "relation": "stated"}],
        "links": [{"target": SAMPLE_UUID_2, "rel": "derived_from"}],
    }
    mem["checksum"] = compute_checksum(mem)
    assert validate_memory_object(mem, profile="audit", is_derived=True) == []
    refs = extract_lineage_refs(mem)
    assert len(refs) == 2
    assert "evidence" in mem and "links" in mem


def test_tombstone_validation_and_credential_detection() -> None:
    valid_tomb = {
        "identifier": SAMPLE_UUID,
        "rev": "r1",
        "checksum": "sha256:abcd",
        "reason": "user_request",
        "forgotten_at": "2026-10-01T00:00:00Z",
    }
    assert validate_tombstone(valid_tomb) == []

    # Checksum without rev is forbidden (SPEC.md:200)
    bad_cs = {"identifier": SAMPLE_UUID, "checksum": "sha256:abcd"}
    assert any("checksum" in e for e in validate_tombstone(bad_cs))

    # Content fields on tombstone are strictly forbidden (SPEC.md:205)
    bad_content = {"identifier": SAMPLE_UUID, "body": "leaked", "tags": ["secret"]}
    errs = validate_tombstone(bad_content)
    assert any("body" in e for e in errs)
    assert any("tags" in e for e in errs)

    assert contains_credential("my key is sk-abcdefghijklmnopqrstuvwxyz1234") is True
    assert contains_credential("AWS key AKIAIOSFODNN7EXAMPLE") is True
    assert contains_credential("plain engineering note about postgres") is False


def test_runtime_and_model_projections() -> None:
    mem = {
        "identifier": SAMPLE_UUID,
        "rev": "r2",
        "media_type": "text/plain",
        "title": "Team updates",
        "tags": ["team"],
        "valid_from": "2026-09-15T00:00:00Z",
        "created_at": "2026-09-15T09:30:00Z",
        "scope": ["team:platform"],
        "access": {"owner": "user:jordan"},
        "checksum": "sha256:1234",
        "provenance": [{"id": "user:jordan", "kind": "human"}],
        "body": "Updates move to Friday.",
    }
    rt = project_for_runtime(mem)
    assert "scope" not in rt and "access" not in rt and "checksum" not in rt
    assert rt["auditable"] is True

    mp_read = project_for_model(mem, allow_revise=False)
    assert set(mp_read.keys()) == {"identifier", "body", "title", "tags", "valid_from"}
    assert "rev" not in mp_read and "media_type" not in mp_read

    mp_revise = project_for_model(
        {**mem, "media_type": "text/markdown", "stub": True}, allow_revise=True
    )
    assert mp_revise["rev"] == "r2"
    assert mp_revise["media_type"] == "text/markdown"
    assert mp_revise["stub"] is True
