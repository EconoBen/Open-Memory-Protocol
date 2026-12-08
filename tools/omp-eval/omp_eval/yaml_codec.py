"""Zero-dependency strict YAML frontmatter/sidecar codec for OMP Markdown stores."""

from __future__ import annotations

import json
import re
from typing import Any

_YAML_UNSAFE_START = frozenset("-?:,[]{}#&*!|>'\"%@`")
_YAML_SPECIAL_KEYWORDS = frozenset(
    {
        "null",
        "Null",
        "NULL",
        "~",
        "true",
        "True",
        "TRUE",
        "false",
        "False",
        "FALSE",
        "yes",
        "no",
        "on",
        "off",
    }
)
_NUMERIC_LOOKALIKE_RE = re.compile(
    r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$|^0x[0-9a-fA-F]+$|^0o[0-7]+$"
)
_ISO_DATE_LOOKALIKE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _needs_quoting(s: str) -> bool:
    if s == "":
        return True
    if s != s.strip():
        return True
    if s in _YAML_SPECIAL_KEYWORDS:
        return True
    if s[0] in _YAML_UNSAFE_START:
        return True
    if _NUMERIC_LOOKALIKE_RE.match(s) or _ISO_DATE_LOOKALIKE_RE.match(s):
        return True
    for ch in (":", "#", "\n", "\r", "\t", "\\", '"', "'", "{", "}", "[", "]", ","):
        if ch in s:
            return True
    return False


def _format_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        if _needs_quoting(val):
            return json.dumps(val, ensure_ascii=False)
        return val
    return json.dumps(val, ensure_ascii=False)


def _format_key(key: str) -> str:
    if not key or _needs_quoting(key) or " " in key:
        return json.dumps(key, ensure_ascii=False)
    return key


def dump_yaml(data: Any, indent: int = 0) -> str:
    """Serialize a Python JSON-compatible value into strict, round-trip-safe YAML."""
    prefix = " " * indent
    if isinstance(data, dict):
        if not data:
            return prefix + "{}"
        lines: list[str] = []
        for k, v in data.items():
            key_str = _format_key(str(k))
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{prefix}{key_str}: {{}}")
                else:
                    lines.append(f"{prefix}{key_str}:")
                    lines.append(dump_yaml(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{prefix}{key_str}: []")
                else:
                    lines.append(f"{prefix}{key_str}:")
                    lines.append(dump_yaml(v, indent + 2))
            else:
                lines.append(f"{prefix}{key_str}: {_format_scalar(v)}")
        return "\n".join(lines)

    if isinstance(data, list):
        if not data:
            return prefix + "[]"
        lines = []
        for item in data:
            if isinstance(item, dict):
                if not item:
                    lines.append(f"{prefix}- {{}}")
                else:
                    items = list(item.items())
                    first_k, first_v = items[0]
                    fk = _format_key(str(first_k))
                    if isinstance(first_v, (dict, list)) and first_v:
                        lines.append(f"{prefix}- {fk}:")
                        lines.append(dump_yaml(first_v, indent + 4))
                    else:
                        lines.append(f"{prefix}- {fk}: {_format_scalar(first_v)}")
                    for rest_k, rest_v in items[1:]:
                        rk = _format_key(str(rest_k))
                        if isinstance(rest_v, (dict, list)) and rest_v:
                            lines.append(f"{prefix}  {rk}:")
                            lines.append(dump_yaml(rest_v, indent + 4))
                        else:
                            lines.append(f"{prefix}  {rk}: {_format_scalar(rest_v)}")
            elif isinstance(item, list):
                if not item:
                    lines.append(f"{prefix}- []")
                else:
                    lines.append(f"{prefix}-")
                    lines.append(dump_yaml(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_format_scalar(item)}")
        return "\n".join(lines)

    return prefix + _format_scalar(data)


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _split_key_value(content: str) -> tuple[str, str | None] | None:
    """Split a YAML mapping line into (key, rest) respecting quoted keys."""
    if not content:
        return None
    if content[0] == '"':
        idx = 1
        escaped = False
        while idx < len(content):
            ch = content[idx]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                break
            idx += 1
        if idx >= len(content):
            return None
        key = json.loads(content[: idx + 1])
        rest = content[idx + 1 :].lstrip()
        if not rest.startswith(":"):
            return None
        after = rest[1:]
        if after and not after[0].isspace():
            return None
        return key, after.strip() if after.strip() else None

    if content[0] == "'":
        idx = 1
        while idx < len(content):
            if content[idx] == "'":
                if idx + 1 < len(content) and content[idx + 1] == "'":
                    idx += 2
                    continue
                break
            idx += 1
        if idx >= len(content):
            return None
        key = content[1:idx].replace("''", "'")
        rest = content[idx + 1 :].lstrip()
        if not rest.startswith(":"):
            return None
        after = rest[1:]
        if after and not after[0].isspace():
            return None
        return key, after.strip() if after.strip() else None

    for idx, ch in enumerate(content):
        if ch == ":" and (idx + 1 == len(content) or content[idx + 1].isspace()):
            key = content[:idx].strip()
            after = content[idx + 1 :].strip()
            return key, after if after else None
    return None


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s in {"null", "Null", "NULL", "~"}:
        return None
    if s in {"true", "True", "TRUE"}:
        return True
    if s in {"false", "False", "FALSE"}:
        return False
    if s[0] == '"':
        return json.loads(s)
    if s[0] == "'" and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    if s[0] in "[{":
        return json.loads(s)
    if re.match(r"^[+-]?(?:0|[1-9][0-9]*)$", s):
        return int(s)
    if re.match(r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)(?:[eE][+-]?[0-9]+)?$", s) or re.match(
        r"^[+-]?(?:0|[1-9][0-9]*)[eE][+-]?[0-9]+$", s
    ):
        return float(s)
    return s


def _parse_block_scalar(
    lines: list[str], idx: int, parent_indent: int, indicator: str
) -> tuple[str, int]:
    style = indicator[0]
    chomp = indicator[1:] if len(indicator) > 1 else ""
    block_lines: list[str] = []
    block_indent: int | None = None

    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.lstrip(" ")
        cur_indent = len(raw_line) - len(stripped)
        if stripped == "":
            block_lines.append("")
            idx += 1
            continue
        if cur_indent <= parent_indent:
            break
        if block_indent is None:
            block_indent = cur_indent
        block_lines.append(raw_line[block_indent:] if len(raw_line) >= block_indent else "")
        idx += 1

    if style == ">":
        result = " ".join(part if part else "\n" for part in block_lines)
    else:
        result = "\n".join(block_lines)

    if chomp == "-":
        result = result.rstrip("\n")
    elif chomp == "+":
        result = result + "\n"
    else:
        result = result.rstrip("\n") + ("\n" if block_lines else "")
    return result, idx


def _next_non_empty(lines: list[str], idx: int) -> int:
    while idx < len(lines):
        cleaned = _strip_comment(lines[idx])
        if cleaned.strip():
            return idx
        idx += 1
    return idx


def _parse_node(lines: list[str], idx: int, expected_indent: int) -> tuple[Any, int]:
    idx = _next_non_empty(lines, idx)
    if idx >= len(lines):
        return None, idx

    raw = _strip_comment(lines[idx])
    cur_indent = len(raw) - len(raw.lstrip(" "))
    content = raw.lstrip(" ")

    if content.startswith("- ") or content == "-":
        return _parse_sequence(lines, idx, cur_indent)
    if _split_key_value(content) is not None:
        return _parse_mapping(lines, idx, cur_indent)
    return _parse_scalar(content), idx + 1


def _parse_sequence(lines: list[str], idx: int, seq_indent: int) -> tuple[list[Any], int]:
    result: list[Any] = []
    while True:
        idx = _next_non_empty(lines, idx)
        if idx >= len(lines):
            break
        raw = _strip_comment(lines[idx])
        cur_indent = len(raw) - len(raw.lstrip(" "))
        content = raw.lstrip(" ")
        if cur_indent < seq_indent:
            break
        if cur_indent > seq_indent or not (content == "-" or content.startswith("- ")):
            break

        after_dash = content[1:].lstrip(" ") if len(content) > 1 else ""
        if not after_dash:
            idx += 1
            nxt = _next_non_empty(lines, idx)
            if nxt >= len(lines):
                result.append(None)
                break
            nxt_raw = _strip_comment(lines[nxt])
            nxt_indent = len(nxt_raw) - len(nxt_raw.lstrip(" "))
            if nxt_indent <= seq_indent:
                result.append(None)
                idx = nxt
                continue
            val, idx = _parse_node(lines, nxt, nxt_indent)
            result.append(val)
            continue

        if after_dash in {"|", "|-", "|+", ">", ">-", ">+"}:
            val, idx = _parse_block_scalar(lines, idx + 1, seq_indent, after_dash)
            result.append(val)
            continue

        kv = _split_key_value(after_dash)
        if kv is not None:
            item_indent = cur_indent + 2
            # Synthesize virtual line for first key of inline mapping inside sequence item
            synthetic_lines = list(lines)
            synthetic_lines[idx] = (" " * item_indent) + after_dash
            val, idx = _parse_mapping(synthetic_lines, idx, item_indent)
            result.append(val)
            continue

        result.append(_parse_scalar(after_dash))
        idx += 1

    return result, idx


def _parse_mapping(lines: list[str], idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while True:
        idx = _next_non_empty(lines, idx)
        if idx >= len(lines):
            break
        raw = _strip_comment(lines[idx])
        cur_indent = len(raw) - len(raw.lstrip(" "))
        content = raw.lstrip(" ")
        if cur_indent < map_indent:
            break
        if cur_indent > map_indent:
            break
        if content == "-" or content.startswith("- "):
            break

        kv = _split_key_value(content)
        if kv is None:
            raise ValueError(f"Invalid YAML mapping line {idx + 1}: {lines[idx]!r}")
        key, val_str = kv
        if val_str is None:
            idx += 1
            nxt = _next_non_empty(lines, idx)
            if nxt >= len(lines):
                result[key] = None
                break
            nxt_raw = _strip_comment(lines[nxt])
            nxt_indent = len(nxt_raw) - len(nxt_raw.lstrip(" "))
            if nxt_indent < map_indent or (
                nxt_indent == map_indent
                and not (nxt_raw.lstrip(" ").startswith("- ") or nxt_raw.lstrip(" ") == "-")
            ):
                result[key] = None
                idx = nxt
                continue
            val, idx = _parse_node(lines, nxt, nxt_indent)
            result[key] = val
        elif val_str in {"|", "|-", "|+", ">", ">-", ">+"}:
            val, idx = _parse_block_scalar(lines, idx + 1, map_indent, val_str)
            result[key] = val
        else:
            result[key] = _parse_scalar(val_str)
            idx += 1

    return result, idx


def load_yaml(text: str) -> Any:
    """Parse YAML frontmatter/sidecar text into Python primitives."""
    if not text or not text.strip():
        return {}
    lines = text.splitlines()
    idx = _next_non_empty(lines, 0)
    if idx >= len(lines):
        return {}
    val, _ = _parse_node(lines, idx, 0)
    return val


def split_frontmatter(content: str) -> tuple[dict[str, Any] | None, str]:
    """Split YAML frontmatter from Markdown body preserving exact body bytes.

    Strips ONLY the single delimiter newline immediately following the closing `---`.
    """
    if not content.startswith("---\n") and content != "---":
        return None, content

    # Search for closing `---` on its own line
    pos = 4
    while pos <= len(content):
        nl = content.find("\n", pos)
        if nl == -1:
            line = content[pos:]
            if line == "---":
                fm_text = content[4:pos]
                parsed = load_yaml(fm_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Frontmatter must be a YAML mapping")
                return parsed, ""
            break
        line = content[pos:nl]
        if line == "---":
            fm_text = content[4:pos]
            body = content[nl + 1 :]
            parsed = load_yaml(fm_text)
            if not isinstance(parsed, dict):
                raise ValueError("Frontmatter must be a YAML mapping")
            return parsed, body
        pos = nl + 1

    return None, content


def render_frontmatter(metadata: dict[str, Any], body: str) -> str:
    """Render YAML frontmatter + exact body bytes."""
    yaml_text = dump_yaml(metadata)
    if yaml_text:
        return f"---\n{yaml_text}\n---\n{body}"
    return f"---\n---\n{body}"
