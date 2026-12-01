"""
Pre-Database Structured Tool-Argument Validation (HTTP 422 Hardening).

Validates incoming agent tool arguments against each tool's committed JSON
Schema BEFORE any database query or mutation executes, preventing malformed
argument types (e.g., string IDs for integer columns, invalid nested fields,
invalid enums) from leaking internal SQLAlchemy/asyncpg HTTP 500 errors.
"""

from __future__ import annotations

from typing import Any


def _resolve_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Resolve local JSON Schema `$ref` pointers against `$defs` / `definitions`."""
    if "$ref" not in schema:
        return schema
    ref = str(schema["$ref"])
    if not ref.startswith("#/"):
        return schema
    target: Any = root
    for part in ref[2:].split("/"):
        if isinstance(target, dict) and part in target:
            target = target[part]
        else:
            return schema
    if isinstance(target, dict):
        merged = dict(target)
        for k, v in schema.items():
            if k != "$ref":
                merged[k] = v
        return merged
    return schema


def _describe_expected(schema: dict[str, Any], root: dict[str, Any]) -> str:
    s = _resolve_schema(schema, root)
    if "enum" in s:
        return f"one of {s['enum']}"
    if "anyOf" in s:
        parts = [_describe_expected(sub, root) for sub in s["anyOf"]]
        return " | ".join(dict.fromkeys(parts))
    if "oneOf" in s:
        parts = [_describe_expected(sub, root) for sub in s["oneOf"]]
        return " | ".join(dict.fromkeys(parts))
    t = s.get("type")
    if isinstance(t, list):
        return " | ".join(str(x) for x in t)
    if t == "array" and isinstance(s.get("items"), dict):
        return f"array[{_describe_expected(s['items'], root)}]"
    return str(t or "any")


def _validate_value(
    value: Any,
    schema: dict[str, Any],
    root: dict[str, Any],
    field_path: str,
) -> dict[str, Any] | None:
    s = _resolve_schema(schema, root)

    # Handle union schemas (`anyOf` / `oneOf`, e.g., Optional[int] -> [integer, null])
    for union_key in ("anyOf", "oneOf"):
        if union_key in s and isinstance(s[union_key], list):
            branches = s[union_key]
            # If value is None and null branch is allowed, accept immediately
            for br in branches:
                if _validate_value(value, br, root, field_path) is None:
                    return None
            # Prefer a more specific nested error if value is a dict/list matching one branch's type
            if isinstance(value, (dict, list)):
                for br in branches:
                    br_res = _resolve_schema(br, root)
                    br_type = br_res.get("type")
                    if (isinstance(value, dict) and br_type == "object") or (
                        isinstance(value, list) and br_type == "array"
                    ):
                        nested_err = _validate_value(value, br_res, root, field_path)
                        if nested_err is not None:
                            return nested_err
            expected_desc = _describe_expected(s, root)
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": expected_desc,
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected {expected_desc}, got {type(value).__name__}."
                ),
            }

    # Enum check
    if "enum" in s and isinstance(s["enum"], list):
        if value not in s["enum"]:
            allowed = list(s["enum"])
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": f"enum({allowed})",
                "allowed_values": allowed,
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid value for '{field_path}': "
                    f"{value!r} is not allowed; expected one of {allowed}."
                ),
            }

    expected_type = s.get("type")
    if isinstance(expected_type, list):
        for t in expected_type:
            sub = dict(s)
            sub["type"] = t
            if _validate_value(value, sub, root, field_path) is None:
                return None
        expected_desc = " | ".join(str(t) for t in expected_type)
        return {
            "error_code": "VALIDATION_ERROR",
            "offending_field": field_path,
            "expected_type": expected_desc,
            "received_type": type(value).__name__,
            "detail": (
                f"[ValidationError] Invalid argument '{field_path}': "
                f"expected {expected_desc}, got {type(value).__name__}."
            ),
        }

    if expected_type == "null":
        if value is not None:
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "null",
                "received_type": type(value).__name__,
                "detail": f"[ValidationError] Invalid argument '{field_path}': expected null, got {type(value).__name__}.",
            }
        return None

    if expected_type == "integer":
        if not (isinstance(value, int) and not isinstance(value, bool)):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "integer",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected integer, got {type(value).__name__} ({value!r})."
                ),
            }
    elif expected_type == "number":
        if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "number",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected number, got {type(value).__name__} ({value!r})."
                ),
            }
    elif expected_type == "string":
        if not isinstance(value, str):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "string",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected string, got {type(value).__name__}."
                ),
            }
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "boolean",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected boolean, got {type(value).__name__}."
                ),
            }
    elif expected_type == "array":
        if not isinstance(value, list):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "array",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected array, got {type(value).__name__}."
                ),
            }
        item_schema = s.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                err = _validate_value(item, item_schema, root, f"{field_path}[{idx}]")
                if err is not None:
                    return err
    elif expected_type == "object":
        if not isinstance(value, dict):
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": "object",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Invalid argument '{field_path}': "
                    f"expected object, got {type(value).__name__}."
                ),
            }
        props = s.get("properties") or {}
        req = s.get("required") or []
        for req_key in req:
            if req_key not in value:
                sub_expected = (
                    _describe_expected(props[req_key], root) if req_key in props else "any"
                )
                req_path = f"{field_path}.{req_key}" if field_path else req_key
                return {
                    "error_code": "VALIDATION_ERROR",
                    "offending_field": req_path,
                    "expected_type": sub_expected,
                    "received_type": "missing",
                    "detail": (
                        f"[ValidationError] Missing required argument '{req_path}' "
                        f"(expected {sub_expected})."
                    ),
                }
        for k, v in value.items():
            if k in props and isinstance(props[k], dict):
                # Optional (non-required) parameters explicitly passed as null/None
                # (e.g., serialized defaults in journaled replay payloads) are valid.
                if v is None and k not in req:
                    continue
                sub_path = f"{field_path}.{k}" if field_path else k
                err = _validate_value(v, props[k], root, sub_path)
                if err is not None:
                    return err

    # Numeric bounds check when value is a valid int/float
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in s and value < s["minimum"]:
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": f"{expected_type or 'number'} >= {s['minimum']}",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Argument '{field_path}' must be >= {s['minimum']}, got {value}."
                ),
            }
        if "exclusiveMinimum" in s and value <= s["exclusiveMinimum"]:
            return {
                "error_code": "VALIDATION_ERROR",
                "offending_field": field_path,
                "expected_type": f"{expected_type or 'number'} > {s['exclusiveMinimum']}",
                "received_type": type(value).__name__,
                "detail": (
                    f"[ValidationError] Argument '{field_path}' must be > {s['exclusiveMinimum']}, got {value}."
                ),
            }

    return None


def validate_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    parameters_schema: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """
    Validate top-level and nested tool arguments against `parameters_schema`.

    Returns `None` if valid, or a structured validation-error dict suitable for
    an HTTP 422 response without ever touching the database.
    """
    if not parameters_schema or not isinstance(parameters_schema, dict):
        return None
    err = _validate_value(arguments, parameters_schema, parameters_schema, "")
    if err is not None:
        err["tool_name"] = tool_name
    return err
