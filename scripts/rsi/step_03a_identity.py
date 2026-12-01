"""Strict step 03A identities.

pair_id is accepted only as a non-bool int that is already >= 0.
This module does not call int() on the supplied value. Strings, bools,
floats, null, and empty values stay illegal even when int() would succeed.
"""

from __future__ import annotations

from typing import Any, Mapping


class InputIdentityError(Exception):
    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        super().__init__(errors[0]["detail"] if errors else "input identity")


def check_pair_id(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return f"pair_id={value!r}"
    return None


def check_record_id(value: Any) -> str | None:
    if isinstance(value, str) and value.strip() and value == value.strip():
        return None
    return f"record_id={value!r}"


def check_run_id(value: Any) -> str | None:
    if isinstance(value, str) and value and value == value.strip():
        return None
    return f"run_id={value!r}"


def _alias(
    row: Mapping[str, Any],
    keys: tuple[str, ...],
    check,
    illegal_code: str,
    conflict_code: str,
    missing_code: str,
) -> tuple[Any, list[dict[str, str]]]:
    present = [key for key in keys if key in row]
    if not present:
        return None, [{"code": missing_code, "detail": missing_code}]
    accepted = []
    errors = []
    for key in present:
        value = row[key]
        if check(value):
            errors.append({"code": illegal_code, "detail": f"{key}={value!r}"})
        else:
            accepted.append(value)
    if errors:
        return None, errors
    if len(set(accepted)) != 1:
        return None, [{"code": conflict_code, "detail": repr(accepted)}]
    return accepted[0], []


def resolve_pair_id(row: Mapping[str, Any]) -> tuple[int | None, list[dict[str, str]]]:
    return _alias(row, ("pair_id", "_pair_id"), check_pair_id, "illegal_pair_id", "pair_id_conflict", "missing_pair_id")


def resolve_record_id(row: Mapping[str, Any]) -> tuple[str | None, list[dict[str, str]]]:
    return _alias(
        row,
        ("record_id",),
        check_record_id,
        "illegal_record_id",
        "record_id_conflict",
        "missing_record_id",
    )


def resolve_run_id(row: Mapping[str, Any]) -> tuple[str | None, list[dict[str, str]]]:
    return _alias(
        row,
        ("run_id", "_harness_run_id"),
        check_run_id,
        "illegal_run_id",
        "run_id_conflict",
        "missing_run_id",
    )


def require_pair_id(value: Any) -> int:
    detail = check_pair_id(value)
    if detail:
        raise InputIdentityError([{"code": "illegal_pair_id", "detail": detail}])
    return value


def require_record_id(value: Any) -> str:
    detail = check_record_id(value)
    if detail:
        raise InputIdentityError([{"code": "illegal_record_id", "detail": detail}])
    return value


def require_run_id(value: Any) -> str:
    detail = check_run_id(value)
    if detail:
        raise InputIdentityError([{"code": "illegal_run_id", "detail": detail}])
    return value


def legacy_int_coercion(value: Any) -> int:
    """The previous adapter's conversion. Kept only as before-evidence."""
    return int(value)
