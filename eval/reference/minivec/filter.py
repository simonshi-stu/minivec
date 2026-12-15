"""Metadata filter expressions (a small Mongo-style language)."""
from __future__ import annotations

from typing import Callable

Predicate = Callable[[dict], bool]

_OPS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$exists"}
_LOGICAL = {"$and", "$or", "$not"}
_MISSING = object()


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _equal(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def _ordered(a: object, b: object) -> bool:
    return (_is_number(a) and _is_number(b)) or (isinstance(a, str) and isinstance(b, str))


def _compare(op: str, value: object, target: object) -> bool:
    """Evaluate one operator; `value` is the stored field value (or missing)."""
    missing = value is _MISSING
    if op == "$exists":
        return (not missing) == bool(target)
    if op == "$ne":
        return missing or not _equal(value, target)
    if op == "$nin":
        return missing or not any(_equal(value, t) for t in target)  # type: ignore[union-attr]
    if missing:
        return False
    if op == "$eq":
        return _equal(value, target)
    if op == "$in":
        return any(_equal(value, t) for t in target)  # type: ignore[union-attr]
    if not _ordered(value, target):
        return False
    if op == "$gt":
        return value > target  # type: ignore[operator]
    if op == "$gte":
        return value >= target  # type: ignore[operator]
    if op == "$lt":
        return value < target  # type: ignore[operator]
    return value <= target  # type: ignore[operator]


def validate_filter(expr: dict) -> None:
    """Raise ValueError naming the offending key when the expression is malformed."""
    if not isinstance(expr, dict):
        raise ValueError("filter must be a dict")
    for key, cond in expr.items():
        if not isinstance(key, str):
            raise ValueError(f"filter key must be a string: {key!r}")
        if key in ("$and", "$or"):
            if not isinstance(cond, list) or not cond:
                raise ValueError(f"{key} requires a non-empty list")
            for sub in cond:
                validate_filter(sub)
        elif key == "$not":
            validate_filter(cond)
        elif key.startswith("$"):
            raise ValueError(f"unknown operator: {key}")
        elif isinstance(cond, dict):
            if not cond:
                raise ValueError(f"empty condition for field: {key}")
            for op, target in cond.items():
                if op not in _OPS:
                    raise ValueError(f"unknown operator: {op}")
                if op in ("$in", "$nin") and not isinstance(target, (list, tuple)):
                    raise ValueError(f"{op} requires a list")
                if op == "$exists" and not isinstance(target, bool):
                    raise ValueError("$exists requires a bool")


def _compile_field(field: str, cond: object) -> Predicate:
    """Compile the condition attached to a single field."""
    if isinstance(cond, dict):
        items = list(cond.items())
        return lambda meta: all(_compare(op, meta.get(field, _MISSING), t) for op, t in items)
    return lambda meta: _compare("$eq", meta.get(field, _MISSING), cond)


def _compile(expr: dict) -> Predicate:
    parts: list[Predicate] = []
    for key, cond in expr.items():
        if key == "$and":
            subs = [_compile(s) for s in cond]
            parts.append(lambda meta, subs=subs: all(p(meta) for p in subs))
        elif key == "$or":
            subs = [_compile(s) for s in cond]
            parts.append(lambda meta, subs=subs: any(p(meta) for p in subs))
        elif key == "$not":
            inner = _compile(cond)
            parts.append(lambda meta, inner=inner: not inner(meta))
        else:
            parts.append(_compile_field(key, cond))
    return lambda meta: all(p(meta) for p in parts)


def compile_filter(expr: dict | None) -> Predicate:
    """Turn a filter expression into a predicate over a metadata dict."""
    if not expr:
        return lambda meta: True
    validate_filter(expr)
    inner = _compile(expr)
    return lambda meta: inner(meta if meta is not None else {})
