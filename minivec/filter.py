"""Metadata filter expressions for MiniVec collections.

A filter is a plain ``dict``.  Keys are either field names or one of the
logical operators ``$and`` / ``$or`` / ``$not``; a field condition is either a
literal (shorthand for ``$eq``) or a dictionary of comparison operators.

Example::

    {"lang": "zh", "year": {"$gte": 2020, "$lt": 2025}}
    {"$or": [{"tag": {"$in": ["a", "b"]}}, {"$not": {"flag": True}}]}

Supported comparison operators: ``$eq $ne $gt $gte $lt $lte $in $nin
$exists``.

Missing fields are treated conservatively: every operator except ``$exists:
false``, ``$ne`` and ``$nin`` evaluates to ``False`` when the field is absent.
Values that cannot be compared (for example a string against a number) never
raise: the comparison simply evaluates to ``False``.  Booleans are never equal
to integers, so ``True`` does not match ``1``.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any, Callable

__all__ = ["validate_filter", "compile_filter"]

#: Sentinel used to represent "the field is not present in the document".
_MISSING: Any = object()

#: Comparison operators accepted inside a field condition.
_OPERATORS: frozenset[str] = frozenset(
    {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$exists"}
)

#: Logical operators accepted at the top level of a filter expression.
_LOGICAL: frozenset[str] = frozenset({"$and", "$or", "$not"})

#: Operators that require a list operand.
_LIST_OPERATORS: frozenset[str] = frozenset({"$in", "$nin"})

#: Operators that require a boolean operand.
_BOOL_OPERATORS: frozenset[str] = frozenset({"$exists"})

#: Ordering operators.
_ORDER_OPERATORS: frozenset[str] = frozenset({"$gt", "$gte", "$lt", "$lte"})


# ----------------------------------------------------------------------
# value helpers
# ----------------------------------------------------------------------
def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real (non-boolean) number.

    Args:
        value: Any object.

    Returns:
        ``True`` for ``int`` / ``float`` (and numpy scalars) but ``False``
        for booleans, which are treated as a distinct type.
    """
    if isinstance(value, bool):
        return False
    return isinstance(value, numbers.Real)


def _comparable(a: object, b: object) -> bool:
    """Return whether ``a`` and ``b`` may be ordered against each other.

    Only numbers with numbers, strings with strings and booleans with booleans
    are considered comparable.  Everything else (for instance a string against
    a number, or ``None`` against anything) is treated as "not comparable",
    which the filter semantics map to ``False``.

    Args:
        a: Left operand.
        b: Right operand.

    Returns:
        ``True`` if a relational comparison is meaningful.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if _is_real(a) and _is_real(b):
        return True
    if isinstance(a, str) and isinstance(b, str):
        return True
    return False


def _eq(a: object, b: object) -> bool:
    """Compare two values for equality using MiniVec's filter semantics.

    Booleans are never equal to integers (``True`` does not match ``1``), and
    the missing-field sentinel is never equal to anything.

    Args:
        a: Left operand (often a value taken from the document).
        b: Right operand (often a literal from the filter).

    Returns:
        ``True`` when the two values are considered equal.
    """
    if a is _MISSING or b is _MISSING:
        return False
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    try:
        return bool(a == b)
    except Exception:  # pragma: no cover - defensive, exotic types
        return False


def _get(doc: object, field: str) -> Any:
    """Read ``field`` from a metadata document.

    Args:
        doc: Metadata mapping (``None`` is treated as an empty mapping).
        field: Field name to look up.

    Returns:
        The field value, or the missing-field sentinel.
    """
    if isinstance(doc, Mapping):
        return doc.get(field, _MISSING)
    return _MISSING


def _compare(op: str, value: object, target: object) -> bool:
    """Execute a single comparison.

    Args:
        op: Operator name, one of ``$eq $ne $gt $gte $lt $lte $in $nin
            $exists``.
        value: The value taken from the document; the missing-field sentinel
            when the field is absent.
        target: The operand supplied by the filter expression.

    Returns:
        ``True`` when the comparison holds.

    Raises:
        ValueError: If ``op`` is not a supported operator.
    """
    if op == "$eq":
        return _eq(value, target)
    if op == "$ne":
        return not _eq(value, target)
    if op == "$exists":
        return (value is not _MISSING) == bool(target)
    if op in _LIST_OPERATORS:
        items = target if isinstance(target, (list, tuple)) else (target,)
        found = any(_eq(value, item) for item in items)
        return found if op == "$in" else not found
    if op in _ORDER_OPERATORS:
        if value is _MISSING or not _comparable(value, target):
            return False
        try:
            if op == "$gt":
                return bool(value > target)  # type: ignore[operator]
            if op == "$gte":
                return bool(value >= target)  # type: ignore[operator]
            if op == "$lt":
                return bool(value < target)  # type: ignore[operator]
            return bool(value <= target)  # type: ignore[operator]
        except TypeError:
            return False
    raise ValueError(f"unknown filter operator: {op!r}")


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
def _validate_operand(field: str, op: str, operand: object) -> None:
    """Validate the operand of a single comparison operator.

    Args:
        field: Field name the operator belongs to (used in error messages).
        op: Operator name.
        operand: Operand supplied by the filter.

    Raises:
        ValueError: If the operand has the wrong shape for ``op``.
    """
    if op in _LIST_OPERATORS:
        if not isinstance(operand, (list, tuple)):
            raise ValueError(
                f"operator {op!r} on field {field!r} requires a list, "
                f"got {type(operand).__name__}"
            )
    elif op in _BOOL_OPERATORS:
        if not isinstance(operand, bool):
            raise ValueError(
                f"operator {op!r} on field {field!r} requires a boolean, "
                f"got {type(operand).__name__}"
            )


def _validate_field_ops(field: str, cond: dict) -> None:
    """Validate an operator dictionary attached to a single field.

    Args:
        field: Field name the condition belongs to.
        cond: Dictionary mapping operator names to operands.

    Raises:
        ValueError: If a key is not a known ``$`` operator or an operand has
            the wrong type.
    """
    for key, operand in cond.items():
        if not isinstance(key, str) or not key.startswith("$"):
            raise ValueError(
                f"invalid key {key!r} in the condition for field {field!r}: "
                "operator and literal keys cannot be mixed"
            )
        if key not in _OPERATORS:
            raise ValueError(
                f"unknown filter operator {key!r} for field {field!r}"
            )
        _validate_operand(field, key, operand)


def _validate_expr(expr: dict) -> None:
    """Validate a non-``None`` filter expression.

    Args:
        expr: The filter expression to validate.

    Raises:
        ValueError: If ``expr`` is not a dictionary or violates the syntax.
    """
    if not isinstance(expr, dict):
        raise ValueError(f"filter must be a dict, got {type(expr).__name__}")
    for key, value in expr.items():
        if not isinstance(key, str):
            raise ValueError(f"filter keys must be strings, got {key!r}")
        if key.startswith("$"):
            if key in ("$and", "$or"):
                if not isinstance(value, (list, tuple)):
                    raise ValueError(
                        f"operator {key!r} requires a list of filters, "
                        f"got {type(value).__name__}"
                    )
                for sub in value:
                    if not isinstance(sub, dict):
                        raise ValueError(
                            f"operator {key!r} expects dict elements, "
                            f"got {type(sub).__name__}"
                        )
                    _validate_expr(sub)
            elif key == "$not":
                if not isinstance(value, dict):
                    raise ValueError(
                        f"operator {key!r} requires a filter dict, "
                        f"got {type(value).__name__}"
                    )
                _validate_expr(value)
            else:
                raise ValueError(f"unknown top-level filter operator: {key!r}")
        else:
            if isinstance(value, dict) and any(
                isinstance(k, str) and k.startswith("$") for k in value
            ):
                _validate_field_ops(key, value)


def validate_filter(expr: dict) -> None:
    """Check the syntax of a filter expression.

    Args:
        expr: Filter expression to check.  ``None`` is accepted and treated as
            the empty filter.

    Returns:
        ``None``.

    Raises:
        ValueError: If a key is an unknown operator or the structure is
            invalid.  The message names the offending key.
    """
    if expr is None:
        return
    _validate_expr(expr)


# ----------------------------------------------------------------------
# compilation
# ----------------------------------------------------------------------
def _compile_field(field: str, cond: object) -> Callable[[dict], bool]:
    """Compile the condition attached to a single field.

    Args:
        field: Field name.
        cond: Either a literal (shorthand for ``$eq``) or a dictionary of
            comparison operators.

    Returns:
        A predicate taking a metadata document and returning a ``bool``.

    Raises:
        ValueError: If ``cond`` contains an unknown operator or a malformed
            structure.
    """
    if isinstance(cond, dict) and any(
        isinstance(k, str) and k.startswith("$") for k in cond
    ):
        _validate_field_ops(field, cond)
        checks: list[tuple[str, object]] = []
        for op, operand in cond.items():
            if op in _LIST_OPERATORS:
                operand = tuple(operand)  # type: ignore[arg-type]
            checks.append((op, operand))
        checks_t = tuple(checks)

        def pred_ops(doc: dict) -> bool:
            """Check every operator of the field condition (all must hold)."""
            value = _get(doc, field)
            for op, operand in checks_t:
                if not _compare(op, value, operand):
                    return False
            return True

        return pred_ops

    def pred_eq(doc: dict) -> bool:
        """Check an equality (or plain-operand) condition on one field."""
        return _eq(_get(doc, field), cond)

    return pred_eq


def _compile_expr(expr: dict) -> Callable[[dict], bool]:
    """Compile a validated filter expression into a predicate.

    Args:
        expr: Filter expression (already validated).

    Returns:
        A predicate taking a metadata document and returning a ``bool``.
    """
    parts: list[Callable[[dict], bool]] = []
    for key, value in expr.items():
        if key == "$and":
            subs = tuple(_compile_expr(sub) for sub in value)
            parts.append(lambda doc, _subs=subs: all(p(doc) for p in _subs))
        elif key == "$or":
            subs = tuple(_compile_expr(sub) for sub in value)
            parts.append(lambda doc, _subs=subs: any(p(doc) for p in _subs))
        elif key == "$not":
            sub = _compile_expr(value)
            parts.append(lambda doc, _sub=sub: not _sub(doc))
        else:
            parts.append(_compile_field(key, value))
    if len(parts) == 1:
        return parts[0]
    parts_t = tuple(parts)

    def pred_all(doc: dict) -> bool:
        """Check every sub-expression of the conjunction."""
        return all(p(doc) for p in parts_t)

    return pred_all


def _always_true(doc: dict) -> bool:
    """Return ``True`` for every document.

    Args:
        doc: Metadata document (ignored).

    Returns:
        ``True``.
    """
    return True


def compile_filter(expr: dict | None) -> Callable[[dict], bool]:
    """Compile a filter expression into a predicate function.

    Args:
        expr: Filter expression, or ``None`` / ``{}`` for "match everything".

    Returns:
        A callable taking a metadata document (a ``dict``; ``None`` is treated
        as an empty document) and returning a ``bool``.

    Raises:
        ValueError: If the expression is syntactically invalid.
    """
    if expr is None:
        return _always_true
    validate_filter(expr)
    if not expr:
        return _always_true
    return _compile_expr(expr)
