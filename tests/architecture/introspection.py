"""Detect code that reaches a part's class or attributes by name.

A model module reads what a part declares through plain attribute access, and
chooses between kinds with a ``match`` on their class. Each spelling below
does one of those by name, which a rename or a new kind slips past silently.
"""

from __future__ import annotations

import ast

#: Attributes that name a class rather than hold a value.
_CLASS_NAME_ATTRIBUTES = frozenset({"__name__", "__qualname__", "__class__"})
#: Built-ins that read, test or write an attribute by its name.
_BY_NAME = frozenset({"getattr", "hasattr", "setattr", "delattr"})


def _names_a_class(node: ast.expr) -> bool:
    """``x.__name__``, ``x.__class__`` or ``type(x)``."""
    if isinstance(node, ast.Attribute) and node.attr in _CLASS_NAME_ATTRIBUTES:
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "type"
    )


def _is_kind(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "kind"


def by_name_sites(source: str) -> list[str]:
    """``line: what`` for every place ``source`` compares, matches or looks
    up a class name or a ``kind``, or passes an attribute name as a literal."""
    found = []
    for node in ast.walk(ast.parse(source)):
        operands: list[ast.expr] = []
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
        elif isinstance(node, ast.Match):
            operands = [node.subject]
        elif isinstance(node, ast.Subscript):
            operands = [node.slice]
        for operand in operands:
            if _names_a_class(operand):
                found.append(f"{node.lineno}: a class compared by its name")
            if _is_kind(operand):
                found.append(f"{node.lineno}: a kind dispatched by its string")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _BY_NAME
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            found.append(
                f"{node.lineno}: {node.func.id} of the literal {node.args[1].value!r}"
            )
    return found
