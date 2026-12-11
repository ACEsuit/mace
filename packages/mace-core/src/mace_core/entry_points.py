"""Finding plugins through entry points, the same way for every registry.

Kernel backends, dataset backends, neighbour-list providers and batch
requirement kinds are all found through entry points, so a plugin can live in
its own distribution with no edit here. They share one rule: **a name is
registered once.** It lives in one group, and within that group two entry
points that name the same object are one registration. Two that name
different objects in one group would resolve by install order, and one name
in two groups would resolve by group order, so both raise, naming the two
entry points. Each registry keeps its own error type and decides how to load
and check what it finds.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import EntryPoint, entry_points
from typing import Literal, get_args

__all__ = ["FRAMEWORKS", "Framework", "describe", "plugin_group", "registered"]

#: The frameworks a plugin may be registered for, each in its own group.
Framework = Literal["torch", "jax"]

FRAMEWORKS: frozenset[str] = frozenset(get_args(Framework))


def plugin_group(base: str, framework: str | None = None) -> str:
    """``base``, or ``base.<framework>`` for a framework's own plugins.

    Raises:
        ValueError: for a framework not in :data:`FRAMEWORKS`, which would
            otherwise name a group nothing registers in.
    """
    if framework is None:
        return base
    if framework not in FRAMEWORKS:
        raise ValueError(
            f"{framework!r} is not a framework plugins register for; the "
            f"frameworks are {sorted(FRAMEWORKS)}."
        )
    return f"{base}.{framework}"


def describe(entry: EntryPoint) -> str:
    """An entry point as ``name = value (from distribution)``."""
    distribution = getattr(getattr(entry, "dist", None), "name", None)
    origin = distribution or "an unknown distribution"
    return f"{entry.name} = {getattr(entry, 'value', '?')} (from {origin})"


def registered(
    groups: Sequence[str], *, error: type[Exception], what: str
) -> dict[str, EntryPoint]:
    """Every entry point of ``groups`` by name, read from metadata only.

    Args:
        groups: The groups searched together; a name is registered in at most
            one of them.
        error: The registry's error for a name registered twice.
        what: What a name names, for the message ("backend name", "kind").

    Raises:
        error: if two entry points register different objects under one name
            in a group, or one name in two groups.
    """
    by_name: dict[str, EntryPoint] = {}
    groups_of: dict[str, str] = {}
    for group in groups:
        for entry in entry_points(group=group):
            first_entry = by_name.setdefault(entry.name, entry)
            first_group = groups_of.setdefault(entry.name, group)
            if first_group != group:
                raise error(
                    f"the {what} {entry.name!r} is registered in both "
                    f"{first_group!r} ({describe(first_entry)}) and {group!r} "
                    f"({describe(entry)}); a name lives in one group. Remove it "
                    f"from one of them."
                )
            if getattr(first_entry, "value", None) != getattr(entry, "value", None):
                raise error(
                    f"two entry points register the {what} {entry.name!r} in "
                    f"{group!r}: {describe(first_entry)} and {describe(entry)}. "
                    f"Neither is chosen, because the choice would follow install "
                    f"order. Uninstall one of the two distributions, or register "
                    f"one under another name."
                )
    return by_name
