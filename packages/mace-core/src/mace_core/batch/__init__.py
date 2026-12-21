"""Batch requirements: fields a consumer needs on a batch, declared as data.

A consumer, a model or a kernel backend, declares the fields it needs beyond
the graph core as a frozen :class:`BatchRequirement`. Its class builds them
on the collated, padded batch, wherever batches are built (a loader worker,
the calculator, a runtime adapter) and never inside a forward. The model
never learns where a field came from.

**A requirement is data.** It is a frozen config section whose parameters
hold plain values only: ``str``, ``int``, ``float``, ``bool``, a ``Literal``
of ``str``, ``int`` or ``bool`` values, tuples of those, and other
requirements. So it pickles by reference to its class, hashes, compares,
deduplicates, and is recorded with the :class:`~mace_core.graph.GraphLayout`.
The batch fields it builds are declared by ``batch_fields()``. A consumer
that declares nothing pays nothing.

**Kinds are found by entry point.** A kind registers its class in the entry
point group ``mace.batch_requirements``, which is how a recorded layout reads
its requirements back, and may register a framework builder under
``mace.batch_requirements.<framework>`` for inputs that live on a device. As
with the kernel backends, discovery records import failures, resolution
raises, and a kind registered twice is refused. Resolving a kind imports only
its entry point, once per process.

**A requirement changes no number.** It reads the host arrays of the batch
named in :data:`HOST_VIEW_KEYS` and the declared per-structure inputs, never
positions or parameters, and builds fields that are a pure function of them.

The requirement type and its registry live below the layout, in
:mod:`mace_core.graph.requirement` and
:mod:`mace_core.graph.requirement_registry`, since a layout holds
requirements and reads their records back; this package re-exports both.
Nothing here imports a framework.
"""

from mace_core.graph.requirement import (
    HOST_VIEW_KEYS,
    BatchRequirement,
    BatchRequirementError,
    StructureHostView,
    collect_requirements,
    requirement_record,
)
from mace_core.graph.requirement_registry import (
    REQUIREMENT_GROUP,
    DiscoveredRequirementKind,
    DuplicateRequirementKindError,
    RequirementKindNotAvailableError,
    available_requirement_kinds,
    get_framework_builder,
    get_requirement_type,
    requirement_from_record,
)

__all__ = [
    "HOST_VIEW_KEYS",
    "REQUIREMENT_GROUP",
    "BatchRequirement",
    "BatchRequirementError",
    "DiscoveredRequirementKind",
    "DuplicateRequirementKindError",
    "RequirementKindNotAvailableError",
    "StructureHostView",
    "available_requirement_kinds",
    "collect_requirements",
    "get_framework_builder",
    "get_requirement_type",
    "requirement_from_record",
    "requirement_record",
]
