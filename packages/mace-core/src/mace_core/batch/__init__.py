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

**A requirement changes no number.** It reads the host view of the batch
(:class:`BatchHostView`), never positions or parameters, and builds fields
that are a pure function of it.

**Padding.** Requirements are built on the padded batch. A requirement takes
sizes and padding from the batch's :class:`~mace_core.graph.GraphInfo`, skips
padding structures, and writes the rows it must write for them as self-pairs
on one padding atom (:func:`~mace_core.graph.padding_atom`). A requirement's own
dimensions are padded beside nodes, edges and structures, under the policy
the batch records and never below their floor.

**One loop.** :func:`build_requirements` builds every requirement, numpy as
the reference and any framework through its :class:`BatchFramework` hooks, so
each kind is built, sized and checked the same way wherever it runs.

The requirement type and its registry live below the layout, in
:mod:`mace_core.graph.requirement` and
:mod:`mace_core.graph.requirement_registry`, since a layout holds
requirements and reads their records back; this package builds them on a
batch and re-exports both. Nothing here imports a framework.
"""

from mace_core.batch.build import (
    NUMPY_BATCH,
    BatchFramework,
    batch_host_view,
    build_requirements,
)
from mace_core.graph.requirement import (
    HOST_VIEW_KEYS,
    BatchHostView,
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
    "NUMPY_BATCH",
    "REQUIREMENT_GROUP",
    "BatchFramework",
    "BatchHostView",
    "BatchRequirement",
    "BatchRequirementError",
    "DiscoveredRequirementKind",
    "DuplicateRequirementKindError",
    "RequirementKindNotAvailableError",
    "StructureHostView",
    "available_requirement_kinds",
    "batch_host_view",
    "build_requirements",
    "collect_requirements",
    "get_framework_builder",
    "get_requirement_type",
    "requirement_from_record",
    "requirement_record",
]
