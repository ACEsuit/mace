"""Batch requirements: fields a consumer needs on a batch, declared as data.

A consumer, a model or a kernel backend, declares the fields it needs beyond
the graph core as a frozen :class:`BatchRequirement`. A builder registered for
the requirement's ``kind`` produces them on the collated, padded batch,
wherever batches are built (a loader worker, the calculator, a runtime
adapter) and never inside a forward. The model never learns where a field
came from. Edge order, :class:`mace_core.edges.EdgeOrder`, is the first kind.

**A requirement is data.** Its parameters hold plain values only: ``str``,
``int``, ``float``, ``bool``, a ``Literal``, tuples and frozensets of those,
and other requirements. So it pickles without code, hashes, compares,
deduplicates, and is recorded with the :class:`~mace_core.graph.GraphLayout`.
The batch fields its builder writes are declared by ``batch_fields()``. A
consumer that declares nothing pays nothing.

**Builders are found by kind.** A kind registers one
:class:`RequirementBuilder` in the entry point group
``mace.batch_requirements``, and may register a framework builder under
``mace.batch_requirements.<framework>`` for inputs that live on a device. A
worker imports the builder of the kind it is handed, so no callable is ever
pickled. As with the kernel backends, discovery records import failures,
resolution raises, and a kind registered twice is refused. Resolving a kind
imports only its builder, once per process: a scan of the entry points costs
over a millisecond and :func:`~mace_core.graph.graph_sample` validates every
structure against every requirement.

**A requirement changes no number.** A builder reads the host view of the
batch (:class:`BatchHostView`), never positions or parameters, and returns
fields that are a pure function of it; the one kind that reorders anything
(edge order) only permutes the edge axis.

**Padding.** Requirements are built on the padded batch. A builder takes
sizes and padding from the batch's :class:`~mace_core.graph.GraphInfo`, skips
padding structures, and writes the rows it must write for them as self-pairs
on one padding atom (:func:`~mace_core.graph.padding_atom`). A requirement's own
dimensions are padded beside nodes, edges and structures:
:func:`requirement_budgets` sizes them under each policy and never below their
floor.

The requirement type and its builder registry live below the layout, in
:mod:`mace_core.graph.requirement` and
:mod:`mace_core.graph.requirement_registry`, since a layout holds
requirements and reads their records back; this package builds them on a
batch and re-exports both. Nothing here imports a framework.
"""

from mace_core.batch.build import (
    BatchHostView,
    batch_host_view,
    build_requirements,
    check_reads,
    check_requirement_fields,
    checked_build,
    measure_own_dimensions,
    padding_of,
    permute_edges,
    requirement_budgets,
)
from mace_core.graph.requirement import (
    EDGE_PERMUTATION,
    HOST_VIEW_KEYS,
    BatchRequirement,
    BatchRequirementError,
    StructureHostView,
    build_order,
    collect_requirements,
    requirement_record,
)
from mace_core.graph.requirement_registry import (
    REQUIREMENT_GROUP,
    DiscoveredRequirementBuilder,
    DuplicateRequirementBuilderError,
    RequirementBuilder,
    RequirementBuilderNotAvailableError,
    available_requirement_builders,
    get_framework_builder,
    get_requirement_builder,
    requirement_from_record,
)

__all__ = [
    "EDGE_PERMUTATION",
    "HOST_VIEW_KEYS",
    "REQUIREMENT_GROUP",
    "BatchHostView",
    "BatchRequirement",
    "BatchRequirementError",
    "DiscoveredRequirementBuilder",
    "DuplicateRequirementBuilderError",
    "RequirementBuilder",
    "RequirementBuilderNotAvailableError",
    "StructureHostView",
    "available_requirement_builders",
    "batch_host_view",
    "build_order",
    "build_requirements",
    "check_reads",
    "check_requirement_fields",
    "checked_build",
    "collect_requirements",
    "get_framework_builder",
    "get_requirement_builder",
    "measure_own_dimensions",
    "padding_of",
    "permute_edges",
    "requirement_budgets",
    "requirement_from_record",
    "requirement_record",
]
