"""Batch requirements: data, collection, the builder registry and the numpy build.

The kind exercised here, ``test_pairs``, is registered through an entry point
that points back at this module, so it is found the way a third-party kind
is. It lists every ordered pair of atoms of each real structure, which depends
on structure membership only: an own dimension, padding rows, and a structure
it refuses (more atoms than ``max_atoms``).
"""

from __future__ import annotations

import dataclasses
import enum
import pickle
import subprocess
import sys
import textwrap
from typing import ClassVar, Literal, get_args

import numpy as np
import pytest
from mace_core.batch import (
    BatchHostView,
    BatchRequirement,
    BatchRequirementError,
    DuplicateRequirementBuilderError,
    RequirementBuilder,
    RequirementBuilderNotAvailableError,
    available_requirement_builders,
    batch_host_view,
    build_requirements,
    collect_requirements,
    get_framework_builder,
    get_requirement_builder,
    requirement_from_record,
    requirement_record,
)
from mace_core.batch.build import NUMPY_BATCH, _checked_build, _requirement_budgets
from mace_core.config import BaseConfig
from mace_core.data import Configuration
from mace_core.edges import EdgeOrder
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    GraphInfo,
    GraphLayout,
    NoPadding,
    PaddingInfo,
    PaddingOverflowError,
    check_layout,
    check_padding_policy,
    graph_layout,
    graph_sample,
    padding_atom,
    padding_budget,
    requirement_registry,
)
from mace_core.graph.schema import FieldSpec
from mace_core.neighbors import AllPairsBackend
from mace_core.observables import InputSpec
from mace_core_batches import padded_batch

ELEMENTS = (1, 8)
CUTOFF = 2.0


@dataclasses.dataclass(frozen=True)
class Pairs(BatchRequirement):
    """Every ordered pair of atoms of each real structure, at most
    ``max_atoms`` atoms per structure."""

    kind: ClassVar[str] = "test_pairs"
    field_prefix: ClassVar[str] = "pairs"

    max_atoms: int = 8

    def batch_fields(self):
        return {
            "pairs_index": FieldSpec(shape=(2, "pairs:count"), dtype="int64"),
            "pairs_structure": FieldSpec(shape=("pairs:count",), dtype="int64"),
        }

    def own_dims(self):
        return {"pairs:count": 2}

    def reads(self):
        return frozenset({"ptr"})


def _real_pairs(view: BatchHostView) -> tuple[np.ndarray, np.ndarray]:
    ptr, padding = view["ptr"], view.info.padding
    assert padding is not None
    index, structure = [], []
    for graph in range(padding.n_real_graphs):
        nodes = np.arange(ptr[graph], ptr[graph + 1])
        senders, receivers = np.meshgrid(nodes, nodes, indexing="ij")
        keep = senders != receivers
        index.append(np.stack((senders[keep], receivers[keep])))
        structure.append(np.full(int(keep.sum()), graph))
    return (
        np.concatenate(index or [np.zeros((2, 0))], axis=1).astype(np.int64),
        np.concatenate(structure or [np.zeros(0)]).astype(np.int64),
    )


def _build_pairs(requirement, view, budgets):
    index, structure = _real_pairs(view)
    rows = len(structure) if budgets is None else budgets["pairs:count"]
    padding = rows - len(structure)
    atom = padding_atom(view.info)
    assert padding == 0 or atom is not None
    return {
        "pairs_index": np.concatenate(
            (index, np.full((2, padding), atom or 0, dtype=np.int64)), axis=1
        ),
        "pairs_structure": np.concatenate(
            (structure, np.full(padding, view.info.num_graphs - 1, dtype=np.int64))
        ),
    }


def _measure_pairs(requirement, view):
    return {"pairs:count": len(_real_pairs(view)[1])}


def _validate_pairs(requirement, structure):
    if structure.n_atoms > requirement.max_atoms:
        raise BatchRequirementError(
            f"{structure.n_atoms} atoms, over the {requirement.max_atoms} the pair "
            f"list takes. Raise max_atoms."
        )


def _check_pairs(requirement, graph, info):
    del requirement, graph, info


#: A registration whose requirement type is registered under another kind.
MISNAMED = RequirementBuilder(
    EdgeOrder, _build_pairs, _measure_pairs, _validate_pairs, _check_pairs
)

#: Neither a RequirementBuilder nor a function.
NOT_A_BUILDER = 42

#: A builder whose requirement type is not a requirement.
NOT_A_REQUIREMENT = RequirementBuilder(
    int,  # ty: ignore[invalid-argument-type]
    _build_pairs,
    _measure_pairs,
    _validate_pairs,
    _check_pairs,
)


@dataclasses.dataclass(frozen=True)
class Tabled(BatchRequirement):
    """A parameter that is not plain data."""

    kind: ClassVar[str] = "test_tabled"
    field_prefix: ClassVar[str] = "tabled"

    table: dict[str, int] = dataclasses.field(default_factory=dict)

    def batch_fields(self):
        return {}


#: A builder whose requirement type holds a dict.
TABLED = RequirementBuilder(
    Tabled, _build_pairs, _measure_pairs, _validate_pairs, _check_pairs
)

#: The entry point ``test_pairs`` names.
PAIRS = RequirementBuilder(
    Pairs, _build_pairs, _measure_pairs, _validate_pairs, _check_pairs
)


@pytest.fixture(autouse=True)
def _fresh_registry(fresh_requirement_registry):
    """Each test resolves kinds against its own entry points."""


@pytest.fixture(name="registered")
def fixture_registered(install_distribution):
    install_distribution(
        "pairs",
        {"mace.batch_requirements": [f"test_pairs = {__name__}:PAIRS"]},
    )


def _structure(n_atoms, seed=0, periodic=False):
    rng = np.random.default_rng(seed)
    return Configuration(
        atomic_numbers=rng.choice(ELEMENTS, size=n_atoms),
        positions=rng.uniform(0.0, 1.5, size=(n_atoms, 3)),
        cell=np.eye(3) * 4.0 if periodic else None,
        pbc=(True, True, True) if periodic else None,
    )


def _padded(structures, layout, policy):
    return padded_batch(structures, layout, policy, AllPairsBackend())


# --- a requirement is data ------------------------------------------------------------


def test_a_requirement_pickles_as_a_value():
    requirement = Pairs(max_atoms=5)
    assert pickle.loads(pickle.dumps(requirement)) == requirement


@pytest.mark.parametrize("value", [np.int64(3), 2.5, "8", True, None, print])
def test_a_requirement_with_a_value_that_is_not_its_type_is_refused(value):
    with pytest.raises(BatchRequirementError, match="declared int"):
        Pairs(max_atoms=value)


@dataclasses.dataclass(frozen=True)
class Nested(BatchRequirement):
    """A requirement holding every plain type, and another requirement."""

    kind: ClassVar[str] = "test_nested"
    field_prefix: ClassVar[str] = "nested"

    child: Pairs = Pairs()
    scales: tuple[float, ...] = ()
    names: frozenset[str] = frozenset()
    side: Literal["receiver", "sender"] = "receiver"
    pair: tuple[int, str] = (0, "")
    children: tuple[Pairs, ...] = ()

    def batch_fields(self):
        return {}


def test_a_requirement_nesting_plain_values_and_requirements_is_accepted():
    Nested(Pairs(3), (1.5, 2.0), frozenset({"x", "y"}), "sender")


@pytest.mark.parametrize(
    "parameters",
    [
        {"scales": (1.5, [1])},
        {"scales": (1.5, float("nan"))},
        {"names": "x"},
        {"side": "recevier"},
        {"child": "Pairs(3)"},
    ],
)
def test_a_value_that_is_not_its_declared_type_is_refused(parameters):
    with pytest.raises(BatchRequirementError, match=r"declared|NaN"):
        Nested(**parameters)


def test_a_value_is_held_as_its_declared_type():
    """A collection of another kind is held as the declared one, and a number
    as a Python number, so equal requirements are one and the record is the
    same before and after a round trip."""
    nested = Nested(
        scales=[1, np.float32(1.5)],  # ty: ignore[invalid-argument-type]
        names={"x"},  # ty: ignore[invalid-argument-type]
        pair=[0, "a"],  # ty: ignore[invalid-argument-type]
    )
    assert nested.scales == (1.0, 1.5)
    assert all(type(scale) is float for scale in nested.scales)
    assert nested.names == frozenset({"x"}) and nested.pair == (0, "a")
    assert nested == Nested(scales=(1.0, 1.5), names=frozenset({"x"}), pair=(0, "a"))


def test_a_field_typed_with_something_a_record_cannot_carry_is_refused():
    @dataclasses.dataclass(frozen=True)
    class Loose(BatchRequirement):
        kind: ClassVar[str] = "test_loose"
        field_prefix: ClassVar[str] = "loose"
        values: tuple = ()

        def batch_fields(self):
            return {}

    with pytest.raises(BatchRequirementError, match="typed tuple"):
        Loose()


class _Mode(enum.Enum):
    ONE = 1


@pytest.mark.parametrize("hint", [Literal[_Mode.ONE], Literal[b"bytes"], Literal[None]])
def test_a_literal_of_a_value_a_record_cannot_carry_is_refused(hint):
    """A Literal holds str, int or bool values: an enum member or bytes
    would pass construction and then fail when the layout records it. The
    class is made at run time, since this module's annotations are strings."""
    chosen = dataclasses.make_dataclass(
        "Chosen",
        [("choice", hint)],
        bases=(BatchRequirement,),
        frozen=True,
        namespace={
            "kind": "test_chosen",
            "field_prefix": "chosen",
            "batch_fields": lambda self: {},
        },
    )

    with pytest.raises(BatchRequirementError, match="Literal of str, int or bool"):
        chosen(*get_args(hint))


def test_a_record_reads_back_through_the_registered_kind(registered):
    del registered
    requirement = Pairs(max_atoms=5)
    record = requirement_record(requirement)
    assert record == {"kind": "test_pairs", "max_atoms": 5}
    assert requirement_from_record(record) == requirement
    with pytest.raises(BatchRequirementError, match=r"(?s)does not match.*max_atom"):
        requirement_from_record({"kind": "test_pairs", "max_atom": 5})
    with pytest.raises(BatchRequirementError, match="has no 'kind'"):
        requirement_from_record({"max_atoms": 5})


def test_a_layout_copied_with_other_requirements_describes_them(registered):
    del registered
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF)
    copied = layout.model_copy(update={"requirements": (Pairs(4),)})
    assert set(copied.requirement_fields()) == {"pairs_index", "pairs_structure"}
    assert copied.own_dims() == {"pairs:count": 2}


def test_the_layout_records_its_requirements_in_the_resolved_config(registered):
    """A layout's requirements reach ``config.resolved`` as kind and fields, and
    the record loads back to equal requirements."""
    del registered

    class RunConfig(BaseConfig):
        layout: GraphLayout

    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Pairs(4), Pairs(4)])
    config = RunConfig(layout=layout)
    resolved = config.to_resolved_dict()
    assert resolved["layout"]["requirements"] == [
        {"kind": "test_pairs", "max_atoms": 4}
    ]
    assert RunConfig.from_dict(resolved).layout == layout


def test_a_field_typed_with_the_base_class_is_refused():
    @dataclasses.dataclass(frozen=True)
    class Any(BatchRequirement):
        kind: ClassVar[str] = "test_any"
        field_prefix: ClassVar[str] = "any"
        child: BatchRequirement = Pairs()

        def batch_fields(self):
            return {}

    with pytest.raises(BatchRequirementError, match="plain values only"):
        Any()


@pytest.fixture(name="nested_registered")
def fixture_nested_registered(install_distribution):
    install_distribution(
        "nested",
        {
            "mace.batch_requirements": [
                f"test_pairs = {__name__}:PAIRS",
                f"test_nested = {__name__}:NESTED",
            ]
        },
    )


#: The entry point ``test_nested`` names.
NESTED = RequirementBuilder(
    Nested, _build_pairs, _measure_pairs, _validate_pairs, _check_pairs
)


def test_a_nested_record_reads_back_through_its_declared_type(nested_registered):
    del nested_registered
    nested = Nested(Pairs(3), (1.5,), frozenset({"x"}), "sender")
    record = requirement_record(nested)
    assert record["child"] == {"max_atoms": 3}
    assert requirement_from_record(record) == nested
    with pytest.raises(BatchRequirementError, match=r"(?s)does not match.*child.kind"):
        requirement_from_record(
            {**record, "child": {"kind": "test_pairs", "max_atoms": 3}}
        )


def test_a_record_written_before_a_defaulted_parameter_reads_back(nested_registered):
    """A record from before a type gained a defaulted parameter takes the
    default, at the top and in a nested record."""
    del nested_registered
    record = requirement_record(Nested(Pairs(3), (1.5,)))
    del record["names"], record["child"]["max_atoms"]
    assert requirement_from_record(record) == Nested(Pairs(), (1.5,))


def test_a_frozenset_is_recorded_as_a_sorted_list():
    assert requirement_record(Nested(names=frozenset({"z", "a", "m"})))["names"] == [
        "a",
        "m",
        "z",
    ]


@pytest.mark.parametrize("value", ["5", True, 5.0, [5], "five", frozenset({5})])
def test_a_record_value_is_checked_as_strictly_as_on_construction(registered, value):
    del registered
    with pytest.raises(BatchRequirementError, match=r"does not match|not JSON data"):
        requirement_from_record({"kind": "test_pairs", "max_atoms": value})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pair", [1, "a", 3], "pair"),
        ("pair", [1], "pair"),
        ("scales", "1.5", "scales"),
        ("scales", ["1.5"], "scales"),
        ("names", "x", "names"),
        ("child", {"max_atoms": 3, "extra": 1}, "child.extra"),
        ("child", [{"max_atoms": 3}], "child"),
        ("children", [{"max_atoms": 3}, {"max_atoms": 3, "extra": 1}], "children.1"),
        ("children", [{"max_atom": 3}], "children.0"),
    ],
)
def test_a_nested_record_with_a_malformed_value_is_refused(
    nested_registered, field, value, message
):
    del nested_registered
    record = requirement_record(Nested(Pairs(3), (1.5,), frozenset({"x"})))
    with pytest.raises(BatchRequirementError, match=message):
        requirement_from_record({**record, field: value})


def test_a_record_reads_floats_back_as_floats_and_keeps_infinity(nested_registered):
    del nested_registered
    record = requirement_record(Nested(Pairs(3), (1.0, float("inf"))))
    read = requirement_from_record({**record, "scales": [1, float("inf")]})
    assert isinstance(read, Nested)
    assert read.scales == (1.0, float("inf"))
    assert all(type(scale) is float for scale in read.scales)


# --- collection -----------------------------------------------------------------------


def test_equal_requirements_from_two_consumers_are_collected_once():
    assert collect_requirements([Pairs(4), Pairs(4), Pairs(4)]) == (Pairs(4),)
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Pairs(4), Pairs(4)])
    assert layout.requirements == (Pairs(4),)


def test_two_requirements_declaring_one_field_raise_naming_both():
    with pytest.raises(BatchRequirementError) as raised:
        collect_requirements([Pairs(4), Pairs(5)])
    assert "Pairs(max_atoms=4)" in str(raised.value)
    assert "Pairs(max_atoms=5)" in str(raised.value)


@dataclasses.dataclass(frozen=True)
class Misnamed(BatchRequirement):
    """A requirement declaring whatever field and dimension it is given."""

    kind: ClassVar[str] = "test_misnamed"
    field_prefix: ClassVar[str] = "edge"

    name: str = "edge_extra"
    shape: tuple[str, ...] = ("n_nodes",)
    own: tuple[tuple[str, int], ...] = ()

    def batch_fields(self):
        return {self.name: FieldSpec(shape=self.shape, dtype="int64")}

    def own_dims(self):
        return dict(self.own)


@pytest.mark.parametrize(
    ("requirement", "message"),
    [
        (Misnamed(name="edge_index"), "'edge_index', which is a key of the graph"),
        (Misnamed(name="edge_permutation"), "reserved for the permutation"),
        (Misnamed(name="spin"), "named 'edge_<name>'"),
        (Misnamed(shape=("n_pairs",)), "neither n_nodes"),
        (Misnamed(shape=("edge:pairs",)), "neither n_nodes"),
        (Misnamed(own=(("pairs:count", 1),)), "own dimension 'pairs:count'"),
        (Misnamed(shape=("edge:pairs",), own=(("edge:pairs", 0),)), "at least 1"),
    ],
)
def test_a_malformed_declaration_is_refused_by_name(requirement, message):
    with pytest.raises(BatchRequirementError, match=message):
        collect_requirements([requirement])


@pytest.mark.parametrize("floor", [2.5, True], ids=["float", "bool"])
def test_a_floor_that_is_not_an_integer_is_refused(floor, monkeypatch):
    monkeypatch.setattr(Misnamed, "own_dims", lambda self: {"edge:pairs": floor})
    with pytest.raises(BatchRequirementError, match="an integer of at least 1"):
        collect_requirements([Misnamed(shape=("edge:pairs",))])


def test_a_kind_that_is_not_an_identifier_is_refused_on_construction():
    @dataclasses.dataclass(frozen=True)
    class Hyphenated(BatchRequirement):
        kind: ClassVar[str] = "not-ident"
        field_prefix: ClassVar[str] = "hyphen"

    with pytest.raises(BatchRequirementError, match="kind is 'not-ident'"):
        Hyphenated()


def test_two_requirements_sharing_an_own_dimension_are_refused_naming_both():
    """Two edge requirements of one kind, each sizing ``edge:pairs`` its own
    way: one dimension has one size per batch."""
    small = Misnamed(name="edge_a", shape=("edge:pairs",), own=(("edge:pairs", 7),))
    large = Misnamed(name="edge_b", shape=("edge:pairs",), own=(("edge:pairs", 1),))
    with pytest.raises(BatchRequirementError, match="both declare the own dimension"):
        collect_requirements([small, large])


def test_an_undecorated_subclass_is_refused_with_the_fix():
    class Undecorated(Pairs):
        kind: ClassVar[str] = "test_undecorated"

    with pytest.raises(BatchRequirementError, match=r"Decorate it with @dataclass"):
        Undecorated()


def test_annotations_that_do_not_resolve_are_refused_naming_the_class():
    namespace: dict = {}
    exec(
        textwrap.dedent(
            """
            from __future__ import annotations
            import dataclasses
            from typing import ClassVar
            from mace_core.batch import BatchRequirement

            @dataclasses.dataclass(frozen=True)
            class Dangling(BatchRequirement):
                kind: ClassVar[str] = "test_dangling"
                field_prefix: ClassVar[str] = "dangling"
                x: Undefined = None
            """
        ),
        namespace,
    )
    with pytest.raises(BatchRequirementError, match="annotations of Dangling"):
        namespace["Dangling"]()


def test_two_kinds_sharing_a_prefix_are_refused():
    @dataclasses.dataclass(frozen=True)
    class Shadow(BatchRequirement):
        kind: ClassVar[str] = "test_shadow"
        field_prefix: ClassVar[str] = "pairs"

        def batch_fields(self):
            return {"pairs_shadow": FieldSpec(shape=("n_nodes",), dtype="int64")}

    with pytest.raises(BatchRequirementError, match="share the field prefix"):
        collect_requirements([Pairs(), Shadow()])


def test_a_requirement_reading_positions_is_refused_by_the_layout():
    @dataclasses.dataclass(frozen=True)
    class Peeking(BatchRequirement):
        kind: ClassVar[str] = "test_peeking"
        field_prefix: ClassVar[str] = "peek"

        def batch_fields(self):
            return {"peek_mark": FieldSpec(shape=("n_graphs",), dtype="int64")}

        def reads(self):
            return frozenset({"positions"})

    with pytest.raises(ValueError, match=r"reads \['positions'\]"):
        graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Peeking()])


def test_two_requirements_that_both_sort_the_edges_are_refused():
    with pytest.raises(BatchRequirementError, match="both permute the edges"):
        collect_requirements(
            [
                EdgeOrder(frozenset({"sort_by_sender"})),
                EdgeOrder(frozenset({"sort_by_sender", "sender_runs"})),
            ]
        )


def test_collecting_something_that_is_not_a_requirement_is_refused():
    with pytest.raises(BatchRequirementError, match="is not a BatchRequirement"):
        collect_requirements([Pairs(), "pairs"])  # ty: ignore[invalid-argument-type]


def test_an_optional_requirement_field_is_refused():
    @dataclasses.dataclass(frozen=True)
    class Optional(BatchRequirement):
        kind: ClassVar[str] = "test_optional"
        field_prefix: ClassVar[str] = "optional"

        def batch_fields(self):
            return {
                "optional_mark": FieldSpec(
                    shape=("n_nodes",), dtype="int64", required=False
                )
            }

    with pytest.raises(BatchRequirementError, match="required FieldSpec"):
        collect_requirements([Optional()])


def test_a_layout_refuses_requirements_that_are_not_a_list():
    with pytest.raises(ValueError, match="list of batch requirements"):
        GraphLayout.model_validate(
            {
                "atomic_numbers": ELEMENTS,
                "heads": ["Default"],
                "cutoff": CUTOFF,
                "requirements": Pairs(4),
            }
        )


# --- the registry ---------------------------------------------------------------------


def test_a_kind_registered_through_an_entry_point_is_found(registered):
    del registered
    kinds = {found.kind: found for found in available_requirement_builders()}
    assert kinds["test_pairs"].loaded
    assert kinds["edge_order"].loaded
    assert get_requirement_builder("test_pairs") is PAIRS


def test_an_unregistered_kind_is_refused_naming_the_registered_ones():
    with pytest.raises(RequirementBuilderNotAvailableError, match="edge_order"):
        get_requirement_builder("test_unknown")


def test_a_kind_whose_builder_fails_to_import_is_listed_and_refused(
    install_distribution,
):
    install_distribution(
        "broken",
        {"mace.batch_requirements": ["test_broken = no_such_module:X"]},
    )
    listed = {found.kind: found for found in available_requirement_builders()}
    assert not listed["test_broken"].loaded
    with pytest.raises(RequirementBuilderNotAvailableError, match="no_such_module"):
        get_requirement_builder("test_broken")


def test_a_kind_registered_under_another_name_is_refused(install_distribution):
    install_distribution(
        "other",
        {"mace.batch_requirements": [f"other = {__name__}:PAIRS"]},
    )
    with pytest.raises(RequirementBuilderNotAvailableError, match="kind 'test_pairs'"):
        get_requirement_builder("other")


def test_a_kind_registered_twice_is_refused(install_distribution):
    for directory, target in (("a", f"{__name__}:PAIRS"), ("b", "elsewhere:PAIRS")):
        install_distribution(
            directory,
            {"mace.batch_requirements": [f"test_pairs = {target}"]},
        )
    with pytest.raises(DuplicateRequirementBuilderError, match="test_pairs"):
        get_requirement_builder("test_pairs")


def test_a_layout_without_requirements_imports_no_builder():
    code = textwrap.dedent(
        """
        import sys
        import numpy as np
        from mace_core.batch import build_requirements
        from mace_core.data import Configuration
        from mace_core.graph import collate, graph_layout, graph_sample
        layout = graph_layout([1], cutoff=2.0)
        config = Configuration(atomic_numbers=np.array([1]), positions=np.zeros((1, 3)))
        graph, info = collate([graph_sample(config, None, layout)[0]], layout)
        assert build_requirements(graph, info, layout.requirements) == graph
        print(sorted(m for m in sys.modules if m.startswith("mace_core.edges")))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "mace_core.edges.builder" not in result.stdout


@pytest.mark.parametrize(
    ("kind", "target", "reason"),
    [
        ("test_pairs", "NOT_A_BUILDER", "not a RequirementBuilder"),
        ("test_pairs", "MISNAMED", "kind 'edge_order'"),
        ("test_pairs", "NOT_A_REQUIREMENT", "is not a BatchRequirement subclass"),
        ("test_tabled", "TABLED", "Tabled.table"),
    ],
)
def test_a_malformed_registration_is_listed_and_refused(
    kind, target, reason, install_distribution
):
    install_distribution(
        "malformed",
        {"mace.batch_requirements": [f"{kind} = {__name__}:{target}"]},
    )
    listed = {found.kind: found for found in available_requirement_builders()}
    assert not listed[kind].loaded and reason in listed[kind].reason
    with pytest.raises(RequirementBuilderNotAvailableError, match=reason):
        get_requirement_builder(kind)


def test_a_framework_nothing_registers_for_is_refused():
    with pytest.raises(ValueError, match="'trch' is not a framework"):
        get_framework_builder("edge_order", "trch")


def test_a_framework_builder_that_is_not_a_function_is_refused(install_distribution):
    install_distribution(
        "framework",
        {"mace.batch_requirements.torch": [f"test_pairs = {__name__}:NOT_A_BUILDER"]},
    )
    assert get_framework_builder("edge_order_elsewhere", "torch") is None
    with pytest.raises(RequirementBuilderNotAvailableError, match="not a function"):
        get_framework_builder("test_pairs", "torch")


# --- validation in graph_sample -------------------------------------------------------


def test_a_structure_the_requirement_refuses_raises_from_graph_sample(registered):
    del registered
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Pairs(max_atoms=3)])
    graph_sample(_structure(3), None, layout)
    with pytest.raises(BatchRequirementError) as raised:
        graph_sample(_structure(4), None, layout, source="file.xyz:7")
    assert "file.xyz:7" in str(raised.value)
    assert "Raise max_atoms" in str(raised.value)


# --- the host view --------------------------------------------------------------------


def test_a_host_view_without_info_or_padding_is_refused():
    graph = {"ptr": np.array([0, 2])}
    with pytest.raises(BatchRequirementError, match="GraphInfo"):
        batch_host_view(graph, None, Pairs())  # ty: ignore[invalid-argument-type]
    with pytest.raises(BatchRequirementError, match="pad_batch"):
        batch_host_view(graph, GraphInfo(1, 2, 0, (2,)), Pairs())
    view = batch_host_view(
        graph, GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding())), Pairs()
    )
    assert "ptr" in view and "cell" not in view
    assert list(view) == ["ptr"]
    with pytest.raises(BatchRequirementError, match="reads 'cell'"):
        view["cell"]


def test_a_host_view_names_the_requirement_reading_a_missing_key():
    info = GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding()))
    with pytest.raises(BatchRequirementError, match=r"Pairs\(.*\) reads \['ptr'\]"):
        batch_host_view({}, info, Pairs())


def test_a_builder_writing_into_its_view_leaves_the_batch_as_it_was():
    graph = {"ptr": np.array([0, 2])}
    info = GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding()))
    batch_host_view(graph, info, Pairs())["ptr"][0] = 7
    assert graph["ptr"].tolist() == [0, 2]


# --- building on a padded batch -------------------------------------------------------


def _layout():
    return graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Pairs()])


STRUCTURES = [_structure(3, 0), _structure(2, 1, periodic=True), _structure(1, 2)]
#: 3 * 2 + 2 * 1 + 0 ordered pairs.
REAL_PAIRS = 8


def test_unpadded_requirements_take_their_real_sizes(registered):
    del registered
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, NoPadding())
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
    assert built["pairs_index"].shape == (2, REAL_PAIRS)
    check_layout(built, layout, info)
    assert graph.keys() < built.keys()


def test_a_fixed_budget_pads_an_own_dimension_on_the_padding_structure(registered):
    del registered
    layout = _layout()
    policy = FixedPadding(
        nodes_budget=10,
        edges_budget=40,
        graphs_budget=5,
        extra_budgets={"pairs:count": 12},
    )
    graph, info = _padded(STRUCTURES, layout, policy)
    assert info.num_nodes - info.padding.n_real_nodes > 1, "several padding atoms"
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
    check_layout(built, layout, info)
    index, structure = built["pairs_index"], built["pairs_structure"]
    assert index.shape == (2, 12)
    padding = slice(REAL_PAIRS, None)
    assert np.all(index[0, padding] == index[1, padding])
    assert np.all(index[:, padding] == info.num_nodes - 1)
    assert np.all(structure[padding] == info.num_graphs - 1)
    unpadded, unpadded_info = _padded(STRUCTURES, layout, NoPadding())
    real = build_requirements(
        unpadded,
        unpadded_info,
        layout.requirements,
    )
    assert np.array_equal(index[:, :REAL_PAIRS], real["pairs_index"])


def test_an_own_dimension_never_goes_below_its_floor(registered):
    del registered
    layout = _layout()
    lone = [_structure(1, 3)]
    for policy in (
        AutoPadding(edge_multiple=1),
        FixedPadding(
            nodes_budget=2,
            edges_budget=0,
            graphs_budget=1,
            extra_budgets={"pairs:count": 2},
        ),
    ):
        graph, info = _padded(lone, layout, policy)
        built = build_requirements(
            graph,
            info,
            layout.requirements,
        )
        assert built["pairs_index"].shape == (2, 2), policy
        assert np.all(built["pairs_index"] == info.num_nodes - 1)
    graph, info = _padded(lone, layout, NoPadding())
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
    assert built["pairs_index"].shape == (2, 0)


def test_an_own_dimension_over_its_fixed_budget_raises_naming_it():
    policy = FixedPadding(
        nodes_budget=10,
        edges_budget=0,
        graphs_budget=4,
        extra_budgets={"pairs:count": 4},
        on_overflow="error",
    )
    assert _requirement_budgets(Pairs(), {"pairs:count": 4}, _padded_under(policy)) == {
        "pairs:count": 4
    }
    with pytest.raises(PaddingOverflowError, match="'pairs:count'"):
        _requirement_budgets(Pairs(), {"pairs:count": 5}, _padded_under(policy))
    grow = policy.model_copy(update={"on_overflow": "grow"})
    assert _requirement_budgets(Pairs(), {"pairs:count": 5}, _padded_under(grow)) == {
        "pairs:count": 5
    }


def _padded_under(policy):
    return PaddingInfo(1, 0, 1, policy)


def test_an_automatic_own_dimension_follows_the_edge_rule():
    policy = AutoPadding(edge_multiple=8, headroom=1.5)
    padding = _padded_under(policy)
    assert _requirement_budgets(Pairs(), {"pairs:count": 5}, padding) == {
        "pairs:count": 8
    }
    assert _requirement_budgets(Pairs(), {"pairs:count": 0}, padding) == {
        "pairs:count": 2
    }
    unpadded = _padded_under(NoPadding())
    assert _requirement_budgets(Pairs(), {"pairs:count": 5}, unpadded) is None


def test_with_own_dimensions_real_nodes_at_the_node_budget_are_over_budget():
    policy = FixedPadding(
        nodes_budget=6, edges_budget=0, graphs_budget=4, on_overflow="error"
    )
    plain = padding_budget(policy, n_nodes=6, n_edges=0, n_graphs=3)
    assert plain is not None and plain.nodes == 6
    with pytest.raises(PaddingOverflowError, match="nodes"):
        padding_budget(
            policy, n_nodes=6, n_edges=0, n_graphs=3, reserve_padding_atom=True
        )
    auto = padding_budget(
        AutoPadding(), n_nodes=6, n_edges=0, n_graphs=3, reserve_padding_atom=True
    )
    assert auto is not None and (auto.nodes, auto.graphs) == (7, 4)


def test_a_builder_returning_other_fields_than_declared_is_refused(
    registered, monkeypatch
):
    del registered
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, NoPadding())

    def partial(requirement, view, budgets):
        return {"pairs_index": _build_pairs(requirement, view, budgets)["pairs_index"]}

    broken = dataclasses.replace(PAIRS, build=partial)
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "test_pairs"),
        broken,
    )
    with pytest.raises(BatchRequirementError, match="come all together"):
        build_requirements(
            graph,
            info,
            layout.requirements,
        )


def test_a_builder_writing_the_wrong_shape_or_a_stray_permutation_is_refused():
    info = GraphInfo(1, 3, 0, (3,), PaddingInfo(3, 0, 1, NoPadding()))
    good = {
        "pairs_index": np.zeros((2, 6), dtype=np.int64),
        "pairs_structure": np.zeros(6, dtype=np.int64),
    }
    _checked_build(Pairs(), good, info, {"pairs:count": 6}, NUMPY_BATCH)
    with pytest.raises(BatchRequirementError, match=r"which is \[2, 5\]"):
        _checked_build(Pairs(), good, info, {"pairs:count": 5}, NUMPY_BATCH)
    flat = {**good, "pairs_index": np.zeros(12, dtype=np.int64)}
    with pytest.raises(BatchRequirementError, match="'pairs_index' with shape"):
        _checked_build(Pairs(), flat, info, {"pairs:count": 6}, NUMPY_BATCH)
    with pytest.raises(BatchRequirementError, match="does not permute"):
        _checked_build(
            Pairs(), {**good, "edge_permutation": np.arange(2)}, info, {}, NUMPY_BATCH
        )
    fractional = {**good, "pairs_structure": np.full(6, 0.7)}
    with pytest.raises(BatchRequirementError, match="declared int64"):
        _checked_build(Pairs(), fractional, info, {"pairs:count": 6}, NUMPY_BATCH)


#: What ``_measure_as_reported`` returns, set per test.
REPORTED: dict[str, object] = {}


def _measure_as_reported(requirement, view):
    del requirement, view
    return REPORTED["measured"]


#: The entry point ``test_pairs`` names in the measure tests.
MISMEASURED = RequirementBuilder(
    Pairs, _build_pairs, _measure_as_reported, _validate_pairs, _check_pairs
)


@pytest.mark.parametrize("policy", [NoPadding(), AutoPadding()], ids=["none", "auto"])
@pytest.mark.parametrize(
    ("measured", "message"),
    [
        ({}, "declares the own dimensions"),
        ({"pairs:count": 3, "pairs:other": 1}, "declares the own dimensions"),
        ([3], "declares the own dimensions"),
        ({"pairs:count": -1}, "non-negative integer"),
        ({"pairs:count": 2.0}, "non-negative integer"),
        ({"pairs:count": True}, "non-negative integer"),
    ],
)
def test_a_measure_that_misreports_the_own_dimensions_is_refused(
    monkeypatch, policy, measured, message, install_distribution
):
    install_distribution(
        "mismeasured",
        {"mace.batch_requirements": [f"test_pairs = {__name__}:MISMEASURED"]},
    )
    monkeypatch.setitem(REPORTED, "measured", measured)
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, policy)
    with pytest.raises(BatchRequirementError, match=message):
        build_requirements(
            graph,
            info,
            layout.requirements,
        )


# --- budgets checked before padding ---------------------------------------------------


def test_a_fixed_policy_budgets_exactly_the_layouts_own_dimensions():
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Pairs()])
    fixed = FixedPadding(nodes_budget=8, edges_budget=0, graphs_budget=2)
    check_padding_policy(
        fixed.model_copy(update={"extra_budgets": {"pairs:count": 4}}), layout
    )
    check_padding_policy(AutoPadding(), layout)
    with pytest.raises(ValueError, match=r"leaves out \['pairs:count'\]"):
        check_padding_policy(fixed, layout)
    with pytest.raises(ValueError, match=r"budgets \['typo:count'\]"):
        check_padding_policy(
            fixed.model_copy(update={"extra_budgets": {"typo:count": 4}}),
            graph_layout(ELEMENTS, cutoff=CUTOFF),
        )
    with pytest.raises(ValueError, match="'pairs:count' at 1, below its floor of 2"):
        check_padding_policy(
            fixed.model_copy(update={"extra_budgets": {"pairs:count": 1}}), layout
        )


@dataclasses.dataclass(frozen=True)
class ChargeLimit(BatchRequirement):
    """Refuses a structure whose total charge is over ``limit``, through the
    per-structure input it reads."""

    kind: ClassVar[str] = "test_charge_limit"
    field_prefix: ClassVar[str] = "charge_limit"

    limit: float = 1.0

    def batch_fields(self):
        return {}

    def reads(self):
        return frozenset({"total_charge"})


def _validate_charge(requirement, structure):
    if float(structure.inputs["total_charge"]) > requirement.limit:
        raise BatchRequirementError("total_charge is over the limit")


CHARGE_LIMIT = RequirementBuilder(
    ChargeLimit,
    lambda *args: {},
    lambda *args: {},
    _validate_charge,
    lambda *args: None,
)


def test_a_requirement_reads_a_declared_per_structure_input(monkeypatch):
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "test_charge_limit"),
        CHARGE_LIMIT,
    )
    charge = InputSpec(name="total_charge", irreps="0e", per_atom=False, units="e")
    layout = graph_layout(
        ELEMENTS, cutoff=CUTOFF, inputs=[charge], requirements=[ChargeLimit()]
    )
    structure = dataclasses.replace(_structure(2), properties={"total_charge": 0.5})
    graph_sample(structure, None, layout)
    charged = dataclasses.replace(structure, properties={"total_charge": 2.0})
    with pytest.raises(BatchRequirementError, match="over the limit"):
        graph_sample(charged, None, layout)
    with pytest.raises(ValueError, match="reads \\['total_charge'\\]"):
        graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[ChargeLimit()])
