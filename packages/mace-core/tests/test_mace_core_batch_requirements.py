"""Batch requirements: data, collection, the registry and the numpy build.

The kind exercised here, ``test_atom_counts``, is registered through an entry
point that names its class in this module, so it is found the way a
third-party kind is. It counts the atoms of each real structure, per node and
per structure, and refuses a structure of more than ``max_atoms`` atoms.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import pickle
import subprocess
import sys
import textwrap
from typing import Literal, get_args

import numpy as np
import pytest
from mace_core.batch import (
    NUMPY_BATCH,
    BatchRequirement,
    BatchRequirementError,
    DuplicateRequirementKindError,
    RequirementKindNotAvailableError,
    available_requirement_kinds,
    batch_host_view,
    build_requirements,
    collect_requirements,
    get_framework_builder,
    get_requirement_type,
    requirement_from_record,
    requirement_record,
)
from mace_core.batch.build import _checked_build
from mace_core.config import BaseConfig
from mace_core.data import Configuration
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    GraphInfo,
    GraphLayout,
    NoPadding,
    PaddingInfo,
    check_layout,
    graph_layout,
    graph_sample,
    requirement_registry,
)
from mace_core.graph.schema import DimensionName, FieldSpec
from mace_core.neighbors import AllPairsBackend
from mace_core.observables import InputSpec
from mace_core_batches import padded_batch
from pydantic import ValidationError

ELEMENTS = (1, 8)
CUTOFF = 2.0


class AtomCounts(BatchRequirement):
    """The atoms of each real structure, on its nodes and on the structure, 0
    on padding; at most ``max_atoms`` per structure."""

    kind = "test_atom_counts"
    field_prefix = "atom_counts"

    max_atoms: int = 8

    def batch_fields(self):
        return {
            "atom_counts_node": FieldSpec(shape=("n_nodes",), dtype="int64"),
            "atom_counts_graph": FieldSpec(shape=("n_graphs",), dtype="int64"),
        }

    def reads(self):
        return frozenset({"ptr"})

    def build(self, view):
        sizes = np.diff(view["ptr"])
        counts = sizes.copy()
        counts[view.info.padding.n_real_graphs :] = 0
        return {
            "atom_counts_node": np.repeat(counts, sizes),
            "atom_counts_graph": counts,
        }

    def check_fields(self, graph, info):
        del graph, info

    def validate_structure(self, structure):
        if structure.n_atoms > self.max_atoms:
            raise BatchRequirementError(
                f"{structure.n_atoms} atoms, over max_atoms. Raise max_atoms."
            )


class Elsewhere(BatchRequirement):
    """A kind whose class is registered under another name."""

    kind = "test_elsewhere"
    field_prefix = "elsewhere"

    def batch_fields(self):
        return {}


#: Not a class at all.
NOT_A_CLASS = 42


@pytest.fixture(autouse=True)
def _fresh_registry(fresh_requirement_registry):
    """Each test resolves kinds against its own entry points."""


@pytest.fixture(name="registered")
def fixture_registered(install_distribution):
    install_distribution(
        "atom-counts",
        {"mace.batch_requirements": [f"test_atom_counts = {__name__}:AtomCounts"]},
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
    requirement = AtomCounts(max_atoms=5)
    assert pickle.loads(pickle.dumps(requirement)) == requirement


@pytest.mark.parametrize("value", [np.int64(3), 2.5, "8", True, None, print])
def test_a_requirement_with_a_value_that_is_not_its_type_is_refused(value):
    with pytest.raises(ValidationError, match="max_atoms"):
        AtomCounts(max_atoms=value)


class Nested(BatchRequirement):
    """A requirement holding every plain type, and other requirements."""

    kind = "test_nested"
    field_prefix = "nested"

    child: AtomCounts = AtomCounts()
    scales: tuple[float, ...] = ()
    names: tuple[str, ...] = ()
    side: Literal["receiver", "sender"] = "receiver"
    pair: tuple[int, str] = (0, "")
    children: tuple[AtomCounts, ...] = ()

    def batch_fields(self):
        return {}


class LargerAtomCounts(AtomCounts):
    """A subclass of a declared parameter type."""

    extra: int = 1


def test_a_requirement_nesting_plain_values_and_requirements_is_accepted():
    Nested(
        child=AtomCounts(max_atoms=3),
        scales=(1.5, 2.0),
        names=("x", "y"),
        side="sender",
        children=(AtomCounts(),),
    )


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"scales": (1.5, [1])}, "scales.1"),
        ({"scales": [1.5]}, "valid tuple"),
        ({"scales": (1.5, float("nan"))}, r"Nested.scales\[1\] holds NaN"),
        ({"names": "x"}, "valid tuple"),
        ({"side": "recevier"}, "side"),
        ({"child": "AtomCounts(3)"}, "child"),
    ],
)
def test_a_value_that_is_not_its_declared_type_is_refused(parameters, message):
    with pytest.raises(ValidationError, match=message):
        Nested(**parameters)


@pytest.mark.parametrize(
    ("parameters", "where"),
    [
        ({"child": LargerAtomCounts()}, "Nested.child"),
        ({"children": (AtomCounts(), LargerAtomCounts())}, r"Nested.children\[1\]"),
    ],
)
def test_a_nested_requirement_of_a_subclass_of_its_declared_type_is_refused(
    parameters, where
):
    """A subclass would be recorded without its own parameters' kind and read
    back as the declared class, so it is refused where it is given."""
    with pytest.raises(ValidationError, match=rf"{where} is of class LargerAtomCounts"):
        Nested(**parameters)


def test_a_number_is_held_as_its_declared_type():
    """An int or a numpy float given for a float is held as a Python float, so
    equal requirements are one and the record is the same before and after a
    round trip."""
    nested = Nested(scales=(1, np.float32(1.5)))  # ty: ignore[invalid-argument-type]
    assert nested.scales == (1.0, 1.5)
    assert all(type(scale) is float for scale in nested.scales)
    assert nested == Nested(scales=(1.0, 1.5))


def test_negative_zero_is_held_as_zero_so_collection_does_not_depend_on_order():
    first = collect_requirements([Nested(scales=(-0.0,)), Nested(scales=(0.0,))])
    second = collect_requirements([Nested(scales=(0.0,)), Nested(scales=(-0.0,))])
    assert [requirement_record(r) for r in first] == [
        requirement_record(r) for r in second
    ]
    assert str(requirement_record(first[0])["scales"][0]) == "0.0"


class _Mode(enum.Enum):
    ONE = 1


@pytest.mark.parametrize(
    ("hint", "message"),
    [
        (tuple, "typed tuple"),
        (dict[str, int], "plain values only"),
        (BatchRequirement, "plain values only"),
        (Literal[_Mode.ONE], "plain values only"),
        (Literal[b"bytes"], "plain values only"),
        (Literal[None], "plain values only"),
        (frozenset[str], r"typed frozenset\[str\]"),
    ],
)
def test_a_parameter_a_record_cannot_carry_is_refused_when_the_class_is_defined(
    hint, message
):
    """A requirement pickles by reference to its class and is recorded with
    the layout, so a parameter type that would break either is refused before
    any instance exists. The class is made at run time, since this module's
    annotations are strings."""
    with pytest.raises(TypeError, match=message):
        type(
            "Loose",
            (BatchRequirement,),
            {
                "__module__": __name__,
                "__annotations__": {"value": hint},
                "kind": "test_loose",
                "field_prefix": "loose",
            },
        )


@pytest.mark.parametrize("name", ["kind", "field_prefix"])
def test_a_name_that_is_not_an_identifier_is_refused_when_the_class_is_defined(name):
    names = {"kind": "test_named", "field_prefix": "named", name: "not-ident"}
    with pytest.raises(TypeError, match=f"{name} is 'not-ident'"):
        type("Named", (BatchRequirement,), {"__module__": __name__, **names})


def test_a_parameter_typed_with_a_requirement_defined_later_is_accepted(
    tmp_path, monkeypatch
):
    (tmp_path / "later_requirements.py").write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import enum

            from mace_core.batch import BatchRequirement

            class Outer(BatchRequirement):
                kind = "test_outer"
                field_prefix = "outer"
                inner: Later

            class Later(BatchRequirement):
                kind = "test_later"
                field_prefix = "later"
                width: int = 2

            class Unplain(BatchRequirement):
                kind = "test_unplain"
                field_prefix = "unplain"
                mode: Mode

            class Mode(enum.Enum):
                A = "a"
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module("later_requirements")
        assert module.Outer(inner=module.Later()).inner == module.Later(width=2)
        with pytest.raises(TypeError, match=r"Unplain\.mode is typed"):
            module.Unplain(mode=module.Mode.A)
    finally:
        sys.modules.pop("later_requirements", None)


def test_a_record_reads_back_through_the_registered_kind(registered):
    del registered
    requirement = AtomCounts(max_atoms=5)
    record = requirement_record(requirement)
    assert record == {"kind": "test_atom_counts", "max_atoms": 5}
    assert requirement_from_record(record) == requirement
    with pytest.raises(BatchRequirementError, match=r"(?s)does not match.*max_atom"):
        requirement_from_record({"kind": "test_atom_counts", "max_atom": 5})
    with pytest.raises(BatchRequirementError, match="has no 'kind'"):
        requirement_from_record({"max_atoms": 5})


def test_a_layout_copied_with_other_requirements_describes_them(registered):
    del registered
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF)
    copied = layout.model_copy(update={"requirements": (AtomCounts(max_atoms=4),)})
    assert set(copied.requirement_fields()) == {"atom_counts_node", "atom_counts_graph"}


def test_the_layout_records_its_requirements_in_the_resolved_config(registered):
    """A layout's requirements reach ``config.resolved`` as kind and fields, and
    the record loads back to equal requirements."""
    del registered

    class RunConfig(BaseConfig):
        layout: GraphLayout

    layout = graph_layout(
        ELEMENTS,
        cutoff=CUTOFF,
        requirements=[AtomCounts(max_atoms=4), AtomCounts(max_atoms=4)],
    )
    config = RunConfig(layout=layout)
    resolved = config.to_resolved_dict()
    assert resolved["layout"]["requirements"] == [
        {"kind": "test_atom_counts", "max_atoms": 4}
    ]
    assert RunConfig.from_dict(resolved).layout == layout


class Unregistered(BatchRequirement):
    """A kind no entry point registers."""

    kind = "test_unregistered"
    field_prefix = "unregistered"

    def batch_fields(self):
        return {}


class Impostor(BatchRequirement):
    """A class that reuses the registered kind ``test_atom_counts``."""

    kind = "test_atom_counts"
    field_prefix = "atom_counts"

    max_atoms: int = 8

    def batch_fields(self):
        return {}


@pytest.mark.parametrize(
    ("requirement", "message"),
    [
        (Unregistered(), "no class is registered for the requirement kind"),
        (
            LargerAtomCounts(),
            "LargerAtomCounts, and the kind 'test_atom_counts' is registered as",
        ),
        (Impostor(), "Impostor, and the kind 'test_atom_counts' is registered as"),
    ],
)
def test_a_layout_refuses_a_requirement_its_record_would_not_read_back_as(
    registered, requirement, message
):
    """The layout would write the record and then fail, or read back another
    class, when ``config.resolved`` is loaded."""
    del registered
    with pytest.raises(ValidationError, match=message):
        graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[requirement])


@pytest.fixture(name="nested_registered")
def fixture_nested_registered(install_distribution):
    install_distribution(
        "nested",
        {
            "mace.batch_requirements": [
                f"test_atom_counts = {__name__}:AtomCounts",
                f"test_nested = {__name__}:Nested",
            ]
        },
    )


def test_a_nested_record_reads_back_through_its_declared_type(nested_registered):
    del nested_registered
    nested = Nested(
        child=AtomCounts(max_atoms=3), scales=(1.5,), names=("x",), side="sender"
    )
    record = requirement_record(nested)
    assert record["child"] == {"max_atoms": 3}
    assert requirement_from_record(record) == nested
    with pytest.raises(BatchRequirementError, match=r"(?s)does not match.*child.kind"):
        requirement_from_record(
            {**record, "child": {"kind": "test_atom_counts", "max_atoms": 3}}
        )


def test_a_record_leaving_out_a_defaulted_parameter_reads_back(nested_registered):
    """A parameter the record leaves out takes its default, at the top and in
    a nested record."""
    del nested_registered
    record = requirement_record(Nested(child=AtomCounts(max_atoms=3), scales=(1.5,)))
    del record["names"], record["child"]["max_atoms"]
    assert requirement_from_record(record) == Nested(scales=(1.5,))


@pytest.mark.parametrize("value", ["5", True, 5.0, [5], "five"])
def test_a_record_value_is_checked_as_strictly_as_on_construction(registered, value):
    del registered
    with pytest.raises(BatchRequirementError, match=r"does not match|not JSON data"):
        requirement_from_record({"kind": "test_atom_counts", "max_atoms": value})


@pytest.mark.parametrize("kind", [["test_atom_counts"], 3, None])
def test_a_record_whose_kind_is_not_a_string_is_refused(kind):
    with pytest.raises(BatchRequirementError, match="a kind is a string"):
        requirement_from_record({"kind": kind})


def test_a_record_that_is_not_json_data_is_refused(registered):
    del registered
    with pytest.raises(BatchRequirementError, match="not JSON data"):
        requirement_from_record({"kind": "test_atom_counts", "max_atoms": {5}})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pair", [1, "a", 3], "pair"),
        ("pair", [1], "pair"),
        ("scales", "1.5", "scales"),
        ("scales", ["1.5"], "scales"),
        ("scales", [float("nan")], "holds NaN"),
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
    record = requirement_record(
        Nested(child=AtomCounts(max_atoms=3), scales=(1.5,), names=("x",))
    )
    with pytest.raises(BatchRequirementError, match=message):
        requirement_from_record({**record, field: value})


def test_a_record_reads_floats_back_as_floats_and_keeps_infinity(nested_registered):
    del nested_registered
    record = requirement_record(
        Nested(child=AtomCounts(max_atoms=3), scales=(1.0, float("inf")))
    )
    read = requirement_from_record({**record, "scales": [1, float("inf")]})
    assert isinstance(read, Nested)
    assert read.scales == (1.0, float("inf"))
    assert all(type(scale) is float for scale in read.scales)


# --- collection -----------------------------------------------------------------------


def test_equal_requirements_from_two_consumers_are_collected_once(registered):
    del registered
    four = AtomCounts(max_atoms=4)
    assert collect_requirements([four, AtomCounts(max_atoms=4), four]) == (four,)
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[four, four])
    assert layout.requirements == (four,)


def test_two_requirements_declaring_one_field_raise_naming_both():
    with pytest.raises(BatchRequirementError) as raised:
        collect_requirements([AtomCounts(max_atoms=4), AtomCounts(max_atoms=5)])
    assert "AtomCounts(max_atoms=4)" in str(raised.value)
    assert "AtomCounts(max_atoms=5)" in str(raised.value)


class Misnamed(BatchRequirement):
    """A requirement declaring its one field under whatever name it is given."""

    kind = "test_misnamed"
    field_prefix = "edge"

    name: str = "edge_extra"

    def batch_fields(self):
        return {self.name: FieldSpec(shape=("n_nodes",), dtype="int64")}


@pytest.mark.parametrize(
    ("requirement", "message"),
    [
        (Misnamed(name="edge_index"), "'edge_index', which is a key of the graph"),
        (Misnamed(name="spin"), "named 'edge_<name>'"),
    ],
)
def test_a_malformed_declaration_is_refused_by_name(requirement, message):
    with pytest.raises(BatchRequirementError, match=message):
        collect_requirements([requirement])


class Shadow(BatchRequirement):
    """A second kind with the field prefix of ``test_atom_counts``."""

    kind = "test_shadow"
    field_prefix = "atom_counts"

    def batch_fields(self):
        return {"atom_counts_shadow": FieldSpec(shape=("n_nodes",), dtype="int64")}


def test_two_kinds_sharing_a_prefix_are_refused():
    with pytest.raises(BatchRequirementError, match="share the field prefix"):
        collect_requirements([AtomCounts(), Shadow()])


class Peeking(BatchRequirement):
    """A requirement that reads positions."""

    kind = "test_peeking"
    field_prefix = "peek"

    def batch_fields(self):
        return {"peek_mark": FieldSpec(shape=("n_graphs",), dtype="int64")}

    def reads(self):
        return frozenset({"positions"})


def test_a_requirement_reading_positions_is_refused_by_the_layout():
    with pytest.raises(ValueError, match=r"reads \['positions'\]"):
        graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[Peeking()])


def test_collecting_something_that_is_not_a_requirement_is_refused():
    with pytest.raises(BatchRequirementError, match="is not a BatchRequirement"):
        collect_requirements([AtomCounts(), "atoms"])  # ty: ignore[invalid-argument-type]


class Optional(BatchRequirement):
    """A requirement declaring an optional field."""

    kind = "test_optional"
    field_prefix = "optional"

    def batch_fields(self):
        return {
            "optional_mark": FieldSpec(
                shape=("n_nodes",), dtype="int64", required=False
            )
        }


def test_an_optional_requirement_field_is_refused():
    with pytest.raises(BatchRequirementError, match="required FieldSpec"):
        collect_requirements([Optional()])


def test_one_requirement_given_for_a_list_of_them_is_refused():
    # A requirement without parameters would otherwise iterate to nothing.
    with pytest.raises(ValueError, match="list of batch requirements"):
        graph_layout(
            ELEMENTS,
            cutoff=CUTOFF,
            requirements=Unregistered(),  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(BatchRequirementError, match="not a collection"):
        collect_requirements(Unregistered())  # ty: ignore[invalid-argument-type]


def test_a_requirement_iterates_as_a_pydantic_model():
    assert dict(AtomCounts(max_atoms=5)) == {"max_atoms": 5}


def test_a_layout_refuses_requirements_that_are_not_a_list():
    with pytest.raises(ValueError, match="list of batch requirements"):
        GraphLayout.model_validate(
            {
                "atomic_numbers": ELEMENTS,
                "heads": ["Default"],
                "cutoff": CUTOFF,
                "requirements": AtomCounts(max_atoms=4),
            }
        )


# --- the registry ---------------------------------------------------------------------


def test_a_kind_registered_through_an_entry_point_is_found(registered):
    del registered
    kinds = {found.kind: found for found in available_requirement_kinds()}
    assert kinds["test_atom_counts"].loaded
    assert kinds["edge_order"].loaded
    assert get_requirement_type("test_atom_counts") is AtomCounts


def test_an_unregistered_kind_is_refused_naming_the_registered_ones(registered):
    del registered
    with pytest.raises(RequirementKindNotAvailableError, match="test_atom_counts"):
        get_requirement_type("test_unknown")


def test_a_kind_whose_class_fails_to_import_is_listed_and_refused(
    install_distribution,
):
    install_distribution(
        "broken",
        {"mace.batch_requirements": ["test_broken = no_such_module:X"]},
    )
    listed = {found.kind: found for found in available_requirement_kinds()}
    assert not listed["test_broken"].loaded
    with pytest.raises(RequirementKindNotAvailableError, match="no_such_module"):
        get_requirement_type("test_broken")


def test_a_kind_registered_twice_is_refused(install_distribution):
    for directory, target in (
        ("a", f"{__name__}:AtomCounts"),
        ("b", "elsewhere:AtomCounts"),
    ):
        install_distribution(
            directory,
            {"mace.batch_requirements": [f"test_atom_counts = {target}"]},
        )
    with pytest.raises(DuplicateRequirementKindError, match="test_atom_counts"):
        get_requirement_type("test_atom_counts")


def test_a_layout_without_requirements_imports_no_requirement_kind():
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
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("kind", "target", "reason"),
    [
        (
            "test_atom_counts",
            "NOT_A_CLASS",
            "42, which is not a BatchRequirement subclass",
        ),
        (
            "test_atom_counts",
            "BatchRequirement",
            "which is not a BatchRequirement subclass",
        ),
        ("test_atom_counts", "dataclasses", "which is not a BatchRequirement subclass"),
        (
            "test_atom_counts",
            "Elsewhere",
            "of kind 'test_elsewhere', not the registered",
        ),
        (
            "other",
            "AtomCounts",
            "of kind 'test_atom_counts', not the registered 'other'",
        ),
    ],
)
def test_a_malformed_registration_is_listed_and_refused(
    kind, target, reason, install_distribution
):
    install_distribution(
        "malformed",
        {"mace.batch_requirements": [f"{kind} = {__name__}:{target}"]},
    )
    listed = {found.kind: found for found in available_requirement_kinds()}
    assert not listed[kind].loaded and reason in listed[kind].reason
    with pytest.raises(RequirementKindNotAvailableError, match=reason):
        get_requirement_type(kind)


def test_a_framework_nothing_registers_for_is_refused():
    with pytest.raises(ValueError, match="'trch' is not a framework"):
        get_framework_builder("edge_order", "trch")


def test_a_framework_builder_that_is_not_a_function_is_refused(install_distribution):
    install_distribution(
        "framework",
        {
            "mace.batch_requirements.torch": [
                f"test_atom_counts = {__name__}:NOT_A_CLASS"
            ]
        },
    )
    assert get_framework_builder("edge_order_elsewhere", "torch") is None
    with pytest.raises(RequirementKindNotAvailableError, match="not a function"):
        get_framework_builder("test_atom_counts", "torch")


# --- validation in graph_sample -------------------------------------------------------


def test_a_structure_the_requirement_refuses_raises_from_graph_sample(registered):
    del registered
    layout = graph_layout(
        ELEMENTS, cutoff=CUTOFF, requirements=[AtomCounts(max_atoms=3)]
    )
    graph_sample(_structure(3), None, layout)
    with pytest.raises(BatchRequirementError) as raised:
        graph_sample(_structure(4), None, layout, source="file.xyz:7")
    assert "file.xyz:7" in str(raised.value)
    assert "Raise max_atoms" in str(raised.value)


# --- the host view --------------------------------------------------------------------


def test_a_host_view_without_info_or_padding_is_refused():
    graph = {"ptr": np.array([0, 2])}
    with pytest.raises(BatchRequirementError, match="GraphInfo"):
        batch_host_view(graph, None, AtomCounts())  # ty: ignore[invalid-argument-type]
    with pytest.raises(BatchRequirementError, match="pad_batch"):
        batch_host_view(graph, GraphInfo(1, 2, 0, (2,)), AtomCounts())
    view = batch_host_view(
        graph, GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding())), AtomCounts()
    )
    assert "ptr" in view and "cell" not in view
    assert list(view) == ["ptr"]
    with pytest.raises(BatchRequirementError, match="reads 'cell'"):
        view["cell"]


def test_a_host_view_names_the_requirement_reading_a_missing_key():
    info = GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding()))
    with pytest.raises(
        BatchRequirementError, match=r"AtomCounts\(.*\) reads \['ptr'\]"
    ):
        batch_host_view({}, info, AtomCounts())


def test_a_builder_writing_into_its_view_leaves_the_batch_as_it_was():
    graph = {"ptr": np.array([0, 2])}
    info = GraphInfo(1, 2, 0, (2,), PaddingInfo(2, 0, 1, NoPadding()))
    batch_host_view(graph, info, AtomCounts())["ptr"][0] = 7
    assert graph["ptr"].tolist() == [0, 2]


# --- building on a padded batch -------------------------------------------------------


def _layout():
    return graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[AtomCounts()])


STRUCTURES = [_structure(3, 0), _structure(2, 1, periodic=True), _structure(1, 2)]


@pytest.mark.parametrize(
    "policy",
    [
        NoPadding(),
        AutoPadding(),
        FixedPadding(nodes_budget=10, edges_budget=40, graphs_budget=5),
    ],
    ids=["none", "auto", "fixed"],
)
def test_requirement_fields_take_the_padded_sizes(registered, policy):
    del registered
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, policy)
    built = build_requirements(graph, info, layout.requirements)
    check_layout(built, layout, info)
    assert graph.keys() < built.keys()
    n_padding_nodes = info.num_nodes - 6
    n_padding_graphs = info.num_graphs - 3
    assert built["atom_counts_graph"].tolist() == [3, 2, 1] + [0] * n_padding_graphs
    assert (
        built["atom_counts_node"].tolist() == [3, 3, 3, 2, 2, 1] + [0] * n_padding_nodes
    )


class EdgeAtomCounts(AtomCounts):
    """Atom counts that also read the edges, so a framework with its edges on a
    device builds them there."""

    kind = "test_edge_atom_counts"

    def reads(self):
        return frozenset({"ptr", "edge_index"})


@pytest.fixture(name="framework", params=[True, False], ids=["host", "device"])
def fixture_framework(request, monkeypatch):
    """A framework with its edges on the host or on a device, and a builder for
    ``test_edge_atom_counts`` that marks what it built with -1."""

    def on_the_device(requirement, graph, info):
        del requirement, graph
        return {
            "atom_counts_node": np.full(info.num_nodes, -1),
            "atom_counts_graph": np.full(info.num_graphs, -1),
        }

    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements.torch", "test_edge_atom_counts"),
        on_the_device,
    )
    return dataclasses.replace(
        NUMPY_BATCH, name="torch", on_host=lambda edge_index: request.param
    )


def test_the_framework_builder_builds_only_what_is_off_the_host(registered, framework):
    del registered
    graph, info = _padded(STRUCTURES, _layout(), NoPadding())
    built = build_requirements(graph, info, [EdgeAtomCounts()], framework=framework)
    expected = [3, 2, 1] if framework.on_host(None) else [-1, -1, -1]
    assert built["atom_counts_graph"].tolist() == expected


def test_a_batch_that_was_not_padded_is_refused_wherever_it_is_built(
    registered, framework
):
    del registered
    graph, info = _padded(STRUCTURES, _layout(), NoPadding())
    unpadded = dataclasses.replace(info, padding=None)
    with pytest.raises(BatchRequirementError, match="pad_batch"):
        build_requirements(graph, unpadded, [EdgeAtomCounts()], framework=framework)


def test_a_builder_returning_other_fields_than_declared_is_refused(
    registered, monkeypatch
):
    del registered
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, NoPadding())

    build = AtomCounts.build

    def partial(self, view):
        return {"atom_counts_node": build(self, view)["atom_counts_node"]}

    monkeypatch.setattr(AtomCounts, "build", partial)
    with pytest.raises(BatchRequirementError, match="come all together"):
        build_requirements(
            graph,
            info,
            layout.requirements,
        )


def test_a_builder_writing_the_wrong_shape_or_dtype_is_refused():
    info = GraphInfo(1, 3, 0, (3,), PaddingInfo(3, 0, 1, NoPadding()))
    good = {
        "atom_counts_node": np.zeros(3, dtype=np.int64),
        "atom_counts_graph": np.zeros(1, dtype=np.int64),
    }
    _checked_build(AtomCounts(), good, info)
    for shape in ((4,), (3, 1)):
        other = {**good, "atom_counts_node": np.zeros(shape, dtype=np.int64)}
        with pytest.raises(BatchRequirementError, match=r"which is \[3\]"):
            _checked_build(AtomCounts(), other, info)
    fractional = {**good, "atom_counts_graph": np.full(1, 0.7)}
    with pytest.raises(BatchRequirementError, match="declared int64"):
        _checked_build(AtomCounts(), fractional, info)


class Sized(BatchRequirement):
    """One field over the dimension it is given."""

    kind = "test_sized"
    field_prefix = "sized"

    dimension: str

    def batch_fields(self):
        return {"sized_value": FieldSpec(shape=(self.dimension,), dtype="int64")}


def test_every_dimension_a_field_can_name_has_its_size_in_a_batch():
    """Each name ``FieldSpec`` accepts, on a batch of 2 structures, 3 nodes and
    4 edges."""
    sizes = {"n_nodes": 3, "n_edges": 4, "n_graphs": 2, "n_graphs_plus_one": 3}
    assert set(sizes) == set(get_args(DimensionName))
    info = GraphInfo(2, 3, 4, (1, 2), PaddingInfo(3, 4, 2, NoPadding()))
    for dimension, size in sizes.items():
        requirement = Sized(dimension=dimension)
        built = {"sized_value": np.zeros(size, dtype=np.int64)}
        assert _checked_build(requirement, built, info) == built
        with pytest.raises(BatchRequirementError, match="with shape"):
            _checked_build(requirement, {"sized_value": np.zeros(9)}, info)


def test_a_field_naming_a_dimension_no_batch_has_is_refused():
    with pytest.raises(ValidationError, match="n_pairs"):
        collect_requirements([Sized(dimension="n_pairs")])


def test_the_numpy_reference_holds_a_field_in_its_declared_dtype(
    registered, monkeypatch
):
    """A build may write an index as int32: the field still lands as the
    int64 the layout declares, as it does on a torch batch."""
    del registered
    layout = _layout()
    graph, info = _padded(STRUCTURES, layout, NoPadding())
    build = AtomCounts.build

    def narrow(self, view):
        built = build(self, view)
        return {name: value.astype(np.int32) for name, value in built.items()}

    monkeypatch.setattr(AtomCounts, "build", narrow)
    built = build_requirements(graph, info, layout.requirements)
    assert built["atom_counts_node"].dtype == np.int64
    check_layout(built, layout, info)


class ChargeLimit(BatchRequirement):
    """Refuses a structure whose total charge is over ``limit``, through the
    per-structure input it reads."""

    kind = "test_charge_limit"
    field_prefix = "charge_limit"

    limit: float = 1.0

    def batch_fields(self):
        return {}

    def reads(self):
        return frozenset({"total_charge"})

    def validate_structure(self, structure):
        if float(structure.inputs["total_charge"]) > self.limit:
            raise BatchRequirementError("total_charge is over the limit")


def test_a_requirement_reads_a_declared_per_structure_input(monkeypatch):
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "test_charge_limit"),
        ChargeLimit,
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
