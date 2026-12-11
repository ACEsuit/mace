"""The typed object a model returns instead of a dictionary of tensors.

Every legacy model ``forward`` returns ``Dict[str, Optional[torch.Tensor]]``,
and between the eleven of them they emit 43 distinct string keys. Nothing
checks a key against anything, so each consumer keeps its own hand-written
list of the names it knows: the ase calculator classifies 22 of the 43 and
returns the other 21 with their padding rows still in them. This module
replaces the dictionary with a typed object whose core fields are named once.

Six fields are core and everything else goes through :attr:`MACEOutput.extras`.
That split is deliberate rather than a compromise: the electrostatic, magnetic
and dielectric families are large, model-specific and still moving, so pinning
them as attributes would mean a core type that changes shape every time a new
model lands. What classifies an entry of ``extras`` as per-atom or per-graph is
its :class:`~mace_core.observables.ObservableSpec`, not a second key list kept
somewhere else.

The class is generic over the tensor type. ``mace_core`` imports no framework,
so ``TensorT`` is bound to ``torch.Tensor`` in ``mace_torch``, to ``jax.Array``
in ``mace_jax``, and to ``numpy.ndarray`` in this package's own tests. The same
pattern carries the kernel Protocol, so it has to work with no framework
installed at all.

Units follow the project convention: eV, Å, and eV/Å for a force.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, fields
from typing import Generic, TypeVar

__all__ = [
    "CORE_FIELD_NAMES",
    "ENERGY",
    "FIELD_BY_OBSERVABLE",
    "INTERACTION_ENERGY",
    "OBSERVABLE_BY_FIELD",
    "RETIRED_NAMES",
    "MACEOutput",
    "OutputExtras",
    "TensorT",
]

#: The array type a framework binds. Deliberately unbound: a bound of, say,
#: "something with a .shape" would be a structural claim about torch and jax
#: that this package cannot check and does not need.
TensorT = TypeVar("TensorT")


def _check_extras_key(name: str) -> None:
    """Reject an ``extras`` key that a core field already owns, or a retired one.

    Writing ``extras["forces"]`` is otherwise silent: the value is stored,
    ``output.forces`` stays ``None``, and every consumer that reads the field
    sees nothing. A retired spelling such as ``node_energy`` is the same fault
    one rename away: the value sits beside the field holding the same quantity.
    """
    field_name = FIELD_BY_OBSERVABLE.get(name, name)
    if field_name in CORE_FIELD_NAMES:
        raise ValueError(
            f"{name!r} is stored in the core field {field_name!r} of MACEOutput "
            f"and cannot also be a key of `extras`: a consumer reading the "
            f"field would see nothing. Assign `output.{field_name}` instead."
        )
    if name in RETIRED_NAMES:
        raise ValueError(
            f"{name!r} is a spelling this type retired and cannot be a key of "
            f"`extras`: the value would sit beside the field holding the same "
            f"quantity. Assign the field instead ({name} -> "
            f"{RETIRED_NAMES[name]})."
        )


class OutputExtras(MutableMapping[str, TensorT], Generic[TensorT]):
    """The ``extras`` of a :class:`MACEOutput`: a dictionary that checks its keys.

    Every way of adding a key goes through :meth:`__setitem__`, including
    ``update`` and ``setdefault``, so a key a core field owns is refused when
    the derivative engine fills ``extras`` after the model call, not only when
    the output is constructed.
    """

    def __init__(self, values: Mapping[str, TensorT] | None = None) -> None:
        self._values: dict[str, TensorT] = {}
        if values is not None:
            self.update(values)

    def __getitem__(self, name: str) -> TensorT:
        return self._values[name]

    def __setitem__(self, name: str, value: TensorT) -> None:
        _check_extras_key(name)
        self._values[name] = value

    def __delitem__(self, name: str) -> None:
        del self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"OutputExtras({self._values!r})"


@dataclass
class MACEOutput(Generic[TensorT]):
    """What a model computed, in one typed object.

    A field left at ``None`` was not computed. That is different from an entry
    of ``extras`` that is missing: a core field is part of the type whether or
    not this model produces it, while ``extras`` carries only what was asked
    for.

    Attributes:
        total_energy: Total energy per graph, in eV. Shape ``(n_graphs,)``.
            The observable is named ``energy``; see :data:`FIELD_BY_OBSERVABLE`.
        node_energies: Per-atom energy, in eV, shape ``(n_atoms,)``. Whether
            the isolated-atom reference is included is the model's business
            and is stated by the model, not here.
        forces: ``-d(energy)/d(positions)``, in eV/Å, shape ``(n_atoms, 3)``.
        stress: ``+d(energy)/d(strain) / volume``, in eV/Å³, shape
            ``(n_graphs, 3, 3)``.
        virials: ``-d(energy)/d(strain)``, in eV, shape ``(n_graphs, 3, 3)``.
            Note the sign: this is the **negative** of the derivative the
            stress is built from, so ``stress * volume == -virials`` rather
            than ``+virials``. The two are easy to state as one quantity up to
            a volume, and they are not; the `virials` row of the observable
            inventory carries the measurement.
        dipole: Total dipole per graph, shape ``(n_graphs, 3)``.
        extras: Every other declared observable, keyed by its
            :class:`~mace_core.observables.ObservableSpec` name. Always an
            :class:`OutputExtras`: a mapping passed in, or assigned later, is
            copied into a new one, so a key a core field owns or a retired
            spelling is refused however it arrives.

    The object is mutable on purpose. Forces and stress are computed by a
    derivative engine *around* the model call rather than inside a module's
    forward, so something has to fill those fields in after the model returned,
    and a frozen object would mean copying the whole thing to do it.
    """

    total_energy: TensorT | None = None
    node_energies: TensorT | None = None
    forces: TensorT | None = None
    stress: TensorT | None = None
    virials: TensorT | None = None
    dipole: TensorT | None = None
    extras: MutableMapping[str, TensorT] = field(default_factory=OutputExtras)

    def __setattr__(self, name: str, value: object) -> None:
        # The dataclass constructor assigns through here too, so this one
        # conversion covers construction and a later `output.extras = {...}`.
        if name == "extras":
            value = OutputExtras(value)  # ty: ignore[invalid-argument-type]
        super().__setattr__(name, value)

    def get(self, name: str) -> TensorT | None:
        """The value stored under ``name``, or ``None`` if there is none.

        ``name`` is an observable name or a core field name. Without this, a
        consumer that iterates over declared observables has to branch on
        which of them happen to be core fields, and that branch is the
        hand-kept key list this class exists to remove.
        """
        field_name = FIELD_BY_OBSERVABLE.get(name, name)
        if field_name in CORE_FIELD_NAMES:
            return getattr(self, field_name)
        return self.extras.get(name)

    def set(self, name: str, value: TensorT) -> None:
        """Store ``value`` under an observable or core field name: the inverse
        of :meth:`get`. A name a core field owns fills that field, any other
        name an entry of ``extras``."""
        field_name = FIELD_BY_OBSERVABLE.get(name, name)
        if field_name in CORE_FIELD_NAMES:
            setattr(self, field_name, value)
        else:
            self.extras[name] = value

    def names(self) -> tuple[str, ...]:
        """Every **observable** name that carries a value, core fields first.

        A core field holding ``None`` was not computed and is left out, so this
        is what the model actually produced rather than what it could produce.

        The names are the ones a declaration uses, not the storage fields, so
        ``total_energy`` appears here as ``energy``. That is what makes
        ``set(catalogue.names()) & set(output.names())`` mean what it reads as:
        yielding the field name would put the two vocabularies one alias
        apart, and the intersection would drop the energy in silence while
        ``"energy" in output`` was `True`. Use :meth:`get` to
        reach a value, which accepts either spelling; ``getattr`` over these is
        the one thing they are not for.
        """
        present = [
            OBSERVABLE_BY_FIELD.get(name, name)
            for name in CORE_FIELD_NAMES
            if getattr(self, name) is not None
        ]
        present.extend(self.extras)
        return tuple(present)

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None


#: The six fields that are part of the type. Derived from the dataclass rather
#: than written out again, so the two cannot disagree. These are **storage**
#: names: `total_energy` appears here and `energy` does not. Correlating them
#: with a catalogue's observable names needs :data:`OBSERVABLE_BY_FIELD`, or
#: :meth:`MACEOutput.names`, which has already applied it.
CORE_FIELD_NAMES: tuple[str, ...] = tuple(
    f.name for f in fields(MACEOutput) if f.name != "extras"
)

#: A legacy spelling this type does not carry, and the field that replaced it.
#: These are **not** resolvable names: :meth:`MACEOutput.get` does not find a
#: field through them, because carrying both spellings is exactly what the
#: rename decided against. What they are is refused as ``extras`` keys, which
#: is the half a rename cannot enforce on its own: without this, `extras`
#: ``node_energy`` sits happily beside a filled ``node_energies`` field and the
#: two hold the same quantity, which is the case the shadowing guard above
#: exists to make impossible for the names it does know.
RETIRED_NAMES: dict[str, str] = {"node_energy": "node_energies"}

#: The observable whose readout the isolated-atom energies, the scale and
#: the shift are added to.
ENERGY = "energy"

#: The entry of ``extras`` the energy writes besides its two fields: the
#: total without the isolated-atom energies and the energy read out of the
#: node embedding.
INTERACTION_ENERGY = "interaction_energy"

#: The one place an observable's name and its storage field differ. The field
#: says "total" because the type also carries per-atom energies, while the
#: observable is named ``energy`` because that is the name
#: :data:`~mace_core.observables.DEFAULT_CATALOGUE` declares it under, with
#: ``forces`` and ``stress`` requested on it. Written down as one entry rather
#: than left to each consumer to remember.
FIELD_BY_OBSERVABLE: dict[str, str] = {ENERGY: "total_energy"}

#: The same map read the other way, for going from storage back to the name a
#: declaration uses. Inverted here rather than written out, so an entry added
#: to one direction cannot be missing from the other.
OBSERVABLE_BY_FIELD: dict[str, str] = {
    field: observable for observable, field in FIELD_BY_OBSERVABLE.items()
}
