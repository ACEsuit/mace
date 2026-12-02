"""Everything a model saves, collected from its modules and put back.

Which tensors are saved is :class:`~mace_core.kernels.protocol.CanonicalState`'s
rule. These two functions walk the module tree and are the one route between a
model and what is saved of it. A tensor no module returns is rebuilt when the
model is built and is registered with ``persistent=False``, so the state dict
holds what is saved and nothing else; a parameter or persistent buffer whose
own module does not implement :class:`CanonicalState` is refused rather than
dropped, even when a module above it does, since that module returns its own
tensors and not its children's.

The result is keyed by module path and then by tensor name. The path is the
model's own tree, the same under every backend because a backend builds each
op at the position the model gives it, and it is already what the weight seeds
are derived from. Renaming a module therefore changes the saved format. A
module may declare ``canonical_components()``, logical names mapped to its
child modules, and its children are then keyed by those names instead of their
attribute names; an empty name makes an implementation wrapper transparent. Each
module's tensors are in the canonical layout, so the state loads under any
backend. Turning it into files is the checkpoint's business, not this module's.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import cast

import torch
from mace_core.kernels.protocol import CanonicalState
from torch import Tensor, nn

__all__ = [
    "SavedParameters",
    "TrainableConstants",
    "canonical_modules",
    "canonical_state",
    "load_canonical_state",
    "require_member_state",
]


class TrainableConstants(nn.Module):
    """A module whose constants are learned when it is built trainable.

    Each constant is a parameter when trainable and otherwise a buffer the
    config rebuilds, so what the module saves is exactly its parameters: empty
    unless it is trainable. Radial bases, distance transforms and the ZBL term
    are built on it.
    """

    def register_constant(self, name: str, value: Tensor, trainable: bool) -> None:
        """Hold ``value`` as ``name``, learned when ``trainable``."""
        if trainable:
            self.register_parameter(name, nn.Parameter(value))
        else:
            self.register_buffer(name, value, persistent=False)

    def to_canonical(self) -> dict[str, Tensor]:
        """The trained constants; empty unless built trainable."""
        return {name: value.detach() for name, value in self.named_parameters()}

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        with torch.no_grad():
            for name, value in self.named_parameters():
                value.copy_(state[name])


class SavedParameters:
    """Mixed into a torch module whose saved state is its own parameters.

    For a plain layer, a linear map or a layer norm, used inside a module that
    computes with it: every parameter the layer holds is learned, so it saves
    exactly those, and the module around it saves nothing of its own.
    """

    def to_canonical(self) -> dict[str, Tensor]:
        """This module's own parameters, by name."""
        module = cast(nn.Module, self)
        return {
            name: value.detach()
            for name, value in module.named_parameters(recurse=False)
        }

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        module = cast(nn.Module, self)
        with torch.no_grad():
            for name, value in module.named_parameters(recurse=False):
                value.copy_(state[name])


def require_member_state(
    state: Mapping[str, Tensor], names: Iterable[str], config_key: str
) -> None:
    """A member accepts exactly its own canonical tensors, never a partial load."""
    expected = set(names)
    if set(state) != expected:
        raise ValueError(
            f"{config_key}: incompatible member state; expected {sorted(expected)}, "
            f"received {sorted(state)}. Load weights written for this member kind."
        )


def canonical_modules(model: nn.Module) -> dict[str, nn.Module]:
    """Resolve logical component names and reject ambiguous or omitted state.

    Plain containers and standalone operators use their registered names.
    Model/block boundaries explicitly bind stable roles to their current
    implementation. No lookup or traversal takes place during ``forward``.
    """
    modules: dict[str, nn.Module] = {}
    ancestors: set[int] = set()

    def recorded(module: nn.Module) -> bool:
        return any(
            callable(getattr(module, name, None))
            for name in ("to_canonical", "canonical_metadata")
        )

    def visit(module: nn.Module, identity: str) -> None:
        if id(module) in ancestors:
            raise ValueError(f"cycle in canonical components at {identity!r}")
        if identity in modules and modules[identity] is not module:
            previous = modules[identity]
            if id(previous) not in ancestors or recorded(previous):
                raise ValueError(f"duplicate canonical state identity {identity!r}")
        modules[identity] = module
        ancestors.add(id(module))
        declared = getattr(module, "canonical_components", None)
        children = (
            declared().items() if declared is not None else module.named_children()
        )
        for role, child in children:
            if child is None:
                continue
            if "::" in role or (role and (role.startswith(".") or role.endswith("."))):
                raise ValueError(f"invalid canonical component identity {role!r}")
            visit(child, ".".join(part for part in (identity, role) if part))
        ancestors.remove(id(module))

    visit(model, "")
    # A component's tensors or layout metadata cannot disappear because its
    # owner forgot to declare it. Derived buffers without a writer are excluded.
    expected = {id(module) for module in model.modules() if recorded(module)}
    found = {id(module) for module in modules.values() if recorded(module)}
    if expected != found:
        raise ValueError(
            "canonical components omit or invent operators with saved state or metadata"
        )
    return modules


#: Containers a module keeps its own tensors in. A tensor in one belongs to the
#: module that holds the container, as an attribute of it would.
_TENSOR_CONTAINERS = (nn.ParameterList, nn.ParameterDict)


def _holder(model: nn.Module, key: str) -> nn.Module:
    """The module whose tensor the state-dict entry ``key`` is.

    A tensor of a weight parametrization belongs to the module it
    parametrizes, which torch keeps it under as ``parametrizations``.
    """
    path = key.rpartition(".")[0]
    owner, found, _ = f".{path}.".partition(".parametrizations.")
    if found:
        path = owner.strip(".")
    while path and isinstance(model.get_submodule(path), _TENSOR_CONTAINERS):
        path = path.rpartition(".")[0]
    return model.get_submodule(path)


def _saving_modules(model: nn.Module) -> dict[str, CanonicalState]:
    """Every module that saves state, by path.

    Raises:
        ValueError: If a parameter or persistent buffer is held by a module
            that does not save state, which a checkpoint would lose.
    """
    modules: dict[str, CanonicalState] = {
        path: module
        for path, module in canonical_modules(model).items()
        if isinstance(module, CanonicalState)
    }
    unsaved = [
        key
        for key in model.state_dict()
        if not isinstance(_holder(model, key), CanonicalState)
    ]
    if unsaved:
        raise ValueError(
            f"{unsaved} are held by modules that do not implement CanonicalState, "
            f"so a checkpoint would lose them. Give the module that holds each "
            f"to_canonical and load_canonical, or register it with "
            f"persistent=False if the config rebuilds it."
        )
    return modules


def canonical_state(model: nn.Module) -> dict[str, dict[str, Tensor]]:
    """Every saved tensor of ``model``, by module path and then by name.

    A module with nothing to save in this configuration, such as a radial basis
    that is not trainable, is left out.

    Raises:
        ValueError: If the model holds a tensor no module would save.
    """
    state: dict[str, dict[str, Tensor]] = {}
    for path, module in _saving_modules(model).items():
        tensors = dict(module.to_canonical())
        if tensors:
            state[path] = tensors
    return state


def load_canonical_state(
    model: nn.Module, state: Mapping[str, Mapping[str, Tensor]]
) -> None:
    """Put a saved state back into a model built from the same config.

    Keys and shapes are checked, dtypes are not: each tensor is copied into
    the model's own, so a float32 state loads into a float64 model, and the
    reverse, converted.

    Raises:
        ValueError: If ``state`` lacks a tensor the model saves, holds one it
            does not or one of another shape, or names a module that saves
            nothing; nothing is loaded then. Also if a module refuses the
            values of its own state, which is checked as that module loads:
            the modules before it are loaded by then, and the model is to be
            discarded.
    """
    modules = _saving_modules(model)
    expected = canonical_state(model)
    problems = []
    for path in sorted(set(expected) | set(state)):
        label = path or "<root>"
        if path not in modules:
            problems.append(f"{label}: no module here saves state")
            continue
        wanted = expected.get(path, {})
        given = state.get(path, {})
        for name in sorted(set(wanted) - set(given)):
            problems.append(f"{label}: missing {name!r}")
        for name in sorted(set(given) - set(wanted)):
            problems.append(f"{label}: unexpected {name!r}")
        for name in sorted(set(wanted) & set(given)):
            if tuple(given[name].shape) != tuple(wanted[name].shape):
                problems.append(
                    f"{label}: {name!r} has shape {tuple(given[name].shape)}, "
                    f"the model's is {tuple(wanted[name].shape)}"
                )
    if problems:
        raise ValueError(
            "the saved state does not fit this model, which has to be built from "
            "the config it was saved with: " + "; ".join(problems) + "."
        )
    for path, tensors in state.items():
        if not tensors:
            continue
        try:
            modules[path].load_canonical(dict(tensors))
        except ValueError as error:
            raise ValueError(f"{path or '<root>'}: {error}") from None
