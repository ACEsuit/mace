"""Reading and writing a model, without pickle and without a state dict.

A checkpoint is two files side by side: the tensors in safetensors, and a JSON
sidecar naming what they are. Both are the point.

**No pickle.** A legacy checkpoint is a pickled module, which is why the frozen
tree has to disable PyTorch's own safety flag to load one. Reading one means
executing whatever it contains, so a model file is code. Here the tensors are a
format a reader can validate and the sidecar is data, so a checkpoint from a
stranger is a file rather than a program.

**No state dict either.** A ``state_dict`` is a picture of one backend's module
tree: rename a submodule and it stops loading, swap the backend and it never
did. What is written instead is each operator's **canonical** form, which the
backend defines and every backend agrees on, so a model trained with one set of
kernels loads into another.

**The sidecar also carries the layout.** Tensors alone say how many weights
there are, never which path each one multiplies, and the path order of the
symmetric contraction is a free choice that two implementations can make
differently. So each operator that has one writes its own layout description
beside the tensors, and a load compares it against the model being loaded into.
A disagreement then names the paths it disagreed about instead of producing a
model that runs and means something else.

The sidecar's ``config`` is opaque here on purpose. What this module owns is
the format: the versioning, the tensor naming and the dispatch to each
operator's own loader. What the configuration means belongs to the schema that
defines it, and a format that also knew the schema would have to change
whenever the schema did.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import torch
from mace_core.metadata import ModelMetadata
from mace_core.weights import CHECKPOINT_FORMAT as FORMAT
from mace_core.weights import CHECKPOINT_VERSION as VERSION
from mace_core.weights.checkpoint import (
    CheckpointError,
    CheckpointManifest,
    read_checkpoint_manifest,
    validate_layout,
    validate_tensors,
)
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from mace_torch.kernels.canonical import (
    canonical_modules,
    canonical_state,
)
from mace_torch.kernels.canonical import (
    load_canonical_state as _load_canonical_state,
)

#: Keep the concrete module type when loading weights into an existing model.
Model = TypeVar("Model", bound=nn.Module)


__all__ = [
    "FORMAT",
    "VERSION",
    "CheckpointError",
    "canonical_metadata",
    "canonical_state",
    "check_layout",
    "load_canonical_state",
    "load_checkpoint",
    "read_canonical_state",
    "save_checkpoint",
    "write_model",
]

# Raw linear/skip weights, canonical layout and logical component paths are
# part of the initial format. The one earlier layout still read is the one the
# committed reference checkpoints were written in; see _earlier_layout_read.

#: Separates a module's path from the name its own canonical form gives a
#: tensor. A dot would be ambiguous against the module path itself.
_SEPARATOR = "::"


def load_canonical_state(
    model: nn.Module, state: Mapping[str, Mapping[str, Tensor]]
) -> None:
    """Put a saved state back, refusing one that does not fit the model.

    The walk and its checks are
    :func:`mace_torch.kernels.canonical.load_canonical_state`'s; a refusal is
    reported here as a :class:`CheckpointError`. A state in the earlier layout
    the committed reference checkpoints use is read first, see
    :func:`_earlier_layout_read`.

    Raises:
        CheckpointError: If the model and the state disagree about which
            tensors exist or their shapes. Loading the intersection would give
            a model that runs with some of its weights left at their initial
            values.
    """
    try:
        _load_canonical_state(model, _earlier_layout_read(model, state))
    except ValueError as failure:
        raise CheckpointError(str(failure)) from failure


def canonical_metadata(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Every operator's description of its own layout, keyed by where it sits.

    An operator opts in by defining ``canonical_metadata``. One that does not
    contributes nothing, so an operator whose tensors carry their meaning in
    their shape alone costs no sidecar entry.

    Args:
        model: Anything holding operators.

    Returns:
        ``logical operator identity -> a JSON-serializable description``.
    """
    described: dict[str, dict[str, Any]] = {}
    for path, module in canonical_modules(model).items():
        writer = getattr(module, "canonical_metadata", None)
        if writer is None:
            continue
        described[path] = dict(writer())
    return described


def check_layout(model: nn.Module, recorded: Mapping[str, Mapping[str, Any]]) -> None:
    """Require the complete canonical layout before installing any weights."""
    validate_layout(canonical_metadata(model), recorded)


def save_checkpoint(
    path: str | Path, model: nn.Module, config: Mapping[str, Any]
) -> Path:
    """Write the tensors and the sidecar.

    Args:
        path: Where the tensors go. The sidecar is written beside it with a
            ``.json`` suffix.
        model: The model to write.
        config: Whatever a reader needs to rebuild the model before the tensors
            can be put back. Stored verbatim; this module does not interpret it.

    Returns:
        The sidecar's path, since that is the half a reader has to find first.
    """
    tensors = Path(path).with_suffix(".safetensors")
    sidecar = tensors.with_suffix(".json")
    state = canonical_state(model)

    flat: dict[str, Tensor] = {}
    entries = []
    for module_path in sorted(state):
        names = sorted(state[module_path])
        for name in names:
            value = state[module_path][name].contiguous()
            flat[f"{module_path}{_SEPARATOR}{name}"] = value
            entries.append(
                {
                    "module": module_path,
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype).removeprefix("torch."),
                }
            )

    tensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(tensors))
    # Configuration mapping order assigns head indices to weight rows.
    # Sorting JSON keys would silently relabel a multi-head model on reload.
    sidecar.write_text(
        json.dumps(
            {
                "format": FORMAT,
                "version": VERSION,
                "config": dict(config),
                "layout": canonical_metadata(model),
                "tensors": entries,
            },
            indent=2,
        )
    )
    return sidecar


def load_checkpoint(
    path: str | Path,
    model: Model,
    *,
    manifest: CheckpointManifest | None = None,
    tensors_path: str | Path | None = None,
) -> Model:
    """Validate and restore weights into an already constructed model.

    ``manifest`` reuses a sidecar already read to construct the model. The
    layout and every tensor are checked before weights are installed.
    ``tensors_path`` supports cached pairs whose URL digests differ.
    """
    document = manifest or read_checkpoint_manifest(_refuse_pickle(path))
    check_layout(model, document.layout)
    state = read_canonical_state(path, manifest=document, tensors_path=tensors_path)
    load_canonical_state(model, state)
    return model


def _earlier_layout_read(
    model: nn.Module, state: Mapping[str, Mapping[str, Tensor]]
) -> dict[str, dict[str, Tensor]]:
    """A state written before the element embedding held its own table, read
    into the layout ``model`` saves.

    Two things differ in those files. The element embedding was a linear map
    named ``node_embedding``, its weight ``[num_channels * n_elements]`` with
    the channels outermost; it is now ``element_embedding``, the weight
    ``[n_elements, num_channels]`` beside the element table. And constants that
    are not trained, such as a fixed radial basis's frequencies or the pair
    repulsion's screening, were saved although the model derives them from its
    config. Such a constant is dropped only when it equals what the model
    derived, compared in the model's dtype to within its rounding, so a file
    whose constants were edited is still refused. A tensor saved for a
    quantity the model holds as ``None``, such as a neighbour count in a block
    that learns its own density, is dropped too, since nothing reads it.

    A state already in the current layout is returned unchanged.
    """
    expected = canonical_state(model)
    modules = canonical_modules(model)
    read = {path: dict(tensors) for path, tensors in state.items()}
    for path in [path for path in read if path.endswith("node_embedding")]:
        target = path.removesuffix("node_embedding") + "element_embedding"
        if path in expected or target not in expected or target in read:
            continue
        table = expected[target]["atomic_numbers"]
        n_elements, num_channels = expected[target]["weight"].shape
        weight = read.pop(path)["weight"]
        read[target] = {
            "atomic_numbers": table.clone(),
            "weight": weight.reshape(num_channels, n_elements).T.contiguous(),
        }
    for path, tensors in read.items():
        module = modules.get(path)
        saved = expected.get(path, {})
        for name in [name for name in tensors if name not in saved]:
            if module is None or not hasattr(module, name):
                continue
            derived = getattr(module, name)
            if derived is None or (
                isinstance(derived, Tensor) and _same_constant(derived, tensors[name])
            ):
                del tensors[name]
    return {
        path: tensors for path, tensors in read.items() if tensors or path in expected
    }


def _same_constant(derived: Tensor, saved: Tensor) -> bool:
    if derived.shape != saved.shape or not derived.is_floating_point():
        return derived.shape == saved.shape and torch.equal(
            derived.detach().cpu(), saved.to(derived.dtype).cpu()
        )
    derived = derived.detach().cpu()
    saved = saved.to(derived.dtype).cpu()
    return torch.allclose(saved, derived, rtol=torch.finfo(derived.dtype).eps, atol=0.0)


def _refuse_pickle(path: str | Path) -> Path:
    source = Path(path)
    if source.suffix in {".pt", ".pth", ".ckpt"}:
        raise CheckpointError(
            f"{source} looks like a pickled checkpoint. Reading one executes "
            f"whatever it contains, which is why it is not a format this reads. "
            f"Convert it first."
        )
    return source


def read_canonical_state(
    path: str | Path,
    *,
    manifest: CheckpointManifest | None = None,
    tensors_path: str | Path | None = None,
) -> dict[str, dict[str, Tensor]]:
    """The tensors of a checkpoint, by operator, checked against the sidecar.

    For a caller that already holds a model and wants a written state back in
    it, which is what a run does to end on its best epoch.

    Raises:
        CheckpointError: If the file is not this format, or the tensors and
            the sidecar disagree.
    """
    source = _refuse_pickle(path)
    document = manifest or read_checkpoint_manifest(source)
    flat = load_file(str(tensors_path or source.with_suffix(".safetensors")))

    validate_tensors(
        document,
        {
            name: (value.shape, str(value.dtype).removeprefix("torch."))
            for name, value in flat.items()
        },
    )
    state: dict[str, dict[str, Tensor]] = {}
    for entry in document.tensors:
        state.setdefault(entry.module, {})[entry.name] = flat[entry.key]

    return state


def write_model(path: str | Path, model: nn.Module, metadata: ModelMetadata) -> Path:
    """The weights and the record, as one checkpoint.

    The whole resolved configuration goes in the sidecar, because a checkpoint
    that carried only weights would need its run's command line to be rebuilt
    and that is the thing least likely to still exist.
    """
    from mace_torch.physics.fixed_point import FixedPointDriver

    if isinstance(model, FixedPointDriver):
        if metadata.config.resolved.get("fixed_point") != model.spec.model_dump(
            mode="json"
        ):
            raise ValueError(
                "the checkpoint configuration must record "
                "the fixed-point driver being saved"
            )
        underlying = model.engine
        if not isinstance(underlying, nn.Module):
            raise TypeError("a saved fixed-point engine must be a torch module")
        model = underlying
    return save_checkpoint(path, model, metadata.model_dump(mode="json"))
