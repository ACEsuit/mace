"""A fine-tune as separate steps, each one callable on its own.

``mace train`` runs a fine-tune in one go. A power user can run it step by step
instead, stopping after any step with something written to disk and starting
the next step from it, possibly in another process on another day:

1. **Select** a head's structures, for a replay head subselected from a large
   dataset: :func:`select_structures` writes the kept ones to a structure file,
   and :func:`reading_selected` points the head at it.
2. **Extend** the foundation model with elements it lacks:
   :func:`~mace_torch.finetune.extend.extend_elements` writes a new checkpoint,
   and the configuration's ``finetune.foundation_model`` names it.
3. **Build** the fine-tune's model over its data: :func:`build`.
4. **Train** it: :func:`train`, which writes the checkpoint.

Every boundary is a typed value or a file, never an argument namespace. Run
step by step from the written intermediates, a fine-tune produces the model the
one-go run does, with the same seeds.

Relabelling a replay head with the foundation model is a step as well:
:func:`pseudolabel` writes the labels where it is told, the same artifact a run
writes into its own directory, and a later configuration names it with
``finetune.pseudolabels.labels_from``. A sweep generates them once and every
run reads them, after checking they were made from its foundation model and
its structures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from mace_core.config.e0s import E0sEstimated
from mace_core.config.pseudolabels import PseudolabelConfig
from mace_core.config.resolved import ResolvedConfig
from mace_core.data.configuration import Configuration
from mace_core.data.xyz import write_configurations
from mace_core.observables import DEFAULT_CATALOGUE, ObservableCatalogue

from mace_torch.finetune.extend import NewSpeciesInit, extend_elements
from mace_torch.finetune.foundation import Foundation, read_foundation
from mace_torch.finetune.pseudolabels import generate_pseudolabels, relabelling
from mace_torch.train.contracts import BuiltModel, TrainedModel
from mace_torch.train.data_stage import (
    DataStageError,
    key_specification,
    run_data_stage,
    selected_structures,
    validation_structures,
)
from mace_torch.train.ddp import DistributedContext
from mace_torch.train.loop import run_train_stage
from mace_torch.train.model_stage import (
    run_model_stage,
    with_foundation_architecture,
)

__all__ = [
    "NewSpeciesInit",
    "build",
    "extend_elements",
    "pseudolabel",
    "reading_selected",
    "select_structures",
    "train",
]


#: The suffixes of an extended-XYZ file, as the XYZ backend claims them.
_XYZ_SUFFIXES = (".xyz", ".extxyz")


def select_structures(
    config: ResolvedConfig,
    head: str,
    output: str | Path,
    foundation: Foundation | None = None,
    catalogue: ObservableCatalogue = DEFAULT_CATALOGUE,
) -> Path:
    """Write the structures a head's subselection keeps.

    Args:
        config: The fine-tune's configuration.
        head: The head whose structures are selected.
        output: The structure file to write.
        foundation: The foundation model, for farthest-point sampling, which
            reads its descriptors. Read from the configuration when not given
            and the subselection needs it.
        catalogue: The observables the foundation model may declare.

    Returns:
        The written file.

    Raises:
        DataStageError: If the configuration has no such head, or the head
            cannot be read or selected from.
    """
    if Path(output).suffix.lower() not in _XYZ_SUFFIXES:
        raise DataStageError("selection output must end in .xyz or .extxyz")
    torch.device(config.runtime.device)
    settings = _head(config, head)
    describe = (
        settings.subselect is not None
        and settings.subselect.method == "fps"
        and settings.subselect.structure_descriptors_file is None
    )
    if describe and foundation is None and config.finetune.foundation_model is not None:
        foundation = _foundation(config, catalogue)
    structures = selected_structures(
        head,
        settings,
        config,
        replace(key_specification(config.data, model=config.model), label_names=()),
        foundation.context(include_structure_descriptors=describe)
        if foundation is not None
        else None,
    )
    return write_configurations(
        output, structures, key_specification(config.data, model=config.model)
    )


def pseudolabel(
    config: ResolvedConfig,
    head: str,
    directory: str | Path,
    foundation: Foundation | None = None,
    catalogue: ObservableCatalogue = DEFAULT_CATALOGUE,
) -> Path:
    """Relabel a head's structures with the foundation model, and write them.

    The structures are the selected training set followed by any explicit
    validation set, which is what a run relabels. A run that reads the labels with
    ``finetune.pseudolabels.labels_from`` set to ``directory`` finds them made
    from its own structures. The settings are the configuration's
    ``finetune.pseudolabels``, whether or not it turns them on.

    Returns:
        ``directory``, which holds the head's labels under ``<head>/``.

    Raises:
        DataStageError: If the configuration has no such head.
        PseudolabelError: If the labels cannot be generated.
    """
    settings = _head(config, head)
    if foundation is None:
        foundation = _foundation(config, catalogue)
    config = with_foundation_architecture(config, foundation, catalogue)
    pseudolabels = config.finetune.pseudolabels.model_copy(
        update={"enabled": True, "labels_from": None, "heads": (head,)}
    )
    config = config.model_copy(
        update={
            "finetune": config.finetune.model_copy(
                update={"pseudolabels": pseudolabels}
            )
        }
    )
    describe = settings.subselect is not None and settings.subselect.method == "fps"
    structures = selected_structures(
        head,
        settings,
        config,
        key_specification(config.data, model=config.model),
        foundation.context(include_structure_descriptors=describe),
    )
    structures += validation_structures(
        head, settings, config, key_specification(config.data, model=config.model)
    )
    relabel = relabelling(config, foundation, root=directory)
    assert relabel is not None
    relabel(head, structures)
    return Path(directory)


def reading_selected(
    config: ResolvedConfig, head: str, path: str | Path
) -> ResolvedConfig:
    """The configuration with ``head`` reading written structures as they are.

    The head keeps everything else it declares, its weight and its energies
    included; only its source changes, and its subselection, which the file
    already applied.
    """
    settings = _head(config, head).model_copy(
        update={"train_file": Path(path), "curated": None, "subselect": None}
    )
    heads = {**config.data.heads, head: settings}
    return config.model_copy(
        update={"data": config.data.model_copy(update={"heads": heads})}
    )


def build(
    config: ResolvedConfig,
    catalogue: ObservableCatalogue | None = None,
    foundation: Foundation | None = None,
    context: DistributedContext | None = None,
) -> BuiltModel:
    """Read the data and build the fine-tune's model, its weights transferred.

    Args:
        config: The fine-tune's configuration.
        catalogue: Declarations for callers without a catalogue in the config.
        foundation: The foundation model, read from the configuration when not
            given.
        context: The run's processes. Replay labels are generated by the
            first and read by all.
    """
    if config.catalogue is not None:
        if catalogue is not None and catalogue != config.catalogue:
            raise ValueError("catalogue disagrees with config.catalogue")
        catalogue = config.catalogue
    if catalogue is None:
        catalogue = DEFAULT_CATALOGUE
    if foundation is None and config.finetune.foundation_model is not None:
        foundation = _foundation(
            config, catalogue, device=context.device if context is not None else None
        )
    if foundation is not None:
        # Before the data is read: the graphs are cut off at the foundation's
        # radius and carry the inputs its family reads.
        config = with_foundation_architecture(config, foundation, catalogue)
    describe = any(
        head.subselect is not None and head.subselect.method == "fps"
        for head in config.data.heads.values()
    )
    data = run_data_stage(
        config,
        catalogue,
        foundation=(
            foundation.context(include_structure_descriptors=describe)
            if foundation is not None
            else None
        ),
        pseudolabel=(
            relabelling(config, foundation, context=context)
            if foundation is not None
            else None
        ),
        predict_energy=(
            partial(_foundation_energies, foundation=foundation, config=config)
            if foundation is not None
            else None
        ),
    )
    return run_model_stage(config, data, catalogue, foundation=foundation)


def _foundation_energies(
    configurations: Sequence[Configuration],
    *,
    foundation: Foundation,
    config: ResolvedConfig,
) -> list[float]:
    """Total energies in eV for one head's E0 fit, without changing its labels."""
    target = configurations[0].head
    spec = config.data.heads[target].e0s
    assert isinstance(spec, E0sEstimated)
    # E0 resolution validates an ambiguous or absent source head before
    # requesting predictions. Use that same head for the residual energies.
    source = spec.head if spec.head is not None else foundation.heads[0]
    labelled = generate_pseudolabels(
        foundation.engine,
        configurations,
        PseudolabelConfig(properties=("energy",)),
        z_table=foundation.z_table,
        cutoff=foundation.config.model.r_max,
        head_index=foundation.heads.index(source),
        features=foundation.config.model.feature_declarations,
        batch_size=config.training.valid_batch_size,
        device=str(next(foundation.engine.parameters()).device),
    )
    return [float(item.properties["energy"]) for item in labelled]


def train(
    config: ResolvedConfig,
    built: BuiltModel,
    checkpoint_path: str | Path | None = None,
    **options,
) -> TrainedModel:
    """Train a built fine-tune, writing its checkpoint where asked.

    ``options`` go to :func:`~mace_torch.train.run_train_stage` unchanged.
    """
    return run_train_stage(
        config,
        built,
        checkpoint_path=None if checkpoint_path is None else Path(checkpoint_path),
        **options,
    )


def _head(config: ResolvedConfig, head: str):
    if head not in config.data.heads:
        raise DataStageError(
            f"the configuration has no head {head!r}; its heads are "
            f"{sorted(config.data.heads)}."
        )
    return config.data.heads[head]


def _foundation(
    config: ResolvedConfig,
    catalogue: ObservableCatalogue,
    *,
    device: str | None = None,
) -> Foundation:
    if config.finetune.foundation_model is None:
        raise DataStageError(
            "the step needs the foundation model and the configuration names "
            "none. Set `finetune.foundation_model`."
        )
    return read_foundation(
        config.finetune.foundation_model,
        catalogue,
        precision=config.precision,
        device=device if device is not None else config.runtime.device,
    )
