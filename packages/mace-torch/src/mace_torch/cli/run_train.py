"""``mace_run_train`` on the v1 engine: one training run from a config file.

The config file is read first, then ``--section.key value`` overrides are
written into it, then it is validated as a :class:`TrainingConfig`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from mace_core.config import (
    TrainingConfig,
    apply_overrides,
    parse_overrides,
    read_config_file,
)
from mace_core.edges import edge_order_for
from mace_core.kernels.registry import get_backend
from mace_core.stages import load_data_bundle

from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models.build import model_layout
from mace_torch.neighbors import resolve_neighbor_provider
from mace_torch.stages import model_stage
from mace_torch.train import WeightedLoss, adam_optimizer, train, training_loaders

__all__ = ["main"]

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> Path:
    """Train one model and return its checkpoint.

    Everything that follows from the config alone (the kernel backend, the edge order it
    reads, the neighbour-list provider, the model's dtypes) is resolved before any
    structure is read. The per-atom energies are added up in float64, and in the model's
    precision with a warning on a device without float64. Logging is set to
    ``runtime.log_level`` once the config is valid.

    Args:
        argv: The command line after the program name; ``sys.argv`` when
            ``None``.

    Raises:
        ValueError: for a neighbour-list provider that keeps its edges on the
            device, before any structure is read.
    """
    parser = argparse.ArgumentParser(
        prog="mace_run_train",
        description="Train a model from a TOML, YAML or JSON config file. "
        "Any setting can be overridden as --section.key value.",
    )
    parser.add_argument("--config", type=Path, required=True)
    args, overrides = parser.parse_known_args(argv)
    config = TrainingConfig.from_dict(
        apply_overrides(read_config_file(args.config), parse_overrides(overrides))
    )
    runtime = config.runtime
    logging.basicConfig(stream=sys.stderr)
    logging.getLogger().setLevel(runtime.log_level)
    logger.debug("Resolved config: %s", config.to_resolved_dict())
    dtypes = model_dtypes(
        runtime.precision, node_energy_dtype="float64", device=runtime.device
    )
    backend = get_backend(runtime.backend)
    edge_order = edge_order_for(backend.capabilities().edge_features)
    provider = resolve_neighbor_provider(config.data.neighbor_list)
    if provider.on_device:
        raise ValueError(
            f"the neighbour-list provider {provider.name!r} keeps its edges on "
            f"the device, and the training loaders search on the host. Name a "
            f"provider of 'mace.neighbor_backends'."
        )
    bundle = load_data_bundle(config, neighbor_backend=provider.backend)
    model = model_stage(config, bundle, backend=backend, dtypes=dtypes)
    loss = WeightedLoss.from_config(config)
    layout = model_layout(
        config.model,
        model.backbone.element_embedding.atomic_numbers,
        dtypes.precision,
        targets=[declaration for declaration, _ in loss.terms],
        requirements=() if edge_order is None else (edge_order,),
    )
    train_loader, valid_loader = training_loaders(config, bundle, layout)
    checkpoint = train(
        config,
        bundle,
        model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        loss=loss,
        optimizer=adam_optimizer(model, config.optimizer),
    )
    logger.info("Model written to %s", checkpoint)
    return checkpoint
