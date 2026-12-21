"""The stages of a training run that make tensors. The stages that need no
framework are :mod:`mace_core.stages`."""

from mace_torch.stages.model import model_stage

__all__ = ["model_stage"]
