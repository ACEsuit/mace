"""The model a training run builds: a backbone and the outputs read from it."""

from __future__ import annotations

from collections.abc import Mapping

from mace_core.outputs import MACEOutput
from torch import Tensor, nn

from mace_torch.models.outputs import MACEOutputs
from mace_torch.nn.backbone import MACEBackbone

__all__ = ["MACEModel"]


class MACEModel(nn.Module):
    """Node features from the backbone, then the declared observables.

    Derivatives are not computed here: the derivative engine calls the model
    and differentiates what it returns.
    """

    def __init__(self, backbone: MACEBackbone, outputs: MACEOutputs) -> None:
        super().__init__()
        self.backbone = backbone
        self.outputs = outputs

    def forward(self, graph: Mapping[str, Tensor]) -> MACEOutput[Tensor]:
        """The declared observables of a batch.

        Args:
            graph: The flat dict a batch is. Read, never written.
        """
        return self.outputs(graph, self.backbone(graph))
