import numbers
import re
from typing import Any, Dict, Optional

import torch
from torch import nn

# Keys each feature type requires, and its optional keys with their defaults.
# Building, running and fine-tune matching of embedders all read specs through
# embedding_spec_with_defaults, so a spec that spells out a default builds, and
# matches, the same embedder as one that omits it.
_REQUIRED_SPEC_KEYS = {
    "continuous": ("per", "in_dim", "emb_dim"),
    "categorical": ("per", "num_classes", "emb_dim"),
}
_SPEC_DEFAULTS = {
    "continuous": {"use_bias": True, "num_hidden_layers": 1},
    # a categorical feature is one class index per atom or graph
    "categorical": {"in_dim": 1, "offset": 0},
}
# smallest valid value of each integer key
_MIN_SPEC_INTS = {
    "in_dim": 1,
    "emb_dim": 1,
    "num_classes": 1,
    "num_hidden_layers": 0,
}


def _is_integer(value: Any) -> bool:
    # numpy integers count; bool is an Integral too, but True is no count or shift
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def embedding_spec_with_defaults(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Return a feature spec with every optional key of its type filled in."""
    return {**_SPEC_DEFAULTS[spec["type"]], **spec}


def validate_embedding_spec(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a feature spec and return it with every optional key filled in.

    ``key`` (the atoms.info/atoms.arrays key to read, default ``name``) is
    passed through untouched since it does not change the embedder.
    """
    # batching would shift such features by the atom count, as it does edge_index
    if re.search("index|face", name):
        raise ValueError(f"feature name {name} must not contain 'index' or 'face'")
    feature_type = spec.get("type")
    if feature_type not in _SPEC_DEFAULTS:
        raise ValueError(f"Unknown type {feature_type!r} for feature {name}")
    required = _REQUIRED_SPEC_KEYS[feature_type]
    defaults = _SPEC_DEFAULTS[feature_type]
    if missing := [key for key in required if key not in spec]:
        raise ValueError(f"{feature_type} feature {name} is missing {missing}")
    if unknown := sorted(set(spec) - {"type", "key", *required, *defaults}):
        raise ValueError(f"{unknown} do not apply to {feature_type} feature {name}")
    if not isinstance(spec.get("key", name), str):
        raise ValueError(f"key of feature {name} must be a string")
    spec = embedding_spec_with_defaults(spec)
    if spec["per"] not in ("atom", "graph"):
        raise ValueError(f"per of feature {name} must be atom or graph")
    for key, minimum in _MIN_SPEC_INTS.items():
        value = spec.get(key, minimum)
        if not _is_integer(value) or value < minimum:
            raise ValueError(
                f"{key} of feature {name} must be an integer >= {minimum}, "
                f"got {value!r}"
            )
    if spec["in_dim"] != 1 and feature_type == "categorical":
        raise ValueError(f"categorical feature {name} takes in_dim 1")
    # a JSON/YAML "false" or 1.5 would otherwise pass as a truthy flag or a shift
    if spec.get("use_bias", True) not in (0, 1):
        raise ValueError(f"use_bias of feature {name} must be a bool or 0/1")
    if not _is_integer(spec.get("offset", 0)):
        raise ValueError(f"offset of feature {name} must be an integer")
    return spec


class GenericJointEmbedding(nn.Module):
    """
    Simple concat‐fusion of any set of node‐ or graph‐level features
    with a base embedding.  All features are embedded (via Embedding or small MLP),
    then concatenated onto `species_emb`, passed through SiLU+Linear.
    """

    def __init__(
        self,
        *,
        base_dim: int,
        embedding_specs: Optional[Dict[str, Any]],
        out_dim: Optional[int] = None,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.specs = dict(embedding_specs.items())
        self.out_dim = out_dim or base_dim

        # build one embedder per feature
        self.embedders = nn.ModuleDict()
        for name, spec in self.specs.items():
            spec = validate_embedding_spec(name, spec)
            E = spec["emb_dim"]
            if spec["type"] == "categorical":
                self.embedders[name] = nn.Embedding(spec["num_classes"], E)
            else:
                use_bias = spec["use_bias"]
                # the default of 1 keeps the Linear-SiLU-Linear layout (and
                # parameter names) of checkpoints that predate this option
                layers = [nn.Linear(spec["in_dim"], E, bias=use_bias)]
                for _ in range(spec["num_hidden_layers"]):
                    layers += [nn.SiLU(), nn.Linear(E, E, bias=use_bias)]
                self.embedders[name] = nn.Sequential(*layers)

        # build the single concat→SiLU→Linear head
        total_dim = sum(spec["emb_dim"] for spec in self.specs.values())
        self.project = nn.Sequential(
            nn.Linear(total_dim, self.out_dim, bias=False),
            nn.SiLU(),
        )

    def forward(
        self,
        batch: torch.Tensor,  # [N_nodes,] graph indices
        features: Dict[str, torch.Tensor],
        num_graphs: int,
    ) -> torch.Tensor:
        """
        features[name] holds in_dim values per graph or per node, in any shape
        that flattens to [N_graphs or N_nodes, in_dim] (a per-graph vector
        read from atoms.info batches as [N_graphs * in_dim, 1], for example).
        Per-graph features are broadcast to their nodes via feat[batch].
        Returns: [N_nodes, out_dim]
        """
        embs = []
        for name, spec in self.specs.items():
            spec = embedding_spec_with_defaults(spec)
            num_rows = num_graphs if spec["per"] == "graph" else batch.shape[0]
            feat = features[name]
            if feat.numel() != num_rows * spec["in_dim"]:
                raise ValueError(
                    f"feature {name} needs {spec['in_dim']} value(s) per "
                    f"{spec['per']} for {num_rows} {spec['per']}s, got "
                    f"shape {tuple(feat.shape)}"
                )
            feat = feat.reshape(num_rows, spec["in_dim"])
            if spec["per"] == "graph":
                feat = feat[batch]  # [N_nodes, in_dim]
            if spec["type"] == "categorical":
                feat = (feat.squeeze(-1) + spec["offset"]).long()
            else:
                # integer-valued features (e.g. temp=300 in extxyz) arrive as int64
                feat = feat.to(self.project[0].weight.dtype)
            embs.append(self.embedders[name](feat))
        x = torch.cat(embs, dim=-1)
        return self.project(x)
