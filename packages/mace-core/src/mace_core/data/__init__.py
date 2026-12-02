"""The data layer's boundary objects and the pure functions over them.

A format backend yields :class:`Configuration` objects and graph construction
consumes them; nothing in between passes a dictionary of tensors around. The
key mapping that turns a file's own names into the stack's convention names is
resolved here, at the parse, and goes no further.

:class:`DefaultKeys` is re-exported from :mod:`mace_core.elements`.
"""

from mace_core.data.backend import DataBackend, DataBackendError, StoredNeighbors
from mace_core.data.backends.memory import InMemoryBackend
from mace_core.data.configuration import (
    DEFAULT_CONFIG_TYPE,
    DEFAULT_HEAD,
    Configuration,
    structures_fingerprint,
)
from mace_core.data.e0_resolution import (
    E0Provenance,
    E0ResolutionError,
    EnergyPredictor,
    resolve_e0s,
)
from mace_core.data.keys import (
    ATOM_CONVENTION_NAMES,
    GRAPH_CONVENTION_NAMES,
    EmbeddingFeatureSpec,
    KeySpecification,
)
from mace_core.data.neighbor_lists import structure_neighbors
from mace_core.data.registry import (
    DataBackendNotAvailableError,
    DuplicateDataBackendError,
    available_data_backends,
    open_dataset,
)
from mace_core.data.splitting import group_by_config_type, random_train_valid_split
from mace_core.data.statistics import (
    DatasetStatistics,
    collect_atomic_numbers,
    compute_statistics,
    fit_atomic_energies,
    joint_avg_num_neighbors,
)
from mace_core.data.xyz import (
    ISOLATED_ATOM_CONFIG_TYPE,
    ParsedConfigurations,
    configuration_from_atoms,
    read_configurations,
)
from mace_core.elements import DefaultKeys

__all__ = [
    "ATOM_CONVENTION_NAMES",
    "DEFAULT_CONFIG_TYPE",
    "DEFAULT_HEAD",
    "GRAPH_CONVENTION_NAMES",
    "ISOLATED_ATOM_CONFIG_TYPE",
    "Configuration",
    "DataBackend",
    "DataBackendError",
    "DataBackendNotAvailableError",
    "DatasetStatistics",
    "DefaultKeys",
    "DuplicateDataBackendError",
    "E0Provenance",
    "E0ResolutionError",
    "EmbeddingFeatureSpec",
    "EnergyPredictor",
    "InMemoryBackend",
    "KeySpecification",
    "ParsedConfigurations",
    "StoredNeighbors",
    "available_data_backends",
    "collect_atomic_numbers",
    "compute_statistics",
    "configuration_from_atoms",
    "fit_atomic_energies",
    "group_by_config_type",
    "joint_avg_num_neighbors",
    "open_dataset",
    "random_train_valid_split",
    "read_configurations",
    "resolve_e0s",
    "structure_neighbors",
    "structures_fingerprint",
]
