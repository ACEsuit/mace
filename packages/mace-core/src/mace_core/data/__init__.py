"""The data layer's boundary objects and the pure functions over them.

A format backend yields :class:`Configuration` objects and graph construction
consumes them; nothing in between passes a dictionary of tensors around. The
key mapping that turns a file's own names into the stack's convention names is
resolved here, at the parse, and goes no further.

The XYZ parser is not re-exported: it loads ase's file readers, so it is imported from
:mod:`mace_core.data.xyz` by the code that reads files, and the rest of the
package stays cheap to import.
"""

from mace_core.data.backend import DataBackend, DataBackendError, StoredNeighbors
from mace_core.data.backends.memory import InMemoryBackend
from mace_core.data.configuration import (
    DEFAULT_CONFIG_TYPE,
    DEFAULT_HEAD,
    Configuration,
)
from mace_core.data.default_keys import DefaultKeys
from mace_core.data.e0s import E0Source, ResolvedE0s
from mace_core.data.keys import (
    ATOM_CONVENTION_NAMES,
    GRAPH_CONVENTION_NAMES,
    EmbeddingFeatureSpec,
    KeySpecification,
)
from mace_core.data.model_constants import InputStandardization, ModelConstants
from mace_core.data.registry import (
    DataBackendNotAvailableError,
    DuplicateDataBackendError,
    available_data_backends,
    open_dataset,
)
from mace_core.data.scale_shift import ResolvedScaleShift, resolve_scale_shift
from mace_core.data.splitting import (
    HeadSplit,
    group_by_config_type,
    random_train_valid_split,
)
from mace_core.data.statistics import (
    DatasetStatistics,
    InputMoments,
    collect_atomic_numbers,
    collect_labelled_names,
    compute_statistics,
    fit_atomic_energies,
    joint_avg_num_neighbors,
    joint_input_moments,
    measure_input_moments,
)

__all__ = [
    "ATOM_CONVENTION_NAMES",
    "DEFAULT_CONFIG_TYPE",
    "DEFAULT_HEAD",
    "GRAPH_CONVENTION_NAMES",
    "Configuration",
    "DataBackend",
    "DataBackendError",
    "DataBackendNotAvailableError",
    "DatasetStatistics",
    "DefaultKeys",
    "DuplicateDataBackendError",
    "E0Source",
    "EmbeddingFeatureSpec",
    "HeadSplit",
    "InMemoryBackend",
    "InputMoments",
    "InputStandardization",
    "KeySpecification",
    "ModelConstants",
    "ResolvedE0s",
    "ResolvedScaleShift",
    "StoredNeighbors",
    "available_data_backends",
    "collect_atomic_numbers",
    "collect_labelled_names",
    "compute_statistics",
    "fit_atomic_energies",
    "group_by_config_type",
    "joint_avg_num_neighbors",
    "joint_input_moments",
    "measure_input_moments",
    "open_dataset",
    "random_train_valid_split",
    "resolve_scale_shift",
]
