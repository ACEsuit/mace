"""Configuration schemas for MACE v1.

The base machinery lives in `base` and the command-line override grammar in
`cli`. The training schema's sections and its root `TrainingConfig` are
re-exported from here.
"""

from mace_core.config.base import (
    BaseConfig,
    ConfigError,
    ConfigSection,
    read_config_file,
    with_key_suggestions,
)
from mace_core.config.cli import apply_overrides, parse_overrides
from mace_core.config.data import (
    DataConfig,
    FileKeyOverrides,
    HeadDataConfig,
    ValidationConfig,
    ValidationFile,
    ValidationFraction,
    head_key_specification,
)
from mace_core.config.initial_model import (
    CheckpointModel,
    E0sAverage,
    E0sConfig,
    E0sTable,
    InitialModelConfig,
    NewModel,
)
from mace_core.config.loss import LossConfig
from mace_core.config.model import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    CategoricalFeatureConfig,
    ChebyshevBasisConfig,
    ContinuousFeatureConfig,
    DistanceTransformConfig,
    EmbeddingFeatureConfig,
    GaussianBasisConfig,
    InteractionConfig,
    LayerConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    NonlinearInteractionConfig,
    NoPairRepulsionConfig,
    OutputsConfig,
    PairRepulsionConfig,
    PolynomialCutoffConfig,
    RadialBasisConfig,
    ReadoutConfig,
    ScaleShiftConfig,
    ScalingMethod,
    ShiftMethod,
    SoftTransformConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.config.runtime import RuntimeConfig
from mace_core.config.training import (
    LoopConfig,
    OptimizerConfig,
    TrainingConfig,
)

__all__ = [
    "AgnesiTransformConfig",
    "AgnosticInteractionConfig",
    "BaseConfig",
    "BesselBasisConfig",
    "CategoricalFeatureConfig",
    "ChebyshevBasisConfig",
    "CheckpointModel",
    "ConfigError",
    "ConfigSection",
    "ContinuousFeatureConfig",
    "DataConfig",
    "DistanceTransformConfig",
    "E0sAverage",
    "E0sConfig",
    "E0sTable",
    "EmbeddingFeatureConfig",
    "FileKeyOverrides",
    "GaussianBasisConfig",
    "HeadDataConfig",
    "InitialModelConfig",
    "InteractionConfig",
    "LayerConfig",
    "LoopConfig",
    "LossConfig",
    "ModelConfig",
    "NewModel",
    "NoDistanceTransformConfig",
    "NoPairRepulsionConfig",
    "NonlinearInteractionConfig",
    "OptimizerConfig",
    "OutputsConfig",
    "PairRepulsionConfig",
    "PolynomialCutoffConfig",
    "RadialBasisConfig",
    "ReadoutConfig",
    "RuntimeConfig",
    "ScaleShiftConfig",
    "ScalingMethod",
    "ShiftMethod",
    "SoftTransformConfig",
    "TrainingConfig",
    "ValidationConfig",
    "ValidationFile",
    "ValidationFraction",
    "ZBLPairRepulsionConfig",
    "apply_overrides",
    "head_key_specification",
    "parse_overrides",
    "read_config_file",
    "with_key_suggestions",
]
