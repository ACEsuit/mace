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
)
from mace_core.config.cli import apply_overrides, parse_overrides
from mace_core.config.data import (
    DataConfig,
    E0sAverage,
    E0sConfig,
    E0sTable,
    HeadDataConfig,
    ValidationConfig,
    ValidationFile,
    ValidationFraction,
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
    OutputsConfig,
    PolynomialCutoffConfig,
    RadialBasisConfig,
    ReadoutConfig,
    ScaleShiftConfig,
    ScalingMethod,
    ShiftMethod,
    SoftTransformConfig,
)
from mace_core.config.runtime import RuntimeConfig
from mace_core.config.training import (
    CheckpointWeights,
    LoopConfig,
    OptimizerConfig,
    RandomWeights,
    TrainingConfig,
    WeightsConfig,
)

__all__ = [
    "AgnesiTransformConfig",
    "AgnosticInteractionConfig",
    "BaseConfig",
    "BesselBasisConfig",
    "CategoricalFeatureConfig",
    "ChebyshevBasisConfig",
    "CheckpointWeights",
    "ConfigError",
    "ConfigSection",
    "ContinuousFeatureConfig",
    "DataConfig",
    "DistanceTransformConfig",
    "E0sAverage",
    "E0sConfig",
    "E0sTable",
    "EmbeddingFeatureConfig",
    "GaussianBasisConfig",
    "HeadDataConfig",
    "InteractionConfig",
    "LayerConfig",
    "LoopConfig",
    "LossConfig",
    "ModelConfig",
    "NoDistanceTransformConfig",
    "NonlinearInteractionConfig",
    "OptimizerConfig",
    "OutputsConfig",
    "PolynomialCutoffConfig",
    "RadialBasisConfig",
    "RandomWeights",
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
    "WeightsConfig",
    "apply_overrides",
    "parse_overrides",
    "read_config_file",
]
