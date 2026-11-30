"""On-disk dataset formats, written down once.

:mod:`mace_core.data_spec.shard_format` is the v2 shard format: the layout of
a shard, the manifest beside the shards and the writer. The backend that reads
it is :mod:`mace_core.data.backends.hdf5`.
"""

from mace_core.data_spec.shard_format import (
    MANIFEST_NAME,
    SCHEMA_VERSION,
    DatasetManifest,
    ReadOptions,
    ShardEntry,
    ShardNeighbors,
    read_manifest,
    write_shards,
)

__all__ = [
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "DatasetManifest",
    "ReadOptions",
    "ShardEntry",
    "ShardNeighbors",
    "read_manifest",
    "write_shards",
]
