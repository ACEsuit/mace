"""On-disk dataset formats, written down once.

:mod:`mace_core.data_spec.shard_format` is the v2 shard format: the layout of
a shard and the manifest beside the shards.
:mod:`mace_core.data_spec.shard_writer` writes a dataset in it, and
:mod:`mace_core.data.backends.hdf5` reads one.

The writer is not re-exported: it loads a process pool and the neighbour
search, so it is imported from its module by the code that prepares data, and
a process that only reads a dataset never loads it.
"""

from mace_core.data_spec.shard_format import (
    MANIFEST_NAME,
    SCHEMA_VERSION,
    DatasetManifest,
    ReadOptions,
    ShardEntry,
    read_manifest,
)

__all__ = [
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "DatasetManifest",
    "ReadOptions",
    "ShardEntry",
    "read_manifest",
]
