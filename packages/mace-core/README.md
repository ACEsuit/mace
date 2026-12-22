# mace-core

Framework-agnostic contract and pure math for MACE v1: types, config,
observables, the kernel-backend protocol, Clebsch-Gordan, neighbours and the
data spec. It imports no torch, no jax and no e3nn, so both implementation
packages can depend on it without depending on each other.

Distribution `mace-core`, import name `mace_core`.

What is here so far:

- `mace_core.config` — `BaseConfig`, the pydantic base every v1 config schema
  derives from: one TOML/YAML/JSON file, validated once; unknown keys are
  errors, a validated config is frozen, and its resolved export loads back to
  the same config. `config.cli` holds the `--a.b value` override grammar for a
  command line to compose with it.
- `mace_core.metadata` — `ModelMetadata`, the versioned record every trained
  model carries (config as written and as resolved, provenance, a summary
  per data source, per head the sources it consumed, DOI, citations and
  notes,
  and, for a trained model, how the training run ended), with a JSON round
  trip, `ConfigRecord.from_config()` to embed a config in its fixed-point
  form, and `format_citations()`. The schema is versioned `major.minor`;
  which records a release reads is stated at `SCHEMA_VERSION`.
- `mace_core.neighbors` — `get_neighborhood`, the pure-function neighbour list
  every graph builder calls, over swappable backends registered in the
  `mace.neighbor_backends` entry point group, selected by the `backend` of the
  `neighbor_list` section (`SearchedNeighborListConfig`). `all_pairs` needs
  only numpy and `matscipy` comes with the extra of the same name; mace-torch
  registers `vesin`, since importing vesin also imports torch when it is
  installed. A section that names no backend gets the framework's default:
  vesin for mace-torch, through
  `mace_torch.neighbors.resolve_neighbor_provider`, matscipy for mace-jax and
  all_pairs without a framework, through `resolve_neighbor_backend`. A named
  backend is used as named, or refused. A backend that bins may take its box
  from `search_geometry`; the graph carries the parsed cell, `graph_cell`,
  whichever backend runs.
- `mace_core.data_spec` — the v2 shard format: one HDF5 file per shard
  holding one column per field, with per-structure offsets into the per-atom
  columns and properties under convention names, the typed `dataset.json`
  manifest (`DatasetManifest`, versioned `major.minor`). `write_shards` in
  `mace_core.data_spec.shard_writer` writes one from any backend, into a
  directory of its own, and can store every structure's neighbour list at
  the dataset's cutoff. The `hdf5` backend reads it, a structure and its
  stored list together through `read_with_neighbors`, and `lmdb` reads
  fairchem-style corpora with the `lmdb` extra, both through the
  `mace.data_backends` entry point group, keeping their files open in one
  bounded cache per process. Files in the frozen tree's HDF5 layout are not
  read: a dataset in it is prepared again.
- `mace_core.quantities` — the field types several records share: an
  atomic number, an element table and a cutoff.
- `mace_core.graph` — the flat graph dict a model is handed: the structural
  core `GRAPH_CORE`, the per-run `GraphLayout` of declared inputs, embedding
  features, targets and batch-requirement fields, the `GraphInfo` kept beside a batch,
  `check_layout` and the other checks split by cost, the numpy reference
  `collate`, `graph_sample` from a `Configuration`, and the padding policies,
  budgets and padding structure.
