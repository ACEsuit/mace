# MACE v1 final layout: three packages, one-way dependency, registry-based extensibility

## 0. Scope and guiding principle

This is the **destination** (not the path). It covers everything `mace/` does today (75 modules) regrouped into three packages with a **strict one-way dependency direction**. The rule that shapes the entire tree:

```
mace_jax ─┐
          ├──▶ mace_core  ◀── mace_torch
          (mace_core does not import torch, jax, e3nn, or matscipy-with-torch)
```

`mace_core` is the shared contract and pure math (numpy). `mace_torch` and `mace_jax` are *implementations* of the same contract. Neither imports the other. Legacy `mace/` is unreachable from all three. During coexistence the glue lives in `mace-launcher` (entry points) and `tests/parity/` (oracle), both on the double-import allowlist; the launcher is scaffolding and is deleted at RET-6, never published.

---

## 1. Final directory tree (file-level)

> Paths below use the `packages/` container — the name in force through the entire migration
> (Milestones A–B), while the legacy `mace` package is installed from `develop` at `ORACLE_COMMIT`. The optional final
> step **REL-4** renames `packages/ → mace/` once `ORACLE_COMMIT` is deleted (§5, Milestone C);
> import names (`mace_core`/`mace_torch`/`mace_jax`) are unaffected either way.
>
> In the `data/`, `nn/` and `models/` trees a file that does not exist yet is marked `planned`.

### 1.1 `packages/mace-core/` — contract + pure math, **no torch/jax/e3nn**

```
packages/mace-core/
├── pyproject.toml                      # import name `mace_core`; deps: numpy, pydantic, matscipy; NO torch
├── src/mace_core/
│   ├── __init__.py                     # re-exports public types/config/registries; does NOT import heavy submodules
│   ├── _version.py                     # contract version (semver of the weights format/spec)
│   │
│   ├── outputs.py                      # MACEOutput (typed dataclass generic over the tensor type, replaces the get_outputs dict)
│   ├── types.py                        # GRAPH_SCHEMA + GraphInfo/GraphView (rfc-03 flat-dict contract)
│   ├── graph.py                        # flat-dict contract {node_attrs,edge_index,positions,batch,cell,shifts,...} + shape/dtype validation
│   │
│   ├── config/
│   │   ├── __init__.py                 # ModelConfig.from_namespace(args) shim from legacy argparse → Pydantic
│   │   ├── model.py                    # ModelConfig Pydantic (replaces the ~100 args.* of configure_model)
│   │   ├── precision.py                # PrecisionConfig (default_dtype, float64 accumulation, tf32) — replaces the scattered .double()
│   │   ├── training.py                 # TrainConfig, StageTwoConfig (ex-SWA), EMAConfig, OptimizerConfig, SchedulerConfig
│   │   ├── data.py                     # DataConfig (E0s: average/estimated/dict), heads, cutoff, num_workers
│   │   ├── loss.py                     # LossConfig (energy/forces/stress/virials/dipole weights)
│   │   └── backend.py                  # BackendConfig (kernel backend name + options; replaces CuEquivarianceConfig/OEQConfig)
│   │
│   ├── data/
│   │   ├── default_keys.py             # DefaultKeys (reimplemented; mirror of tools/default_keys.py)
│   │   └── keys.py                     # KeySpecification: which file key each convention name is read from
│   │
│   ├── observables/                    # a property is a declaration, not a module per property
│   │   ├── __init__.py                 # the public surface of the package
│   │   ├── spec.py                     # InputSpec, ObservableSpec, DerivativeSpec, ObservableCatalogue (pydantic)
│   │   ├── grammar.py                  # the irreps string grammar: parse + validate + dimension (no algebra)
│   │   ├── derivatives.py              # the d_<q>_d_<x> naming rule and the default sign; a name of its own is declared, not tabled here
│   │   └── defaults.py                 # DEFAULT_CATALOGUE: energy + its position and strain derivatives, the declaration every observable copies
│   │
│   ├── kernels/
│   │   ├── protocol.py                 # KernelBackend Protocol, generic over TensorT: make_* factories + capabilities (§3.1)
│   │   ├── precision.py                # Precision = Literal["float64","float32",…] — dtype NAMES, never torch.dtype
│   │   ├── specs.py                    # kernel specifications: LinearSpec, ChannelwiseTPConvSpec, SymmetricContractionSpec, ... (irreps + instructions, no weights)
│   │   ├── registry.py                 # get_backend(name, framework) via entry_points('mace.kernel_backends.{torch,jax}')
│   │   ├── spans.py                    # typed span shapes (EdgeConvolutionSpan): the member descriptors a backend may replace as one unit
│   │   └── canonical.py               # canonical weight layout + to_canonical/load_canonical spec (kills the 5 convert_* modules)
│   │
│   ├── clebsch_gordan/
│   │   ├── coefficients.py             # Clebsch-Gordan coefficients / Wigner (mirror of tools/cg.py: U_matrix_real, pure numpy)
│   │   ├── reduced_basis.py            # reduced symmetric TP basis + the PINNED path order and normalization (the file format, RFC-01 §2.4.1)
│   │   └── irreps.py                   # e3nn-independent irreps utilities (parse, dim, mul_ir/ir_mul layout)
│   │
│   ├── neighbors/
│   │   └── neighborhood.py             # matscipy neighbor construction (mirror of data/neighborhood.py; numpy, no torch)
│   │
│   ├── entry_points.py                 # plugin discovery every registry shares: one name registered once, groups per framework
│   ├── graph/
│   │   ├── requirement.py              # the BatchRequirement config section, its record and collection (DATA-4)
│   │   └── requirement_registry.py     # the kind registry (mace.batch_requirements[.<framework>]) and reading a record back (DATA-4)
│   ├── batch/                          # batch requirements (DATA-4); re-exports graph's requirement and registry
│   │   └── build.py                    # build_requirements, the one loop every framework runs through its hooks: host views, checks
│   │
│   ├── edges.py                        # the EdgeOrder requirement: the edge runs a kernel backend reads (DATA-4)
│   ├── data/
│   │   ├── configuration.py            # Configuration (raw parsed structure; mirror of data/utils.py without torch)
│   │   ├── xyz.py                       # XYZ / extxyz parser → Configuration (E0s, energy/forces/stress keys)
│   │   ├── backend.py                  # the interface every dataset backend implements
│   │   ├── registry.py                 # which backend opens a dataset, by name or by asking each (mace.data_backends)
│   │   ├── conformance.py              # the checks every dataset backend passes
│   │   ├── backends/                   # the shipped backends: xyz, hdf5 (v2 shards), lmdb, memory; parts.py is what hdf5 and lmdb share
│   │   ├── splitting.py                # the training and validation split
│   │   ├── statistics.py               # avg_num_neighbors, energy-forces mean/std; statistics.json format
│   │   ├── e0s.py                      # ResolvedE0s: one isolated-atom energy per head and element
│   │   ├── scale_shift.py              # ResolvedScaleShift: one scale and shift per head
│   │   └── model_constants.py          # ModelConstants, InputStandardization: what a model holds that is neither learned nor configured
│   │
│   ├── data_spec/
│   │   ├── shard_format.py             # HDF5/LMDB shard spec (schema, not torch I/O)
│   │   └── shard_writer.py             # writes shards of that schema
│   │
│   ├── weights/
│   │   ├── neutral_format.py           # neutral safetensors + JSON format (stable spec; basis for the FM converter)
│   │   └── extract_spec.py             # declarative description of which weights each model has (replaces extract_config_mace_model via reflection)
│   │
│   └── registries.py                   # string→spec registries: MODEL_REGISTRY, READOUT_REGISTRY, INTERACTION_REGISTRY, LOSS_REGISTRY, TRANSFORM_REGISTRY, DATASET_REGISTRY, SCALING_REGISTRY (specs/names only; torch classes are registered in mace_torch)
│
└── tests/                              # pure core tests (no torch) — see §4.1
    ├── test_clebsch_gordan.py          # golden Clebsch-Gordan vs hand-computed values (P0-6 fragments)
    ├── test_reduced_basis.py           # golden-locks the basis TENSORS, order and scales (not just path counts)
    ├── test_neighborhood.py            # P0-7 neighbors/batching
    ├── test_config_from_namespace.py   # ModelConfig.from_namespace round-trip of all legacy args
    ├── test_observable_registry.py     # each observable declares consistent irreps/derivation
    └── test_canonical_layout.py        # to_canonical/load_canonical round-trip (golden)
```

`clebsch_gordan/reduced_basis.py` computes the reduced symmetric tensor-product basis and — the numerics-critical part — **pins its path order and per-path normalization**, which *is* the on-disk weight format (RFC-01 §2.4.1). The basis is computed **from first principles (Clebsch–Gordan / Wigner) in pure numpy — no e3nn, no cuequivariance** (both are elementary group theory; neither library is required). The `full ↔ reduced` conversion is likewise native (full→reduced exact, reduced→full min-norm), so **loading a full-basis artifact converts it to reduced at load time** with no accelerated dependency. No `SegmentedPolynomial` evaluator is needed: the reference keeps a Horner cascade, and the cueq backend applies its own scaled-permutation at its boundary (§1.2, `backends/cueq/canonical.py`).

### 1.2 `packages/mace-torch/` — models, training, backends, deployment

```
packages/mace-torch/
├── pyproject.toml                      # import name `mace_torch`; deps: torch, ase, mace_core; NO e3nn (removed entirely); CLI and kernel_backends entry_points
├── src/mace_torch/
│   ├── __init__.py                     # public API: MACE model factory, Calculator; does NOT set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD globally
│   │
│   ├── graph/
│   │   ├── batch.py                    # torch tensorization of the rfc-03 flat graph dict; replaces AtomicData+torch_geometric in the model INTERFACE
│   │   ├── collate.py                  # collation of configurations → flat graph dict (no torch_geometric.data.Data)
│   │   ├── requirements.py             # apply_batch_requirements: builds a layout's requirements on the padded batch, on its device (DATA-4)
│   │   ├── edge_order.py               # EdgeOrder's torch builder, for edges a device search left on the device (DATA-4)
│   │   └── device_edges.py             # join_device_edges: a device search over the batch's float64 search inputs, its edges joined into a batch built without them (DATA-4)
│   │
│   ├── kernels/
│   │   ├── dtypes.py                   # binds mace_core's Precision names to torch.dtype — the framework seam
│   │   ├── ops.py                      # the hot ops as torch.library.custom_op (segment_sum, symmetric_contraction, channelwise_tp_conv, equivariant_linear), each with register_fake and a double-backward register_autograd
│   │   └── initialization.py           # initialize_model_weights: the per-op seeded draw over a built module tree
│   │
│   ├── backends/
│   │   ├── reference.py                # ReferenceBackend: implements KernelBackend in plain torch, NO e3nn (native TP/linear/contraction/radial MLP; the correctness oracle, CPU-ok)
│   │   ├── layout.py                   # the layout boundary: a backend's own component order ↔ the canonical one
│   │   ├── spans.py                    # InteractionSpan, SpanCapabilities: public, a span in its own wheel imports them
│   │   ├── span_conformance.py         # run_span_conformance, oracle = the reference ops composed op by op
│   │   ├── harmonics.py                # spherical harmonics in the e3nn convention (reference-only, non-hot)
│   │   ├── radial.py                   # BesselBasis, ChebyshevBasis, GaussianBasis, PolynomialCutoff (reference-only, non-hot)
│   │   ├── cueq/
│   │   │   ├── backend.py              # CuEqBackend: wraps cuequivariance behind the Protocol (kills the types.MethodType monkeypatch)
│   │   │   └── canonical.py            # to_canonical/load_canonical ONLY at the boundary (mul_ir↔ir_mul reshape; the canonical→fused-basis map is a scaled permutation applied once at build time, rfc-01 §2.4.1)
│   │   ├── oeq/
│   │   │   ├── backend.py              # OEQBackend: wraps OpenEquivariance behind the Protocol
│   │   │   └── canonical.py            # oeq layout boundary
│   │   └── example/
│   │       └── backend.py             # EXAMPLE backend, out-of-tree-shaped (permanent extensibility gate; zero core edits)
│   │
│   ├── nn/                             # blocks WITHOUT @compile_mode('script') from day 1
│   │   ├── backbone.py                 # MACEBackbone: takes built parts (element/edge/feature embedding, interactions, products) → NodeFeatures
│   │   ├── embedding.py                # ElementEmbedding (holds the element table), EdgeEmbedding (harmonics + RadialEmbeddingBlock)
│   │   ├── radial.py                   # ZBLBasis, IdentityTransform, AgnesiTransform, SoftTransform (the radial MLP is the radial_mlp kernel op)
│   │   ├── interaction.py              # Convolution, InteractionBlock, ResidualInteractionBlock, NonLinearInteractionBlock (fusion-agnostic forward: calls channelwise_tp_conv)
│   │   ├── normalization.py            # AverageNeighbourNormalization, LearnedDensityNormalization (a Convolution's message normalization)
│   │   ├── product_basis.py            # EquivariantProductBasisBlock (uses the symmetric_contraction op; no layout torch.transpose)
│   │   ├── edges.py                    # EdgeInputs (edge quantities, computed once per forward), the envelope placements
│   │   ├── feature_embedding.py        # JointFeatureEmbedding: categorical and continuous inputs embedded beside the elements
│   │   ├── gate.py                     # equivariant gates (mirror of modules/gate.py)
│   │   ├── field.py                    # planned: field_blocks (LES/external field)
│   │   └── lora.py                     # planned: LoRA adapters for fine-tuning
│   │
│   ├── models/
│   │   ├── model.py                    # MACEModel(backbone, outputs): forward = outputs(graph, backbone(graph))
│   │   ├── outputs.py                  # MACEOutputs: the built observables → MACEOutput; no derivative
│   │   ├── readouts.py                 # ObservableReadout, ObservableModule, ObservableGroup: one module per declared observable
│   │   ├── energy.py                   # EnergyObservable: E0s, scale and shift, pair repulsion
│   │   ├── dipole.py                   # ChargeDipole: the charge part of the dipole
│   │   ├── electrostatics.py           # planned: PolarMACE (ex-extensions.py; electrostatics/LES)
│   │   ├── build.py                    # build(config, constants) and load(config, state) → MACEModel; one builder per part
│   │   └── checkpoint.py               # the checkpoint file: a model's canonical state and its run's metadata
│   │
│   ├── physics/
│   │   └── outputs.py                  # get_outputs torch: forces via autograd, virial/stress via strain; displacement injection (prepare_graph)
│   │
│   ├── data/
│   │   ├── dataset_xyz.py              # in-memory dataset from XYZ → flat graph dicts
│   │   ├── hdf5_dataset.py             # on-line HDF5 shards
│   │   ├── lmdb_dataset.py             # on-line LMDB shards
│   │   ├── fairchem_dataset.py         # fairchem-style loader (ex-tools/fairchem_dataset)
│   │   ├── padding.py                  # padding_tools (fixed-size batches for compile/LAMMPS)
│   │   ├── dataloader.py               # DataLoader (own collation; no vendored tools/torch_geometric)
│   │   └── distributed_sampler.py      # multi-GPU DDP sampler
│   │
│   ├── train/
│   │   ├── loop.py                     # train()/evaluate() by stage (stage-two ex-SWA)
│   │   ├── ema.py                      # EMA
│   │   ├── metrics.py                  # MACELoss torchmetric
│   │   ├── loss.py                     # WeightedEnergyForces(Stress/Virials/Dipole/Huber/L1L2)Loss, UniversalLoss, DipolePolarLoss (registered in LOSS_REGISTRY)
│   │   ├── checkpoint.py               # checkpoint I/O (canonical tensors: safetensors + JSON sidecar per rfc-01 §2.1 — no pickle, NO jit.save)
│   │   ├── schedulers.py               # LR schedulers + schedulefree
│   │   ├── stage_two.py                # stage-two switch (start_stage_two)
│   │   ├── ddp.py                      # distributed_tools (CPU/GPU DDP setup)
│   │   └── slurm.py                    # slurm_distributed
│   │
│   ├── finetune/
│   │   ├── foundations.py              # load_foundations / load_foundations_elements (copies compatible weights)
│   │   ├── multihead.py                # HeadConfig, prepare_default_head, prepare_pt_head, multihead_tools
│   │   ├── replay.py                   # assemble_replay_data, pt_head replay
│   │   ├── pseudolabels.py             # generate_pseudolabels_for_configs
│   │   └── select_subset.py            # fine_tuning_select (farthest-point sampling / fpsample)
│   │
│   ├── calculators/
│   │   ├── ase_calculator.py           # ASE Calculator (ex-calculators/mace.py)
│   │   ├── foundations.py              # mace_mp / mace_off / mace_polar (download+cache; ~/.cache/mace)
│   │   ├── torchsim.py                 # backend torchsim
│   │   ├── lammps.py                   # LAMMPS runtime adapter: translates LAMMPS real/ghost partitioning into the rfc-03 graph contract (ghosts as trailing node slots), runs the backbone's layer steps and exchanges ghost features between them — NO lammps_class/lammps_natoms branches in the model (rfc-01 §6b.1)
│   │   └── lammps_mliap.py             # ML-IAP runtime adapter (the Python object LAMMPS calls; boundary-only)
│   │
│   ├── deploy/
│   │   ├── export.py                   # torch.export/AOTInductor for LAMMPS (default + mliap); replaces jit.compile
│   │   ├── export_adapter.py           # EMERGENCY ESCAPE HATCH: the one scriptable module isolated in case torch.export slips
│   │   ├── select_head.py              # select_head for multihead export
│   │   └── neutral_io.py               # save/load to mace_core.weights' neutral safetensors+JSON format
│   │
│   └── cli/
│       ├── run_train.py                # training main (thin adapter: parse args → ModelConfig → train.loop)
│       ├── eval_configs.py             # eval over XYZ
│       ├── preprocess_data.py          # mace_prepare_data (shards + statistics.json)
│       ├── create_lammps_model.py      # LAMMPS export (uses deploy/export.py)
│       ├── select_head.py              # mace_select_head
│       ├── convert_device.py           # mace_convert_device (still useful: cpu↔cuda)
│       ├── fine_tuning_select.py       # mace_finetuning_select
│       ├── active_learning_md.py       # active learning MD
│       ├── plot_train.py               # training plots (ex-plot_train/visualise_train)
│       └── arg_parser.py               # argparse parser (source of flags; delegates to ModelConfig/TrainConfig)
│
└── tests/                              # see §4 (backend conformance, parity, equivariance, E2E)
    ├── unit/                           # value-tests ported from the ~18 legacy white-box tests
    ├── backends/                       # KernelBackend conformance + backend-vs-reference parity
    ├── workflows/                      # E2E CLI (subprocess), auto-slow
    ├── extensions/{polar,les,torchsim,schedulefree}/
    ├── foundations/                    # network-marked
    └── integrations/lammps/            # contract + bin_lammps
```

### 1.2.1 The model as built (ARCH-6)

`models/build.py` is the one place a model is constructed. `build(config, constants, *, backend,
dtypes)` makes every part at its final shape with every learned weight at zero, and
`load(config, state, *, backend, dtypes)` is `build` for the elements of a saved state, with neutral
constants, followed by `load_canonical_state`, which replaces every one of them. The modules take built
parts and plain arguments; one builder per part (`build_backbone`, `build_edge_embedding`,
`build_feature_embedding`, `build_distance_transform`, `build_interaction`, `build_convolution`,
`build_product`, `build_outputs`, `build_pair_repulsion`) holds the closed `match` on its config section.

`ModelConstants` (`mace_core/data/model_constants.py`) is everything a model holds that is neither
learned nor configured: the elements, the average neighbour count, each head's isolated-atom
energies, scale and shift, and each standardized input's mean and standard deviation. The data
stage measures it over the training data for a new model (`measure_constants`); a saved model holds
its own in its state.

The layers are a list, and each interaction is a tagged union:

```yaml
model:
  r_max: 5.0
  num_channels: 128
  max_L: 1
  layers:
    - interaction: {kind: agnostic, residual: true}
      correlation: 3
    - interaction: {kind: agnostic, residual: true}
      correlation: 3
  radial_basis: {kind: bessel, num_basis: 8}
  pair_repulsion: {kind: none}
```

The last layer's irreps follow from the declared observables (`ModelConfig.last_layer_irreps`).

Module paths are the checkpoint format: a key of the saved state is the module's path under
`MACEModel` and a tensor name.

| Path | Holds |
|---|---|
| `backbone.element_embedding` | `atomic_numbers` (constant) and `weight` (learned) |
| `backbone.edge_embedding.radial_embedding.radial.basis`, `backbone.edge_embedding.radial_embedding.distance_transform` | their constants when trainable, nothing otherwise |
| `backbone.feature_embedding`, `backbone.feature_embedding.embeddings.{F}` | the projection; each feature's weights, and `mean` and `std` of a standardized one |
| `backbone.interactions.{N}.body.{op}`, `backbone.interactions.{N}.skip` | on an agnostic layer: each op's weights (`linear_up`, `radial_mlp`, `linear`) and the skip's weight |
| `backbone.interactions.{N}.body.normalization` | `neighbours`, the average neighbour count, on a block without a learned density |
| `backbone.interactions.{N}.body.normalization.density_mlp` | the density network's weights, on a block with a learned density |
| `backbone.interactions.{N}.{op}`, `backbone.interactions.{N}` | on a nonlinear layer: each op's weights (`skip`, `linear_up`, `linear_residual`, `sender_embedding`, `receiver_embedding`, `radial_mlp`, `density_mlp`, `linear_mix`, `linear_out`), and `alpha` and `beta` on the block |
| `backbone.products.{N}.{op}` | the contraction's `weight` and `path_counts`, and the linear's weights |
| `outputs.observables.{name}`, `outputs.observables.{name}.readout.heads.{H}.maps.{M}`, `outputs.observables.{name}.readout.heads.{H}.maps.{M}.{op}` | per observable, its readouts' weights, a gated map's in `linear_in` and `linear_out`; on `energy` also `e0_table`, `scale` and `shift` |
| `outputs.observables.{name}.embedding_readout.heads.{H}.maps.{M}` | on `energy`, the weights of the readout of the node embedding, when `readout.from_embedding` is set |

### 1.3 `packages/mace-jax/` — parallel destination, off the critical path

```
packages/mace-jax/
├── pyproject.toml                      # import name `mace_jax`; deps: jax, mace_core; NO e3nn-jax (removed entirely); cuequivariance_jax is an OPTIONAL backend, never a base dep; NEVER imports mace_torch. Declares ONE console script of its own, `mace-jax` (JAX-2) -> mace_jax.cli.eval:main
├── src/mace_jax/
│   ├── __init__.py
│   ├── graph.py                        # flat-dict graph contract bound to jax.Array (same schema as mace_core.graph, rfc-03)
│   ├── kernels/
│   │   ├── ops.py                      # jax primitives (jax.lax scatter/segment_sum, NATIVE tp/contraction over mace_core's irreps/Clebsch-Gordan — no e3nn-jax)
│   │   └── reference.py               # jax reference backend
│   ├── nn/                             # equivalent blocks in flax/haiku-like
│   │   ├── interaction.py
│   │   ├── product_basis.py
│   │   ├── symmetric_contraction.py
│   │   ├── readout.py
│   │   └── radial.py
│   ├── models/
│   │   ├── model.py                    # MACEModel jax → MACEOutput
│   │   └── energy.py                   # MACE / ScaleShiftMACE jax
│   ├── physics/outputs.py              # forces/stress via jax.grad (first derivatives only — inference-only per D1)
│   ├── data/dataset.py                 # jax loader
│   ├── deploy/neutral_io.py            # loads from the neutral safetensors+JSON format
│   └── cli/eval.py                     # CLI jax, inference-only (validated against goldens + the neutral format, NOT against the legacy E2E harness). NO training loop / run_train here: mace-jax is inference-only (plan D1, rfc-02 §1.1). There is no JAX training anywhere — the educational `tutorials/` (EDU-1) is evaluation/inspection-only
└── tests/
    ├── test_parity_neutral.py          # v1-jax loaded from the neutral format == fp64 goldens
    └── test_equivariance.py            # jax equivariance
```

**`mace-jax` carries its own console script, and that is not a violation of single ownership.** The
`mace_*` scripts (and the hierarchical `mace` command CLI-1 builds) are owned by exactly one
distribution: `mace-launcher` during coexistence, `mace-torch` after RET-6 deletes it. `mace-jax`
cannot inherit any of them, because it does not depend on `mace-torch` and must remain installable
without torch, so a jax-only install would otherwise have no CLI at all. The resolution is a
**separate name, not a shared one**: `mace-jax` declares the script `mace-jax`, spelled with a hyphen
so it can never collide with the `mace_*` set, and is its sole owner. The CI assertion generalizes
from "one distribution owns each `mace_*` script" to "one distribution owns each console script", and
both halves stay true.

### 1.4 `packages/mace-launcher/` — the glue (double-import allowlist)

```
packages/mace-launcher/
├── pyproject.toml                      # OWNS all console entry points (mace_run_train, mace_eval_configs, mace_prepare_data, mace_create_lammps_model, mace_select_head, mace_convert_device, mace_finetuning_select)
└── src/mace_launcher/
    ├── __init__.py
    ├── dispatch.py                     # ~50 LOC: --engine {legacy,v1} / MACE_ENGINE → mace.cli.* | mace_torch.cli.*
    └── audit.py                        # sys.addaudithook: fails if it detects an importlib/entry-point reach-in from packages→mace
```

**What it does.** During coexistence two full stacks are installed side by side — the legacy
`mace` (`develop` at `ORACLE_COMMIT`) and the new `mace_torch`/`mace_core` — and the hard rule is that they **never import each
other** (`packages ⊥ mace`). The launcher is the *single operational meeting point*, one of only two
modules on the double-import allowlist (the other is `tests/parity/`). It is deliberately tiny
(~50 LOC):

- **Owns every console script.** The oracle still declares the same `mace_*` scripts, so
  `install_oracle.sh` reinstalls `mace-launcher` after it and the launcher's scripts are the ones
  installed. CI asserts every `mace_*` script on `PATH` runs `mace_launcher`.
- **Dispatches on `--engine {legacy,v1}` / `MACE_ENGINE`**, default **`legacy`** → day-one behaviour
  is byte-identical to calling `mace.cli.*` directly. The flag is consumed *before* the target's
  argparse; `legacy` calls `mace.cli.<mod>:main`, `v1` calls `mace_torch.cli.<mod>:main`. `--engine v1`
  on a not-yet-migrated capability raises a clear "capability X not yet available on the v1 engine".
- **Closes the dynamic reach-in.** `audit.py` registers a `sys.addaudithook` that fails if anything
  under `packages/` dynamically imports `mace.*` in v1 mode — the runtime backstop behind
  import-linter's static check (INF-3).

**It is temporary, and it is never published.** The launcher exists *only* for the coexistence
window: its whole job is to pick between two engines. As each capability reaches parity its `--engine`
default flips to `v1` (opt-out); at **RET-6**, once the oracle is unpinned
(`ORACLE_COMMIT` deleted), there is no second engine to choose, and what would be left is a
distribution whose entire content is a `[project.scripts]` table. So RET-6 deletes the package and
moves that table into `packages/mace-torch/pyproject.toml`, pointed at `mace_torch.cli.*`. Single
script ownership survives the move: exactly one installed distribution still provides each `mace_*`
command, and from then on it is `mace-torch`. `mace-launcher` never reaches PyPI, so REL-2 publishes
three distributions, not four. The `--engine` flag and this whole package are migration scaffolding,
not part of the v1 architecture.

### 1.5 `tests/` (repo root) — cross-package parity and the fitness suite

```
tests/
├── parity/                             # double-import allowlist: legacy-vs-v1 oracle comparison
│   ├── conftest.py                     # tiny XYZ fixtures, --engine legacy/v1 harness
│   ├── test_energy_forces_stress.py    # fp64 tolerance, legacy vs v1
│   ├── test_equivariance.py            # rotation/translation/parity of MACEOutputs
│   └── test_reduced_basis_oracle.py    # cross-checks clebsch_gordan.reduced_basis vs an independent Clebsch-Gordan derivation and (best-effort, nightly) vs cueq — never against e3nn (removed)
└── architecture/                       # fitness suite (fast CPU, gates every PR)
    ├── test_import_contracts.py        # import-linter contract checks
    ├── test_model_shape.py             # "forward returns MACEOutputs", "models built via ModelConfig"
    └── test_no_legacy_leak.py          # no v1 file references legacy class names
```

### 1.6 `tutorials/` (repo root) — the educational implementation

An **independent track** (EDU-1/EDU-2, no phase gate), a top-level sibling of `packages/` — **not** a package and **not** the "reference backend" (that is the plain-torch/jax
kernel oracle inside the packages, `mace_torch/backends/reference.py` and `mace_jax/kernels/reference.py`).
Pure-function JAX, readable over fast, **evaluation-only**: it exists so chemists/physicists can read
and inspect the model blocks, not as a training path nor a mirror of the latest architecture. There is
**no JAX training anywhere** — the `mace_jax` package is inference-only (plan D1) and the tutorials are
inspection/eval-only. It may cross-check its forward numerics against `mace_torch` on a golden fixture,
but nothing in `packages/` depends on it.

```
tutorials/                              # top-level, independent track (roadmap Ch. 12)
├── mace_forward.py                     # pure-function JAX MACE forward (energies), nanoGPT-style, no closures — eval/inspection only (EDU-1)
├── notebooks/                          # marimo notebooks: SH/Clebsch-Gordan/message-passing/many-body walkthrough + a forward/eval demo (EDU-2)
└── tests/                              # CI executes the scripts/notebooks + numerics cross-check vs mace-torch (EDU-2)
```

---

## 2. Layer diagram and dependency direction

### 2.1 Layers (bottom-up; one arrow = "can import")

```
        ┌───────────────────────────────────────────────────────────┐
  L0    │  mace_core   (numpy, pydantic, matscipy)  — no torch/jax    │
        │  types, config, observables, kernels.protocol+registry,     │
        │  clebsch_gordan.reduced_basis, neighbors, weights.neutral_format         │
        └───────────────▲───────────────────────────▲─────────────────┘
                        │                           │
        ┌───────────────┴───────┐       ┌───────────┴───────────────┐
  L1    │  mace_torch.kernels    │       │  mace_jax.kernels          │
        │  + backends (custom_op)│       │  (jax primitives)          │
        └───────────▲───────────┘       └───────────▲───────────────┘
                    │                               │
  L2    │  mace_torch.nn / models / physics │  mace_jax.nn / models  │
                    │                               │
  L3    │  mace_torch.{data,train,finetune,calculators,deploy} │  mace_jax.{data,deploy} │
                    │                               │
  L4    │  mace_torch.cli │                 │  mace_jax.cli │
                    └───────────┬───────────────────┘
                                │  (only from the launcher/tests-parity)
  L5    │  mace-launcher (entry points, --engine)  +  tests/parity/  │
        │           — ONLY ONES with double-import legacy/v1 —        │
                                │
  Lx    │  mace (legacy, develop at ORACLE_COMMIT) — does not import packages, nobody imports it except launcher+parity │
```

### 2.2 Import rules (invariants)

1. `mace_core` **does not import** torch, jax, e3nn, `mace_torch`, `mace_jax`, or `mace`.
2. `mace_torch` imports `mace_core`; **never** `mace_jax` or `mace`.
3. `mace_jax` imports `mace_core`; **never** `mace_torch` or `mace`.
4. Within `mace_torch`: L(n) only imports L(≤n). `nn`/`models` do not import `train`/`cli`; `kernels` does not import `nn`. (kills the god-module: there is no `__init__` that eagerly imports `train`).
5. `packages/**` **never** imports `mace` (legacy). `mace` (legacy) is **never** edited to import `packages/**`.
6. Double-import exception: **only** `mace_launcher.dispatch` and `tests/parity/**`.

### 2.3 CI verification (four gates)

- **import-linter** (`.importlinter`, whole tree): `forbidden`/`layers` contracts:
  - `mace_core` ⊥ {torch, jax, e3nn, mace_torch, mace_jax, mace}
  - `packages` ⊥ `mace` (with allowlist `mace_launcher.dispatch`, `tests.parity`)
  - `mace_jax` ⊥ `mace_torch`
  - internal layers of `mace_torch` (`layers: cli > train,data > models > nn > kernels > mace_core`)
- **runtime audit-hook** (`mace_launcher.audit`, active in `tests/parity`): closes the static false-negative — a dynamic `importlib.import_module("mace...")` from packages fails the test.
- **fitness suite** (`tests/architecture/`, fast CPU job, gating every PR): always-green asserts about the target shape — "forward returns `MACEOutputs`", "models are built via `ModelConfig`", "zero `torch_geometric` in the model interface", "zero `jit.*`/`@compile_mode('script')` in the live v1 path", "no v1 file references legacy class names".
- **toolchain meta-lint**: every file under `packages/` and the test seams is reached by the ruff hooks, and the ruff/ty pins agree (`tests/architecture/check_toolchain_ownership.py`).

---

## 3. Extension points

**The extension spectrum — most of it is config, not code.** Extending MACE runs a ladder from a
plain config knob to a genuinely new model. The common cases touch **zero code**; only new physics
in the forward is a real code change:

| You want to… | How | New code? |
|---|---|---|
| **Tune a parameter** — a loss weight, a Huber `delta`, a cutoff, a schedule, any hyperparameter | set a field in config | **none** |
| **Train a new property** — any well-defined spherical-tensor observable (a dipole, a rank-2 tensor, spectra, a magnetic moment) | add a **row to the observable table** (`ObservableSpec` in config, canonical defaults in `observables/defaults.py`) — it auto-creates the head, the loss term, and the derivative names | **none** |
| **A new loss** — a non-standard reduction, or a data/relative-energy/mask transform | `@register_loss` / `@register_transform` + select it in config | a small module |
| **A new readout / head** | `@register_readout` + config | a small module |
| **A new backend** — kernel, data format, neighbour list, electrostatics solver | ship a wheel with one entry-point line (`mace.kernel_backends.torch`, `mace.data_backends`, `mace.neighbor_backends`, `mace.electrostatics_backends.torch`) | a backend module, **zero core edits** |
| **A new model** — new physics in the forward (electrostatics k-space, an SCF loop, magnetic-with-new-physics) | a `MACEModel` subclass + `@register_model` (+ a model-transform hook) | a real model — **the one non-free case** |

Principle: **extending the system touches ZERO core files** — everything enters via a config field, a
registry decorator, or an entry point + a test that inherits a parametrized harness. Two clarifications
that come up a lot:

- **Tuning an existing loss is config, not a new loss.** A loss carries its own parameters — the
  per-observable weights *and* its own hyperparameters (e.g. Huber `delta`) — set from config
  (`LossConfig`, §3.3). Adding a knob to an existing loss is a field, not a `@register_loss`. Losses
  are also **generated from the observable table**, so a new spherical-tensor property needs no loss
  code at all — its loss term appears automatically with a default weight you can override.
- **A new property is a table row, not an add-on.** The framework is property-agnostic by
  construction: the observable table maps a property name to its mathematical structure (irreps,
  per-atom vs total, units), and everything downstream (head, loss, derivatives) is
  derived from that row.

The sections below give the worked examples for each row of the ladder; for a single **end-to-end
example of a complex feature** (a new input + observable + derivative + augmentation + loss + an SCF
model, change by change), see [`extending_mace.md`](extending_mace.md).

### 3.1 A new kernel backend (e.g. a custom Triton/SYCL one)

- **Contract** (`mace_core.kernels.protocol.KernelBackend`, authoritative definition in `rfcs/rfc-01-backend-dispatch.md` §3.2/§3.3): a closed set of `make_*` factories, resolved once at model build time, each returning an op instance; `capabilities()` returns a `BackendCapabilities` record — coarse fields (`ops`, `devices`, `dtypes`, `max_lmax`, `layouts`, `bases`, `supports_double_backward`) as a cheap first filter, plus the authoritative `supports(descriptor)` predicate that sees the full op descriptor, so a backend can accept or decline down to the exact shape being built:

  ```python
  class KernelBackend(Protocol):
      name: str
      def capabilities(self) -> BackendCapabilities: ...   # .supports(KernelSpec) -> bool is authoritative;
                                                           # .supports_double_backward / .bases drive hard-reject rules
      # factories: kernel specification -> op instance, resolved ONCE at model build time
      def make_linear(self, d: LinearSpec) -> LinearOp: ...
      def make_channelwise_tp_conv(self, d: ChannelwiseTPConvSpec) -> ChannelwiseTPConv: ...  # ALWAYS node-level; there is no per-edge variant
      def make_symmetric_contraction(self, d: SymmetricContractionSpec) -> SymmetricContractionOp: ...
      def make_fully_connected_tp(self, d: FullyConnectedTPSpec) -> FullyConnectedTPOp: ...
      def make_segment_reduce(self, d: SegmentReduceSpec) -> SegmentReduceOp: ...
      def make_spherical_harmonics(self, d: SphericalHarmonicsSpec) -> SphericalHarmonicsOp: ...  # reference-only, may decline
      def make_radial_basis(self, d: RadialBasisSpec) -> RadialBasisOp: ...                        # reference-only, may decline
      # optional span factory: a backend MAY replace a span of the interaction layer as one stateless module
      # (the edge convolution, BKD-5); None builds the layer op by op
      def make_interaction_layer(self, kernel_specs: tuple[KernelSpec, ...]) -> "InteractionSpan | None": ...
  ```

  Internal-weight ops (`linear`, `symmetric_contraction`, `fully_connected_tp`) additionally implement `to_canonical()` / `load_canonical()`, applied only at the checkpoint save/load boundary, never on the forward path.
- **Extender touches:** your own package (or `mace_torch/backends/mybackend/backend.py`) + one line in its `pyproject.toml`:
  ```toml
  [project.entry-points."mace.kernel_backends.torch"]
  mybackend = "my_pkg.backend:MyBackend"
  ```
- **Core touched:** **zero**. It is discovered via `mace_core.kernels.registry.get_backend("mybackend")`.
- **Test covering it:** inherits the parametrized `BackendConformance` harness (today in develop's `tests/backends/conftest.py`) — forward + backward + **double-backward** == `ReferenceBackend` at fp64, and **torch.compile with no graph-break** (forces `register_fake`). The **example** backend already runs this harness as a permanent gate, so a third party only needs to register and the harness picks it up.

**Worked example — define, install, select.** A minimal third-party backend that only accelerates the
symmetric contraction and lets everything else fall back to the reference:

```python
# my_pkg/backend.py
from mace_core.kernels import BackendCapabilities   # data-about-ops only; no torch types here

class MyBackend:
    name = "mybackend"

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            ops={"symmetric_contraction"},          # coarse first filter: only this op
            devices={"cuda"}, dtypes={"float32", "float64"},
            supports_double_backward=True,          # REQUIRED for force training, else hard-rejected at build
            supports=lambda d: d.op == "symmetric_contraction" and d.uniform_multiplicity,
        )

    def make_symmetric_contraction(self, d):        # called once at build time, only for ops `supports` accepted
        return MySymmetricContractionOp(d)          # a torch.library.custom_op + register_fake + register_autograd
    # every other make_* may raise NotImplementedError: `supports` already declined them,
    # and the CompositeBackend routes those ops to the reference backend automatically.
```

```toml
# my_pkg/pyproject.toml — the ONLY registration step; zero edits to mace
[project.entry-points."mace.kernel_backends.torch"]
mybackend = "my_pkg.backend:MyBackend"
```

```bash
pip install my-backend-pkg        # ships the entry point; MACE discovers it, no repo edits
```

The backend is chosen by whoever builds the model, as the device is, and is not part of the model:
it is not a `ModelConfig` field and is not saved with the weights. It is resolved once at build and
frozen into the module tree (nothing dispatches in `forward`), and a built model never changes
backend; building again is the only way. Because weights are canonical, **the same checkpoint builds
with any backend that supports it** — switching never reconverts weights:

```python
from mace_torch.models.build import build
build(config, constants, backend=get_backend("reference"), dtypes=dtypes)   # default: plain torch, CPU-ok, the oracle
build(config, constants, backend=get_backend("cueq"), dtypes=dtypes)        # NVIDIA cueq where it applies, reference elsewhere
build(config, constants, backend=get_backend("mybackend"), dtypes=dtypes)   # your wheel, picked up via the entry point
```

From the command line the backend is likewise a build option beside the device, never a field of
`model`.

Any op/dtype/device/irreps a backend declines is served by the reference backend through a
`CompositeBackend` — so a partial backend (one op, one dtype) is a first-class citizen. A backend that
lacks double-backward is **hard-rejected at build time for force/stress training** (loud error, never
silently wrong forces); it stays usable for inference (`supports_double_backward=False`).

### 3.2 A new observable (config only)

- **Extender touches:** one `ObservableSpec` declaration giving `name`, `irreps`, `per_atom`, `units`, and the declared inputs to differentiate against. The scaling of the head that produces it is set in the model config and its loss weight in `LossConfig`, both keyed by this name. No module, no decorator. A derivative is named by the rule `d_<q>_d_<x>` unless its `DerivativeRequest` declares a `name` and a `sign` of its own, as `DEFAULT_CATALOGUE` does for `forces` and `stress`; a named derivative against the strain also says whether it is `per_volume`, so asking for a derivative against a newly declared input needs no code either.
- **Core touched:** zero files. The model exposes the row automatically because `MACEOutputs` holds one module per declared observable; `MACEOutput` carries the six core fields and everything else by name in `extras`.
- **Enabling it:** list it in the model config's observables, in an `ObservableCatalogue` built from `DEFAULT_CATALOGUE`'s inputs and observables plus the new row (`ObservableCatalogue(inputs=DEFAULT_CATALOGUE.inputs, observables=(*DEFAULT_CATALOGUE.observables, MYOBS))`). A catalogue is frozen and has no merge method; building a new one runs the cross-row validation again.
- **Test:** `packages/mace-core/tests/test_mace_core_observables.py` validates the grammar and the derivative naming (pure); if it is autograd-derived, `tests/parity` verifies finite-diff.

### 3.3 A new loss / transform (plugin registry)

- **Tuning an existing loss is config, not a new loss.** `LossConfig` carries the per-observable **weights** *and* the loss's own **parameters** (e.g. `params={"huber_delta": 0.02}`) — this preserves the legacy `--energy_weight`/`--forces_weight`/`--huber_delta` knobs as config fields. Changing a coefficient never needs a `@register_loss`. And a well-defined spherical-tensor observable needs **no** loss code at all — its term is generated from the observable table, with its weight read from `LossConfig`.
- **A genuinely new loss:** `mace_torch/train/loss.py` (or an external package) with `@register_loss("myloss")` on a `torch.nn.Module`; select via `LossConfig(name="myloss", weights=..., params=...)`.
- **Data transform:** `@register_transform("mytransform")` in `mace_torch/data/`; chained via `DataConfig(transforms=[...])`.
- **Core touched:** the registries (`LOSS_REGISTRY`, `TRANSFORM_REGISTRY`) live in `mace_core.registries` as specs; **adding one does not edit the registry**, only the decorator populates it at import time. Zero core edits.
- **Test:** `tests/unit/test_loss_registry.py` (value test: the loss produces the expected scalar over a fixed batch).

**Worked example — define and register.** The registry pattern is the same as observables; a loss
registers itself with a decorator at import time, and is then selected in config via
`LossConfig(name=...)` (the bullet above):

```python
# mace_torch/train/loss.py
import torch
from mace_torch.train import register_loss

@register_loss("my_huber_ef")                       # the decorator IS the registration — no registry edit
class MyHuberEnergyForces(torch.nn.Module):
    def __init__(self, delta: float = 0.01):
        super().__init__()
        self.delta = delta

    def forward(self, pred, ref, weights):          # typed batch of MACEOutputs; returns a scalar
        e = torch.nn.functional.huber_loss(pred.total_energy, ref.total_energy, delta=self.delta)
        f = torch.nn.functional.huber_loss(pred.forces, ref.forces, delta=self.delta)
        return weights.energy * e + weights.forces * f
```

A well-defined spherical-tensor observable needs **no** new loss at all — TRN-2 generates the loss term
from the observable spec; a custom `@register_loss` is only for non-standard reductions/transforms.

### 3.4 A new data format

- **Extender touches:** a `DataBackend` implementation yielding `Configuration`s (rfc-05 protocol) registered via the `mace.data_backends` entry-point group; optionally a shard-writer in `mace_core.data_spec.shard_format`.
- **Core touched:** zero (the model only consumes the flat-dict; no `torch_geometric` in the interface). Selected with `DataConfig(format="myfmt")`.
- **Test:** `tests/workflows/test_preprocess_myfmt.py` (E2E: preprocess→train→eval) + a value test asserting that the produced graph dict passes the `GRAPH_SCHEMA` validator (rfc-03).

**Worked example — define, install, select.** A backend yields framework-free `Configuration`s;
graph building (neighbours, one-hot, collation) happens once *above* every backend, so the same
backend feeds torch and jax:

```python
# my_pkg/backend.py
from mace_core.data import Configuration, DataBackendError

class ZarrBackend:                                  # map-style: lazy, picklable, exact __len__
    name = "zarr"

    @staticmethod
    def sniff(path) -> bool:                        # format="auto" runs each backend's sniff() in priority order
        return str(path).endswith(".zarr")

    def open(self, path): self._store = ...; return self
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> Configuration:  # RAISES DataBackendError on a corrupt row (never returns None)
        ...
    def iter_range(self, start, stop): ...           # rank-contiguous reads for DDP (sampler's concern, not the backend's)
    def statistics(self): ...                        # or None → mace_core computes them
```

```toml
# my_pkg/pyproject.toml — one line, discovered like a kernel backend (RFC-05 mirrors RFC-01 §3.1)
[project.entry-points."mace.data_backends"]
zarr = "my_pkg.backend:ZarrBackend"
```

```bash
pip install mace-zarr
mace train --data.format zarr  --data.train path/to/set.zarr  ...   # or format="auto" sniffs it
```

`mace data prepare` still writes exactly **one** blessed format (HDF5 v2 shards); a custom backend is a
first-class *read* path for external corpora, not a new write schema.

### 3.5 A new head / readout

- **Extender touches:** `mace_torch/nn/readout.py` (or its own module) with `@register_readout("MyReadout")`; for a head, `HeadConfig(readout="MyReadout", ...)` in `mace_torch/finetune/multihead.py`.
- **Core touched:** zero — `READOUT_REGISTRY` is populated by decorator; `build_outputs` builds readouts by name from `ModelConfig`. Bias readouts force `mul_ir`; the `linear_irreps(..., bias=)` contract covers this explicitly instead of the legacy's hardcoded `o3.Linear(biases=True)`.
- **Test:** `tests/unit/test_readout_registry.py` (value) + equivariance (`tests/parity/test_equivariance.py` includes the new head if it is in the registry).

### 3.6 A new model (e.g. electrostatics)

- **Extender touches:** `mace_torch/models/mymodel.py` subclassing `MACEModel` (a `MACEBackbone` and `MACEOutputs`, built by `models/build.py`), + `@register_model("MyModel")`. The model registry is planned and not built: today `build` makes `MACEModel` only. Real example: `PolarMACE` lives in `models/electrostatics.py` as just another entry, not as an `extensions.py` bolt-on.
- **Core touched:** zero — `MODEL_REGISTRY` by decorator; `build.py` instantiates via `ModelConfig(model="MyModel")`.
- **Test:** per-model harness in `tests/parity` (fp64 parity vs legacy if a legacy counterpart exists; if brand-new, finite-diff + equivariance + committed goldens).

**Worked example — define and register.** Unlike the first five rows, a new model is **not free** (see
the honest-boundary note below): it subclasses `MACEModel` and may add a model-transform hook. It is
still registered, not patched:

```python
# mace_torch/models/electrostatics.py
from mace_torch.models import MACEModel, register_model

@register_model("MyElectrostatic")                  # decorator registers it; build.py finds it by name
class MyElectrostatic(MACEModel):
    def forward(self, graph):
        output = super().forward(graph)             # outputs(graph, backbone(graph)): a MACEOutput
        # add a k-space / SCF term that depends on positions and cell and couples into the
        # derivative engine — this is why a model is more than a readout (RFC-01 §6b.2)
        return output
```

No entry-point/pip step is shown because a model ships **inside** `mace-torch` (or a package that
depends on it), not as a drop-in kernel/data plugin; the electrostatics solver *inside* it is the part
that is backend-swappable, and that goes through RFC-09, not here.

**Summary of "core files touched by extension": 0 in all 6 cases.** Everything enters via entry_point or registry decorator; the core only defines Protocols/registries.

**Honest boundary.** This holds for the first five rows. A **new model** is different: `MACELES` and `PolarMACE` subclass `ScaleShiftMACE` and override its forward (`mace/modules/extensions.py:78,307`), and `PolarMACE` adds k-space electrostatic energies that depend on positions and cell and couple into the derivative engine. A model is therefore a `MACEModel` subclass, with its `MACEBackbone` and `MACEOutputs`, plus, for electrostatics, a model-transform hook — registered rather than patched, but not free. See RFC-01 §6b.2.

---

## 4. Test strategy by layer

| Layer | What it tests | Depends on | Speed |
|------|-----------|-----------|-----------|
| **Pure unit (core)** | `mace_core/tests`: Clebsch-Gordan, reduced basis, neighbors, `ModelConfig.from_namespace`, observable/canonical registries | numpy only | **fast** (no torch, no GPU) |
| **Backend conformance** | develop's `tests/backends` (and its v1 successor): every `KernelBackend` satisfies the Protocol; fwd+bwd+**double-bwd** == reference; compile with no graph-break | torch + backend | fast (CPU for reference/example) / slow on GPU (cueq/oeq) |
| **Numerical parity** | `tests/parity`: same tiny XYZ via `--engine legacy` and `--engine v1` → energy/forces/stress at fp64 tolerance; oracle = pinned legacy (`develop` at `ORACLE_COMMIT`) in-process | torch + legacy | **fast** on PR (tiny), **slow** on nightly (property/fuzz: PBC, mixed float32/64, high L, empty neighborhood) |
| **Equivariance** | `tests/parity/test_equivariance.py`: rotation/translation/parity of MACEOutputs; energy invariant, forces covariant | torch/jax | fast |
| **CLI E2E contracts** (planned, not wired yet) | develop's `tests/workflows` (65 black-box functions: 54 in `tests/workflows` + 11 in `tests/integrations`), run from the oracle checkout: subprocess to `mace_run_train` with `--engine v1`, returncode + loss-decrease + ASE `get_potential_energy` | subprocess, PYTHONPATH=REPO_ROOT | **slow** (auto-slow) |
| **Goldens** | P0-2/P0-3 (external FM snapshots, network), P0-6 (finite-diff, virial sign PINNED), P0-7 (neighbors/radial/batching) | edit-locked | fast; foundations = network (opt-in) |

Fast/slow split:
- **Every PR (fast, CPU):** unit core + reference/example conformance + tiny parity + equivariance + fitness suite + goldens P0-6/P0-7.
- **Nightly (slow):** property/fuzz parity, cueq/oeq on the GPU vendor jobs (`ci-gpu-mpcdf.yaml`: `-m gpu` on Nvidia, `-m "gpu and not cueq"` on AMD, skip-o-fail `MACE_REQUIRE_CAPS`), network foundations; full-matrix workflows and the real LAMMPS tier stay in develop's nightly.

Reuse of the existing machinery (planned, not wired yet): the E2E harness will be the **65 black-box functions in develop's `tests/workflows` + `integrations/`**, run from the oracle checkout with `--engine v1`, without writing a new E2E test. The capability contract in `tests/conftest.py` (`CAPABILITY_PROBES`, zero-collection guard) is inherited as-is; a new backend enters as a probe+marker.

Multiple oracles for the reduced basis and its pinned order/normalization: `test_reduced_basis.py` compares it against (1) live legacy in-process, (2) cueq round-trip on GPU (alive for one release), (3) committed goldens — before any backend relies on it. This oracle sits on the critical path (RFC-A → CORE-4 → BKD-1): the pinned path order and per-path normalization *are* the on-disk weight format (rfc-01 §2.4.1).

---

## 5. The tree at three migration milestones

The legacy `mace` package, `develop` at `ORACLE_COMMIT`, is the behavioral oracle through Milestones A and B. It is retired capability-by-capability in Milestone C, gated by the hard release requirement that `ORACLE_COMMIT` is deleted before the 1.0 tag.

### Milestone A — packages scaffolded, legacy the only live path

```
ORACLE_COMMIT                 ← develop pinned, legacy suite green there (oracle)
packages/
  mace-core/                  ← installable scaffold, nearly empty (types.py, kernels/registry.py, config/ stubs)
  mace-torch/                 ← installable scaffold, nearly empty
  mace-jax/                   ← empty scaffold
  mace-launcher/              ← OWNS all entry points, default --engine=legacy (zero-change behavior)
tests/
  parity/                     ← in-process legacy-vs-v1 harness (still trivial)
  architecture/               ← first fitness functions + import-linter contract
  golden/                     ← committed reference numbers
.importlinter, ruff+ty pre-commit, audit hook
```
Every capability is `legacy`. Everything goes through `mace.cli.*`. import-linter is green because `packages/` is empty.

### Milestone B — data, kernels, and models complete in `mace_torch`; deployment remains legacy

```
ORACLE_COMMIT                 ← develop pinned; remains the default for non-migrated capabilities
packages/
  mace-core/                  ← complete: clebsch_gordan.reduced_basis with pinned order, observables, config Pydantic, kernels.protocol, neighbors
  mace-torch/
    kernels/ (custom_op) ✓    backends/{reference,cueq,oeq,example} ✓
    nn/ models/ physics/ ✓    data/ (hdf5/lmdb/xyz, no torch_geometric) ✓
    train/ calculators/ ✓     finetune/ (partial)   deploy/ (LAMMPS export remains in legacy)
  mace-jax/                   ← energy+forces parallel, validated against the neutral format
  mace-launcher/              ← default --engine=v1 for energy/forces/stress/data (opt-out); legacy for dipole/polar/LAMMPS
tests/
  parity/                     ← dense: energy+forces+stress+data at fp64, property/fuzz in nightly
  backends/                   ← conformance + double-backward gate (permanent example backend)
  workflows/                  ← running with --engine v1 for what's migrated
```
The legacy package is untouched and continues to serve as the oracle. The 5 `convert_*` CLIs remain alive only for legacy (redundant for v1: single canonical layout).

### Milestone C — capability-by-capability retirement complete, release gate satisfied

```
packages/
  mace-core/   mace-torch/   mace-jax/      ← only live paths; deploy/ with torch.export (or isolated export_adapter)
  (mace-launcher/ deleted at RET-6 — its entry points now live in mace-torch, pointed at mace_torch.cli.*)
tests/
  unit/ backends/ workflows/ extensions/ foundations/ integrations/ parity/ architecture/
    parity/ degraded to frozen goldens (legacy counterparts no longer exist)
  (SINGLE toolchain: ruff+ty+prek; per-package --cov floors)
ORACLE_COMMIT                                ← REMOVED (every capability retired)
```
Retirement order: energy models → data layer → `convert_*` CLIs → dipole/polar → LAMMPS jit → `mace/tools` god-module + launcher legacy branch. The hard release gate blocks the 1.0 tag until `ORACLE_COMMIT` is deleted. The extensibility layer (kernels) is native from the start — `custom_op + register_fake` — and was never deformed by TorchScript.

Once `ORACLE_COMMIT` is deleted, the `mace` name no longer shadows anything, so the container `packages/` may be renamed to `mace/` as a final cosmetic step (**REL-4**) — container directory only; import names stay `mace_core`/`mace_torch`/`mace_jax`. Optional: keeping `packages/` is equally valid (LangChain `libs/`, uv `packages/`).
