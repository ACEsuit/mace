# Rewriting `run_train`: from a 1,090-line `run(args)` to a staged pipeline

**Status:** design note · **Expands:** the Phase 3 tickets **CFG-1** (config schema), **TRN-1**
(staged pipeline + explicit loop), **TRN-2/3/4** (losses, dataloaders, checkpoint/DDP) and
**CLI-1** (`mace train`) for the training driver specifically. **Companions:**
[`plan.md`](plan.md) §4 (Phase 3), the [ticket board](https://github.com/orgs/ACEsuit/projects/2), roadmap Ch. 6/9.

This is a design note, not a new decision surface. The staged-pipeline direction is already
decided (roadmap Ch. 6, plan Phase 3); this doc pins *how* it lands for `run_train`, block by
block, so TRN-1/CFG-1 are writable without re-deriving the mapping. Behavior is pinned by **P0-5**
(E2E CLI contracts) and **PAR-1** (in-process parity vs frozen legacy); the rewrite reproduces
numbers, not structure.

## 1. The mess, concretely

`mace/cli/run_train.py` is **1,181 lines**; `run(args)` is a single function spanning lines
**88→1181** (~1,090 lines — the roadmap's headline number). Measured properties of that function,
all on frozen `mace/` (read in place, never edited):

- **The argparse `Namespace` is the data model.** `run()` reads **71 distinct `args.*`
  attributes** and **mutates `args` in place in ~25 sites** — the namespace is both input and
  scratch state. Examples (absolute line numbers):
  - `args.heads = prepare_default_head(args)` (`:237`), `args.r_max = model_foundation.r_max...`
    (`:187`), `args.loss = "universal"` (`:383`), `args.enable_oeq = False` (`:797`),
    `args.avg_num_neighbors = get_avg_num_neighbors(...)` (`:752`).
  - Foundation-model presets silently overwrite user inputs: `args.lr = 0.0001`,
    `args.ema = True`, `args.ema_decay = 0.99999` (`:208-210`).
- **Model identity is a string that rewrites the observable set.** `:536-573` branches on
  `args.model == "AtomicDipolesMACE" | "AtomicDielectricMACE" | "EnergyDipolesMACE" | "PolarMACE"`
  and sets six `args.compute_*` booleans by hand per class. Adding an output means editing this
  ladder.
- **Everything is interleaved in one scope.** Foundation-model resolution → head prep → data
  loading (xyz / h5 / aselmdb branching, ASE-vs-non-ASE file splitting) → z-table → atomic
  energies / E0s (multiple branches incl. foundation, estimated, padding) → pseudolabels →
  dataloaders → `configure_model` → cueq/oeq conversion → optimizer/scheduler → SWA/stage-two →
  EMA → checkpoint resume → `tools.train(...)`. No stage boundary; a change in E0 handling sits
  next to a change in the optimizer.
- **The parser matches.** `mace/tools/arg_parser.py` is **1,316 lines** of untyped flags, config
  lives only as an optional `configargparse` YAML path.

The failure mode this produces: no place to validate before running, no typed contract between
"what data do we have" and "what model do we build", and foundation-model/fine-tuning logic
smeared across the whole function instead of isolated.

## 2. Target: three stages with typed boundaries

Roadmap Ch. 6 / TRN-1. `run()` becomes an **orchestrator of ~40 lines** that wires three stages;
the argparse namespace never crosses a stage boundary. Each stage takes and returns a typed object
(Pydantic / dataclass, defined in `mace_core` where it holds no framework object):

```
TrainingConfig ──▶ load_data_bundle ──▶ DataBundle ──▶ model_stage ──▶ MACEModel ──▶ train ──▶ checkpoint path
 mace_core.config   mace_core.stages    mace_core.stages  mace_torch.stages              mace_torch.train
```

The data stage lives in `mace_core` (it reads files and measures statistics, framework-free); the
model stage, `build` and `train` live in `mace_torch`, since they make tensors. The rule is the
package's: `mace_core` holds what needs no framework (the config, the data stage, `ModelConstants`),
and a framework package holds what makes tensors or modules.

- **`TrainingConfig` (CFG-1, CORE-2).** One Pydantic object with `model / data / loss /
  optimizer / loop / runtime` sections; config-file-first (TOML/YAML/JSON) with dotted CLI
  overrides; unknown keys are hard errors. All defaults filled and **saved into model metadata**
  (mandatory for every model, plan flag #10). The schedule and fine-tuning sections arrive with
  their tickets. An `initial_model` section says which model the run starts from: a new one
  (`new`), whose weights are drawn with `runtime.seed` and whose isolated-atom energies come from
  its `e0s`, one entry per head, or the one a checkpoint holds (`checkpoint`), energies included.
  It is not part of `model`, which describes the architecture and is what a checkpoint records. v1 does
  not read the legacy command line: it reaches the legacy features through its own config
  sections, and `tests/golden/feature_inventory.md` lists which features it keeps.
- **`load_data_bundle` → `DataBundle`.** Owns everything from §1's data block: backends yield
  `Configuration`s (RFC-05), the split, the element table, **E0 resolution as a typed union** (`E0sTable`, `E0sAverage`; RFC-07, replacing
  the six stringly-typed `--E0s` paths and their silent fallbacks), statistics (avg neighbors,
  mean/std) via the single `mace_core` implementation. `load_data_bundle` opens and splits the files
  and collects the elements. `measure_constants(model, e0s, bundle)` measures everything a new model
  takes from the data into one frozen record (`ModelConstants`: the elements, the average
  neighbour count, each head's E0s, scale and shift, and each standardized input's mean and
  standard deviation). A model from a checkpoint holds its own, so a resumed run measures nothing.
  The stage builds no graphs: graph building and
  collation sit in the training loop's loaders, once above the backend (RFC-03), since their
  layout comes from the built model's element table. Later, pseudolabel generation is a
  **callable stage** here (RFC-06, FT-2), not `requires_grad` juggling welded into training.
- **`model_stage` → `MACEModel`.** One `match` on `initial_model`: `measure_constants`, `build` and
  `initialize_model_weights` for a new model, or `load` for the model a checkpoint holds. A checkpoint whose model
  section is not the run's is refused, naming the keys.
- **`build(config, constants, *, backend, dtypes)` → `MACEModel`.** The successor to
  `configure_model`: the model section and the `ModelConstants` → a `MACEBackbone` +
  `MACEOutputs`. It resolves and recomputes nothing. `load(config, state, *, backend, dtypes)`
  is `build` for the state's elements with neutral constants, followed by the state.
  **Observables are declared, not hand-set**: the `args.compute_*` ladder (§1) disappears;
  declaring `energy, forces, dipole` in config creates the heads (ARCH-3, CORE-1). Backend
  dispatch resolves once, before the build (RFC-01); the in-place cueq/oeq conversion goes away.
- **`train` → checkpoint path.** It takes the loaders, the loss and the optimizer its caller
  assembles, so a later ticket replaces an argument rather than the signature. Today an explicit
  train/validate/checkpoint loop; later an **explicit train/validate/checkpoint/EMA/stage-two loop**
  (a few hundred readable lines, no Lightning, reproducible by a power user), losses composed from
  observable specs (TRN-2), multi-dataloader balancing (TRN-3), checkpoint/resume on
  **safetensors** + DDP (TRN-4). Fine-tuning is not a special case: replay vs real head differ
  only in their data source (FT-1).

## 3. Responsibility map (current `run()` block → v1 destination)

| Current `run()` responsibility (frozen `mace/`) | v1 home | Ticket |
|---|---|---|
| Parse + mutate `args` namespace | `TrainingConfig` (immutable, validated), read from a config file with dotted overrides | CFG-1, CORE-2 |
| Foundation-model resolution + preset overrides (`:187-210`) | a fine-tuning config section + `build`; presets are declared defaults, never silent mutations | CFG-1, FT-1 |
| Head prep / multihead / `pt_head` (`:226-237`) | typed head configs; replay head = same interface, different source | FT-1 |
| Data loading, xyz/h5/aselmdb + ASE-file splitting (`:248-660`) | `load_data_bundle`; backends yield `Configuration` (RFC-05), graph build once (RFC-03) | DATA-1/2/3 |
| z-table + atomic energies + E0s + padding (`:329-495`) | `E0sTable` / `E0sAverage` + `resolve_e0s`; silent fallbacks become hard errors | RFC-07, CFG-1 |
| Pseudolabels (`:595`) | callable `generate_pseudolabels` stage, rank-0, persisted artifact | RFC-06, FT-2 |
| `args.compute_*` set by model-class string (`:536-573`) | declarative observables → automatic heads | CORE-1, ARCH-3 |
| `configure_model` (`:755`) | `build` (model section + `ModelConstants` → `MACEModel`); `load` for a saved state | TRN-1, ARCH-2/3 |
| cueq/oeq in-place conversion (`:806`) | backend resolved once before the build; no conversion CLIs | RFC-01, BKD-1/3 |
| optimizer / LRScheduler / SWA / EMA / resume (`:780-890`) | `train` setup, per-stage schedules | TRN-1/2 |
| `tools.train(...)` + checkpoint + save (`:942…`) | explicit loop, safetensors checkpoint, resolved-config metadata | TRN-1/4 |

## 4. Coexistence and how it ships

- **Launcher (INF-2).** `mace_run_train` is owned by `mace-launcher`; `--engine legacy` (default)
  calls the frozen `mace.cli.run_train:run` **byte-identically**; `--engine v1` calls
  `mace_torch.cli.run_train`. Day-one behavior is unchanged.
- **CLI-1** exposes it as `mace train` over the v1 config file with dotted overrides. The
  black-box workflow tests that cover inventory features are written again as v1 configs.
- **Gate (GATE-3).** `mace train --engine v1` on the tiny task reaches legacy-comparable
  loss/errors (`tiny_scaleshift_training_errors.json`), reinforced by PAR-1's single-step gradient
  parity. The default flips to `v1` only when parity is green; legacy stays as the oracle until
  RET-1 deletes it.

## 5. Out of scope / open

- **Not this doc:** which inventory feature each config field carries (each training ticket adds
  its own, driven by the P0-0 inventory), the derivative engine seam (ARCH-4), the loss algebra
  (P0-6/TRN-2).
- **CLI surface reduction** (eval/plot/active-learning, marked REVIEW in the inventory) is decided
  in the broader CLI redesign, not here — this note only covers the training driver.
- **Decided:** `build` returns `MACEModel` and `train` a checkpoint path, rather than the
  `BuiltModel` and `TrainedModel` the plan named. The data stage measures each head's statistics
  once, for a new model, and resolves them into the `ModelConstants` that `build` reads.