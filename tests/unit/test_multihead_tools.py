"""Unit tests for mace/tools/multihead_tools.py.

Covers the pure/offline pieces: HeadConfig construction and defaults,
dict_head_to_dataclass (head-dict overrides vs. args fallbacks + the
missing-train_file error), prepare_default_head with the real arg parser,
and both branches of prepare_pt_head (neither branch downloads anything).

Also covers what generate_pseudolabels_for_configs does to a configuration's
property *weights*, and what it does when a batch fails, both of which need only
a tiny model built in process.

Not covered here (they require network access or a trained foundation model):
assemble_replay_data (downloads replay xyz) and
apply_pseudolabels_to_pt_head_configs (exercised by the finetuning workflow
tests).
"""

import argparse
import builtins
import dataclasses
import os
import time
import urllib.request
from unittest import mock

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import ase.io
from ase import Atoms

from mace import modules, tools
from mace.data.utils import config_from_atoms

from mace.data import KeySpecification
from mace.data.utils import update_keyspec_from_kwargs
from mace.tools import build_default_arg_parser
from mace.tools.torch_tools import default_dtype
from mace.tools.multihead_tools import (
    HeadConfig,
    assemble_replay_data,
    apply_pseudolabels_to_pt_head_configs,
    dict_head_to_dataclass,
    generate_pseudolabels_for_configs,
    prepare_default_head,
    prepare_pt_head,
    pseudolabel_weight,
    select_local_replay_data,
)
from tests.helpers import destroy_process_group, init_gloo_ranks
from tests.unit.test_download_http import Response

# imported after mace, whose torch.load allowlist e3nn needs in spawned ranks
from e3nn import o3


def parse_minimal_args(extra=None):
    """Parse minimal real CLI args and attach key_specification the way
    run_train.run() does before calling the multihead helpers."""
    argv = ["--name", "test", "--train_file", "train.xyz"]
    if extra:
        argv += extra
    args = build_default_arg_parser().parse_args(argv)
    args.key_specification = KeySpecification()
    update_keyspec_from_kwargs(args.key_specification, vars(args))
    return args


# ---------------------------------------------------------------------------
# HeadConfig
# ---------------------------------------------------------------------------


def test_headconfig_is_dataclass_with_minimal_required_fields():
    keyspec = KeySpecification.from_defaults()
    cfg = HeadConfig(head_name="Default", key_specification=keyspec)
    assert dataclasses.is_dataclass(cfg)
    assert cfg.head_name == "Default"
    assert cfg.key_specification is keyspec


def test_headconfig_defaults_are_none():
    cfg = HeadConfig(head_name="h", key_specification=KeySpecification())
    for f in dataclasses.fields(cfg):
        if f.name in ("head_name", "key_specification"):
            continue
        assert getattr(cfg, f.name) is None, f.name


def test_headconfig_stores_optional_fields():
    cfg = HeadConfig(
        head_name="dft",
        key_specification=KeySpecification(),
        train_file="a.xyz",
        valid_file=["b.xyz", "c.xyz"],
        E0s="average",
        valid_fraction=0.2,
        atomic_numbers=[1, 8],
        mean=1.5,
        std=0.5,
        avg_num_neighbors=10.0,
        compute_avg_num_neighbors=False,
        keep_isolated_atoms=True,
    )
    assert cfg.train_file == "a.xyz"
    assert cfg.valid_file == ["b.xyz", "c.xyz"]
    assert cfg.E0s == "average"
    assert cfg.valid_fraction == 0.2
    assert cfg.atomic_numbers == [1, 8]
    assert cfg.mean == 1.5
    assert cfg.std == 0.5
    assert cfg.avg_num_neighbors == 10.0
    assert cfg.compute_avg_num_neighbors is False
    assert cfg.keep_isolated_atoms is True


# ---------------------------------------------------------------------------
# prepare_default_head
# ---------------------------------------------------------------------------


def test_prepare_default_head_single_default_head():
    args = parse_minimal_args()
    heads = prepare_default_head(args)
    assert list(heads.keys()) == ["Default"]
    head = heads["Default"]
    assert head["train_file"] == "train.xyz"
    assert head["valid_file"] == args.valid_file
    assert head["test_file"] == args.test_file
    assert head["test_dir"] == args.test_dir
    assert head["E0s"] == args.E0s
    assert head["statistics_file"] == args.statistics_file
    assert head["valid_fraction"] == args.valid_fraction
    assert head["config_type_weights"] == args.config_type_weights
    assert head["keep_isolated_atoms"] == args.keep_isolated_atoms
    assert head["key_specification"] is args.key_specification
    # arg-parser defaults flow through into the default head keyspec
    assert head["key_specification"].info_keys["energy"] == "REF_energy"
    assert head["key_specification"].arrays_keys["forces"] == "REF_forces"


def test_prepare_default_head_respects_custom_keys():
    args = parse_minimal_args(extra=["--energy_key", "MY_energy"])
    heads = prepare_default_head(args)
    assert heads["Default"]["key_specification"].info_keys["energy"] == "MY_energy"


# ---------------------------------------------------------------------------
# dict_head_to_dataclass
# ---------------------------------------------------------------------------


def test_dict_head_to_dataclass_head_overrides_args():
    args = parse_minimal_args()
    keyspec = KeySpecification.from_defaults()
    head = {
        "train_file": "head_train.xyz",
        "valid_file": "head_valid.xyz",
        "E0s": "average",
        "valid_fraction": 0.25,
        "mean": 2.0,
        "std": 3.0,
        "avg_num_neighbors": 7.0,
        "compute_avg_num_neighbors": False,
        "atomic_numbers": [1, 8],
        "keep_isolated_atoms": True,
        "key_specification": keyspec,
    }
    cfg = dict_head_to_dataclass(head, "dft", args)
    assert isinstance(cfg, HeadConfig)
    assert cfg.head_name == "dft"
    assert cfg.train_file == "head_train.xyz"
    assert cfg.valid_file == "head_valid.xyz"
    assert cfg.E0s == "average"
    assert cfg.valid_fraction == 0.25
    assert cfg.mean == 2.0
    assert cfg.std == 3.0
    assert cfg.avg_num_neighbors == 7.0
    assert cfg.compute_avg_num_neighbors is False
    assert cfg.atomic_numbers == [1, 8]
    assert cfg.keep_isolated_atoms is True
    assert cfg.key_specification is keyspec
    # test_file/test_dir have no args fallback
    assert cfg.test_file is None
    assert cfg.test_dir is None


def test_dict_head_to_dataclass_falls_back_to_args():
    args = parse_minimal_args()
    head = {"key_specification": args.key_specification}
    cfg = dict_head_to_dataclass(head, "Default", args)
    assert cfg.train_file == args.train_file == "train.xyz"
    assert cfg.valid_file == args.valid_file
    assert cfg.E0s == args.E0s
    assert cfg.valid_fraction == args.valid_fraction
    assert cfg.mean == args.mean
    assert cfg.std == args.std
    assert cfg.avg_num_neighbors == args.avg_num_neighbors
    assert cfg.compute_avg_num_neighbors == args.compute_avg_num_neighbors
    assert cfg.keep_isolated_atoms == args.keep_isolated_atoms


def test_dict_head_to_dataclass_missing_train_file_raises():
    args = parse_minimal_args()
    args.train_file = None  # neither the head nor args provide it
    head = {"key_specification": args.key_specification}
    with pytest.raises(ValueError, match="train file is not set"):
        dict_head_to_dataclass(head, "Default", args)


def test_dict_head_to_dataclass_requires_key_specification():
    args = parse_minimal_args()
    with pytest.raises(KeyError):
        dict_head_to_dataclass({"train_file": "x.xyz"}, "Default", args)


# ---------------------------------------------------------------------------
# prepare_pt_head (both branches are offline; no download happens here)
# ---------------------------------------------------------------------------


def test_prepare_pt_head_foundation_mp_branch():
    args = argparse.Namespace(foundation_model="small", pt_train_file=None)
    pt_keyspec = KeySpecification.from_defaults()
    pt_head = prepare_pt_head(args, pt_keyspec, foundation_model_num_neighbours=25.0)
    assert pt_head["train_file"] == "mp"
    assert pt_head["E0s"] == "foundation"
    assert pt_head["statistics_file"] is None
    assert pt_head["avg_num_neighbors"] == 25.0
    assert pt_head["compute_avg_num_neighbors"] is False
    # the MP branch rewrites the pt keyspec to the raw mptraj key names
    assert pt_keyspec.info_keys["energy"] == "energy"
    assert pt_keyspec.info_keys["stress"] == "stress"
    assert pt_keyspec.arrays_keys["forces"] == "forces"
    assert pt_head["key_specification"] is pt_keyspec


def test_prepare_pt_head_mp_branch_triggered_by_pt_train_file():
    args = argparse.Namespace(foundation_model="/some/local.model", pt_train_file="mp")
    pt_head = prepare_pt_head(
        args, KeySpecification.from_defaults(), foundation_model_num_neighbours=30.0
    )
    assert pt_head["train_file"] == "mp"
    assert pt_head["E0s"] == "foundation"


def test_prepare_pt_head_custom_replay_branch():
    args = argparse.Namespace(
        foundation_model="/some/local.model",
        pt_train_file="my_replay.xyz",
        pt_valid_file="my_replay_valid.xyz",
        statistics_file="stats.json",
        valid_fraction=0.15,
        keep_isolated_atoms=True,
    )
    pt_keyspec = KeySpecification.from_defaults()
    pt_head = prepare_pt_head(args, pt_keyspec, foundation_model_num_neighbours=12.5)
    assert pt_head["train_file"] == "my_replay.xyz"
    assert pt_head["valid_file"] == "my_replay_valid.xyz"
    assert pt_head["E0s"] == "foundation"
    assert pt_head["statistics_file"] == "stats.json"
    assert pt_head["valid_fraction"] == 0.15
    assert pt_head["keep_isolated_atoms"] is True
    assert pt_head["avg_num_neighbors"] == 12.5
    assert pt_head["compute_avg_num_neighbors"] is False
    # custom branch must NOT rewrite the keyspec to mptraj keys
    assert pt_keyspec.info_keys["energy"] == "REF_energy"
    assert pt_keyspec.arrays_keys["forces"] == "REF_forces"
    assert pt_head["key_specification"] is pt_keyspec


# ---------------------------------------------------------------------------
# generate_pseudolabels_for_configs: weights, and what a failed batch does
# ---------------------------------------------------------------------------

TABLE = tools.AtomicNumberTable([1, 8])


def _tiny_model():
    return modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("8x0e"),
        MLP_irreps=o3.Irreps("4x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-1.0, -5.0]),
        avg_num_neighbors=4.0,
        atomic_numbers=TABLE.zs,
        correlation=2,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    ).double()


def _configs(count, labelled):
    """`count` waters, with or without the labels a replay file would carry."""
    rng = np.random.default_rng(0)
    keyspec = KeySpecification.from_defaults()
    keyspec.info_keys["energy"] = "REF_energy"
    keyspec.arrays_keys["forces"] = "REF_forces"
    out = []
    for index in range(count):
        atoms = Atoms(
            "H2O",
            positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]],
            cell=[8, 8, 8],
            pbc=True,
        )
        atoms.positions += rng.normal(0, 0.04, (3, 3))
        if labelled:
            atoms.info["REF_energy"] = float(-20 + 0.1 * index)
            atoms.arrays["REF_forces"] = rng.normal(0, 0.1, (3, 3))
        out.append(config_from_atoms(atoms, key_specification=keyspec))
    return out


def _generate(configs, model=None, batch_size=4):
    """The graph is built from the process default dtype, so scope it: a float64
    model against a float32 graph fails every batch."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return generate_pseudolabels_for_configs(
            model=model if model is not None else _tiny_model(),
            configs=configs,
            z_table=TABLE,
            r_max=4.0,
            device=torch.device("cpu"),
            batch_size=batch_size,
        )
    finally:
        torch.set_default_dtype(previous)


def test_pseudolabel_weight_is_a_floor_not_an_assignment():
    config = _configs(1, labelled=True)[0]
    config.property_weights["energy"] = 0.25
    config.property_weights["forces"] = 0.0

    assert pseudolabel_weight(config, "energy") == 0.25
    assert pseudolabel_weight(config, "forces") == 1.0
    assert pseudolabel_weight(config, "never_set") == 1.0


def test_labels_generated_for_an_unlabelled_set_carry_a_usable_weight():
    """The defect this closes: an unlabelled replay file arrives with every
    weight at zero, so the head trained on nothing and reported a loss of
    exactly zero with no error metrics -- indistinguishable from a perfect fit.
    """
    out = _generate(_configs(8, labelled=False))

    for config in out:
        assert config.properties["energy"] is not None
        assert config.property_weights["energy"] > 0.0
        assert config.property_weights["forces"] > 0.0


def test_a_deliberate_weight_survives_pseudolabelling():
    configs = _configs(8, labelled=True)
    for config in configs:
        config.property_weights["energy"] = 0.25

    out = _generate(configs)

    assert all(config.property_weights["energy"] == 0.25 for config in out)


def test_a_failed_batch_refuses_rather_than_mixing_label_provenance():
    """It used to substitute the file's own labels for the failed batch and
    carry on, so one call could return a set with two levels of theory in it and
    nothing to say which configurations had which."""
    model = _tiny_model()
    calls = {"n": 0}
    real_forward = model.forward

    def fail_on_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated transient failure")
        return real_forward(*args, **kwargs)

    model.forward = fail_on_second

    with pytest.raises(RuntimeError, match="batch 2 of 3"):
        _generate(_configs(12, labelled=True), model=model)


def _flaky(model, fail_on_call):
    """Make `model.forward` raise on the nth call, as a transient failure would."""
    calls = {"n": 0}
    real_forward = model.forward

    def forward(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == fail_on_call:
            raise RuntimeError("simulated transient failure")
        return real_forward(*args, **kwargs)

    model.forward = forward
    return model


def test_a_failure_hands_the_model_back_with_its_gradients_intact():
    """The model belongs to the caller. Pseudolabelling clears `requires_grad` on
    every parameter and must put it back even when it leaves early, which it now
    can -- the raise is a non-local exit past the restore."""
    model = _tiny_model()
    before = {name: p.requires_grad for name, p in model.named_parameters()}
    assert any(before.values()), "nothing to restore, so the test proves nothing"

    with pytest.raises(RuntimeError):
        _generate(_configs(12, labelled=True), model=_flaky(model, fail_on_call=2))

    after = {name: p.requires_grad for name, p in model.named_parameters()}
    assert after == before


def _pt_head_config(train, valid):
    collections = dataclasses.make_dataclass("C", ["train", "valid"])(train, valid)
    return HeadConfig(
        head_name="pt_head",
        train_file=["unused.xyz"],
        key_specification=KeySpecification.from_defaults(),
        collections=collections,
    )


def test_a_failure_on_valid_leaves_both_splits_on_their_original_labels():
    """Train used to be replaced as soon as it succeeded, so a failure on valid
    left train relabelled and valid not, while the caller was told nothing had
    changed. Either both splits move or neither does."""
    train = _configs(8, labelled=True)
    valid = _configs(8, labelled=True)
    config = _pt_head_config(train, valid)
    train_before = [c.properties["energy"] for c in train]
    valid_before = [c.properties["energy"] for c in valid]

    model = _tiny_model()
    # 8 configs at batch_size 4 is two batches for train, so the third call is
    # the first batch of valid
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ok = apply_pseudolabels_to_pt_head_configs(
            foundation_model=_flaky(model, fail_on_call=3),
            pt_head_config=config,
            r_max=4.0,
            device=torch.device("cpu"),
            batch_size=4,
        )
    finally:
        torch.set_default_dtype(previous)

    assert ok is False
    assert [c.properties["energy"] for c in config.collections.train] == train_before
    assert [c.properties["energy"] for c in config.collections.valid] == valid_before


# ---------------------------------------------------------------------------
# --pseudolabel_replay_compute_stress
# ---------------------------------------------------------------------------


def _generate_with_stress(configs, force_stress, batch_size=4):
    # float64 because the model is: `AtomicData` reads the process-wide default,
    # and a float32 batch against float64 weights fails inside the first linear.
    with default_dtype(torch.float64):
        return generate_pseudolabels_for_configs(
            model=_tiny_model(),
            configs=configs,
            z_table=TABLE,
            r_max=4.0,
            device=torch.device("cpu"),
            batch_size=batch_size,
            force_stress=force_stress,
        )


def test_a_stress_pseudolabel_is_not_invented_by_default():
    """The rule the flag overrides: a configuration that arrived without stress
    keeps arriving without it, so replay data does not gain a label the original
    dataset never had."""
    configs = _configs(2, labelled=True)
    for config in configs:
        config.properties.pop("stress", None)

    relabelled = _generate_with_stress(configs, force_stress=False)

    assert relabelled
    assert all("stress" not in c.properties for c in relabelled)


def test_forcing_it_adds_the_stress_the_model_predicts():
    """`--pseudolabel_replay_compute_stress`. The model computes a stress either
    way; the flag decides whether it is written onto configurations that had
    none, which is the difference between replaying the dataset and replaying the
    model."""
    configs = _configs(2, labelled=True)
    for config in configs:
        config.properties.pop("stress", None)

    relabelled = _generate_with_stress(configs, force_stress=True)

    assert relabelled
    assert all("stress" in c.properties for c in relabelled)
    assert all(
        c.property_weights.get("stress", 0.0) > 0.0 for c in relabelled
    ), "a written label needs a weight, or the loss ignores it"


# ---------------------------------------------------------------------------
# --weight_pt_head
# ---------------------------------------------------------------------------
#
# The flag sets the loss weight every replay configuration carries. It reaches
# the data through `assemble_replay_data` -> `SelectionSettings.weight_pt` ->
# `_write_metadata`, and only on the branch that downloads a named replay set:
# a `--pt_train_file` given by hand is used as it stands. That branch is
# reachable offline anyway, because it skips the download when the cache already
# holds the file, which is what these tests exploit -- no network, and the real
# selection code runs.


REPLAY_CACHE_NAMES = {"mp": "mp_traj_combinedxyz"}


def _seed_replay_cache(tmp_path, monkeypatch, name="mp", count=6):
    """Put a replay set where the downloader looks, so it does not download."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cached = tools.utils.get_cache_dir() / REPLAY_CACHE_NAMES[name]
    cached.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(3)
    atoms_list = []
    for index in range(count):
        atoms = Atoms(
            "H2O",
            positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]],
            cell=[8, 8, 8],
            pbc=True,
        )
        atoms.info["REF_energy"] = float(rng.normal())
        atoms.info["config_type"] = f"replay_{index}"
        atoms.arrays["REF_forces"] = rng.normal(size=(3, 3))
        atoms_list.append(atoms)
    ase.io.write(cached, atoms_list, format="extxyz")
    return cached


def _assemble_replay(work_dir, extra=None):
    # `--num_samples_pt` defaults to 10000, and asking a six-structure cache for
    # that many fails before any weight is written.
    args = parse_minimal_args(["--num_samples_pt", "4"] + list(extra or []))
    args.work_dir = str(work_dir)
    head_config_pt = prepare_pt_head(
        args, args.key_specification, foundation_model_num_neighbours=8.0
    )
    config = dict_head_to_dataclass(head_config_pt, "pt_head", args)
    return assemble_replay_data("mp", args, config, tag="tagged")


def _replay(tmp_path, monkeypatch, extra=None):
    """Run `assemble_replay_data` in `tmp_path` and read back what it wrote.

    It writes `mp_finetuning-<tag>.xyz` into the working directory, so the test
    has to own the working directory.
    """
    _seed_replay_cache(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    _assemble_replay(tmp_path, extra)

    written = ase.io.read(tmp_path / "mp_finetuning-tagged.xyz", index=":")
    assert written, "the selection wrote no replay configurations"
    return written


def test_the_replay_weight_defaults_to_one(tmp_path, monkeypatch):
    written = _replay(tmp_path, monkeypatch)

    assert {atoms.info["config_weight"] for atoms in written} == {1.0}


def test_weight_pt_head_is_the_weight_every_replay_config_carries(
    tmp_path, monkeypatch
):
    """`--weight_pt_head` is how the replay head's pull on the loss is tuned
    against the new head's, and it is per configuration rather than per head:
    the number lands in `config_weight` on every selected structure."""
    written = _replay(tmp_path, monkeypatch, ["--weight_pt_head", "0.25"])

    assert {atoms.info["config_weight"] for atoms in written} == {0.25}


def test_the_replay_configs_are_tagged_as_the_pretraining_head(tmp_path, monkeypatch):
    """The weight only means something alongside the head it weighs, and both
    are written by the same call."""
    written = _replay(tmp_path, monkeypatch)

    assert {atoms.info["head"] for atoms in written} == {"pbe_mp"}
    assert {atoms.info["pretrained"] for atoms in written} == {True}


@pytest.mark.parametrize(
    ("content_type", "cause"),
    [("application/octet-stream", "timed out"), ("text/html", "check the URL")],
)
def test_a_failed_replay_download_caches_nothing(
    tmp_path, monkeypatch, content_type, cause
):
    """An interrupted or HTML replay download leaves no file for later runs to reuse."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    response = Response(b"<html>not a replay set</html>", content_type)
    response.read = mock.Mock(side_effect=[b"partial", TimeoutError("timed out")])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: response)

    with pytest.raises(RuntimeError, match=f"download failed: .*{cause}"):
        _assemble_replay(tmp_path)
    assert os.listdir(tools.utils.get_cache_dir()) == []


def _replay_on_rank(rank, init_method, work_dir):
    init_gloo_ranks(rank, init_method)
    os.chdir(work_dir)
    try:
        real_open, written = builtins.open, []

        def slow_recording_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax"):
                written.append(os.path.basename(str(file)))
                time.sleep(1)  # a rank that reads before rank 0 is done fails
            return real_open(file, mode, *args, **kwargs)

        with mock.patch.object(builtins, "open", slow_recording_open):
            collections = _assemble_replay(work_dir, ["--num_samples_pt", "100"])
    finally:
        destroy_process_group()
    if rank == 0:
        assert "mp_finetuning-tagged.xyz" in written, written
        assert any("valid_indices" in name for name in written), written
    else:
        assert written == [], f"rank {rank} wrote {written}"
    assert (len(collections.train), len(collections.valid)) == (90, 10)


def test_replay_data_is_selected_on_rank_zero_and_read_by_all(tmp_path, monkeypatch):
    """Only rank 0 writes the replay selection and valid indices, the others read them."""
    _seed_replay_cache(tmp_path, monkeypatch, count=110)
    mp.spawn(
        _replay_on_rank, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2
    )


# ---------------------------------------------------------------------------
# select_local_replay_data
# ---------------------------------------------------------------------------


def _write_local_replay(path, formulas, seed=7):
    rng = np.random.default_rng(seed)
    atoms_list = []
    for index, formula in enumerate(formulas):
        atoms = Atoms(formula, cell=[8, 8, 8], pbc=True)
        n_atoms = len(atoms)
        atoms.positions = np.arange(n_atoms * 3, dtype=float).reshape(n_atoms, 3) * 0.4
        atoms.positions += rng.normal(0.0, 0.03, size=atoms.positions.shape)
        atoms.info["REF_energy"] = float(-5.0 - 0.1 * index)
        atoms.info["config_type"] = f"local_{index}_{formula}"
        atoms.arrays["REF_forces"] = rng.normal(0.0, 0.05, size=(n_atoms, 3))
        atoms_list.append(atoms)
    ase.io.write(path, atoms_list, format="extxyz")
    return atoms_list


def _run_local_replay(
    tmp_path,
    train_files,
    extra=None,
    *,
    tag="local",
    configs_ft=None,
    model_foundation=None,
):
    args = parse_minimal_args(["--work_dir", str(tmp_path)] + list(extra or []))
    pt_head = prepare_pt_head(
        args, args.key_specification, foundation_model_num_neighbours=8.0
    )
    pt_head["train_file"] = list(train_files)
    head_config = dict_head_to_dataclass(pt_head, "pt_head", args)
    out = select_local_replay_data(
        list(train_files),
        args,
        head_config,
        tag=tag,
        configs_ft=configs_ft,
        model_foundation=model_foundation,
    )
    return out, head_config


def test_select_local_replay_noop_leaves_source_files_untouched(tmp_path):
    """When neither --num_samples_pt nor --filter_type_pt is requested,
    local replay files pass straight through without creating a subset file."""
    replay_path = tmp_path / "replay.xyz"
    _write_local_replay(replay_path, ["H2O"] * 5)

    out, head_config = _run_local_replay(tmp_path, [str(replay_path)])

    assert out == [str(replay_path)]
    assert head_config.train_file == [str(replay_path)]
    assert not (tmp_path / "pt_finetuning-local.xyz").exists()


@pytest.mark.parametrize("subselect_pt", ["random", "fps"])
def test_select_local_replay_subsamples_deterministically_without_modifying_input(
    tmp_path, subselect_pt
):
    replay_path = tmp_path / "replay.xyz"
    _write_local_replay(replay_path, ["H2O"] * 8)
    source_bytes = replay_path.read_bytes()

    with default_dtype(torch.float64):
        model = _tiny_model() if subselect_pt == "fps" else None
        out1, head_config = _run_local_replay(
            tmp_path,
            [str(replay_path)],
            [
                "--num_samples_pt",
                "4",
                "--subselect_pt",
                subselect_pt,
                "--weight_pt_head",
                "0.5",
                "--seed",
                "13",
            ],
            tag="run1",
            model_foundation=model,
        )
        selected1 = ase.io.read(out1[0], index=":")

        out2, _ = _run_local_replay(
            tmp_path,
            [str(replay_path)],
            [
                "--num_samples_pt",
                "4",
                "--subselect_pt",
                subselect_pt,
                "--weight_pt_head",
                "0.5",
                "--seed",
                "13",
            ],
            tag="run2",
            model_foundation=model,
        )
        selected2 = ase.io.read(out2[0], index=":")

    assert len(selected1) == 4
    assert head_config.train_file == out1
    assert [a.info["config_type"] for a in selected1] == [
        a.info["config_type"] for a in selected2
    ]
    assert all("config_weight" not in a.info for a in selected1)
    assert replay_path.read_bytes() == source_bytes
    if subselect_pt == "fps":
        assert (tmp_path / "pt_finetuning-run1_descriptors.npy").exists()


@pytest.mark.parametrize("num_samples_pt", ["6", "3"])
def test_select_local_replay_keeps_the_config_weight_of_the_file(
    tmp_path, num_samples_pt
):
    """Requesting a selection changes which configurations are kept, never
    their weight: the pass-through path keeps the file's config_weight, so the
    selected subset keeps it too, and --weight_pt_head does not replace it."""
    replay_path = tmp_path / "replay.xyz"
    atoms_list = _write_local_replay(replay_path, ["H2O"] * 6)
    weights = {}
    for index, atoms in enumerate(atoms_list):
        if index % 2 == 0:
            atoms.info["config_weight"] = 3.0 + index
        weights[atoms.info["config_type"]] = atoms.info.get("config_weight")
    ase.io.write(replay_path, atoms_list, format="extxyz")

    out, _ = _run_local_replay(
        tmp_path,
        [str(replay_path)],
        ["--num_samples_pt", num_samples_pt, "--weight_pt_head", "0.5"],
    )
    selected = ase.io.read(out[0], index=":")

    assert len(selected) == int(num_samples_pt)
    for atoms in selected:
        assert atoms.info.get("config_weight") == weights[atoms.info["config_type"]]


@pytest.mark.parametrize(
    ("filter_type", "expected_formulas"),
    [
        ("combinations", {"H2", "O2", "H2O"}),
        ("exclusive", {"H2O"}),
        ("inclusive", {"H2O", "CH2O"}),
    ],
)
def test_select_local_replay_filtering_modes_and_source_inference(
    tmp_path, filter_type, expected_formulas
):
    replay_path = tmp_path / "replay_mixed.xyz"
    ft_path = tmp_path / "ft_water.xyz"
    _write_local_replay(replay_path, ["H2", "O2", "H2O", "CO", "CH2O"])
    _write_local_replay(ft_path, ["H2O"])

    # Filter elements via --atomic_numbers (no num_samples_pt: keep all matches)
    out, _ = _run_local_replay(
        tmp_path,
        [str(replay_path)],
        ["--filter_type_pt", filter_type, "--atomic_numbers", "[1, 8]"],
        tag=f"z_{filter_type}",
    )
    selected = ase.io.read(out[0], index=":")
    assert {a.get_chemical_formula() for a in selected} == expected_formulas

    # Filter elements inferred from fine-tuning configs when --atomic_numbers is omitted
    out_ft, _ = _run_local_replay(
        tmp_path,
        [str(replay_path)],
        ["--filter_type_pt", filter_type],
        tag=f"ft_{filter_type}",
        configs_ft=[str(ft_path)],
    )
    selected_ft = ase.io.read(out_ft[0], index=":")
    assert {a.get_chemical_formula() for a in selected_ft} == expected_formulas


def test_select_local_replay_padding_and_multi_file_inputs(tmp_path):
    file_a = tmp_path / "part_a.xyz"
    file_b = tmp_path / "part_b.xyz"
    _write_local_replay(file_a, ["H2O", "CO2", "CH4"])
    _write_local_replay(file_b, ["CO", "N2", "NH3"])

    out, _ = _run_local_replay(
        tmp_path,
        [str(file_a), str(file_b)],
        [
            "--num_samples_pt",
            "4",
            "--filter_type_pt",
            "exclusive",
            "--atomic_numbers",
            "[1, 8]",
        ],
        tag="multi",
    )
    selected = ase.io.read(out[0], index=":")
    assert len(selected) == 4
    assert any(a.get_chemical_formula() == "H2O" for a in selected)


def _local_replay_on_rank(rank, init_method, work_dir, replay_path):
    init_gloo_ranks(rank, init_method)
    try:
        real_open, written = builtins.open, []

        def recording_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax"):
                written.append(os.path.basename(str(file)))
            return real_open(file, mode, *args, **kwargs)

        with mock.patch.object(builtins, "open", recording_open):
            out, head_config = _run_local_replay(
                work_dir,
                [replay_path],
                ["--num_samples_pt", "4", "--subselect_pt", "random", "--seed", "11"],
                tag="ddp",
            )
    finally:
        destroy_process_group()
    if rank == 0:
        assert "pt_finetuning-ddp.xyz" in written, written
    else:
        assert written == [], f"rank {rank} wrote {written}"
    assert head_config.train_file == out
    assert len(ase.io.read(out[0], index=":")) == 4


def test_select_local_replay_runs_on_rank_zero_only(tmp_path):
    replay_path = tmp_path / "replay_ddp.xyz"
    _write_local_replay(replay_path, ["H2O"] * 8)
    mp.spawn(
        _local_replay_on_rank,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path), str(replay_path)),
        nprocs=2,
    )
