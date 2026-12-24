"""The shard and LMDB backends keep the dataset contract.

Each backend runs the shared harness on a tiny fixture, then the parts the
harness leaves to the format: a corrupt source raises naming it and the
index, the read options follow the table each format is specified by, and an
unlabelled source is refused at open unless labels are not required.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest
from mace_core.data import (
    Configuration,
    DataBackendError,
    KeySpecification,
    open_dataset,
)
from mace_core.data.backend import ReadOptions
from mace_core.data.conformance import _same, check_data_backend
from mace_core_shard_fixtures import (
    KEY_SPEC,
    READ_OPTIONS,
    configuration,
    configurations,
    needs_lmdb,
    write_dataset,
    write_lmdb_source,
    write_prepared,
)


def _prepared(tmp_path) -> tuple[str, str, int]:
    return str(write_prepared(tmp_path)), "hdf5", 5


def _lmdb(tmp_path) -> tuple[str, str, int]:
    return write_lmdb_source(tmp_path), "lmdb", 9


SOURCES = {
    "hdf5": _prepared,
    "lmdb": _lmdb,
}


@pytest.fixture(
    params=[
        pytest.param(name, marks=[needs_lmdb] if name == "lmdb" else [])
        for name in sorted(SOURCES)
    ]
)
def source(request, tmp_path) -> tuple[str, str, int]:
    return SOURCES[request.param](tmp_path)


def _open(path: str, name: str, **options):
    return open_dataset(path, format=name, key_spec=KEY_SPEC, **options)


def test_every_backend_keeps_the_contract(source):
    path, name, length = source
    check_data_backend(_open(path, name, head="pbe"), expected_length=length)


def test_every_backend_yields_configurations_with_the_head_it_was_opened_for(source):
    path, name, _ = source
    backend = _open(path, name, head="pbe")
    for structure in backend.iter_range():
        assert isinstance(structure, Configuration)
        assert structure.head == "pbe"
        assert set(structure.properties) == set(KEY_SPEC.property_names())
        assert structure.is_labelled("energy")


def test_two_backends_on_one_source_read_side_by_side(source):
    """Two openings of one dataset read independently; for LMDB, which refuses
    to open a file twice in a process, they share one environment."""
    path, name, _ = source
    one, two = _open(path, name), _open(path, name)
    assert np.array_equal(one[1].positions, two[1].positions)


def _read_in_child(backend, index, queue) -> None:
    """Read ``index`` and report it with how many files the read opened, as
    counted at the two libraries' open calls."""
    opened = []
    openers = [(h5py, "File")]
    if sys.modules.get("lmdb") is not None:
        openers.append((sys.modules["lmdb"], "open"))
    for module, name in openers:
        original = getattr(module, name)

        def counted(*args, _original=original, **kwargs):
            opened.append(args[0] if args else kwargs)
            return _original(*args, **kwargs)

        setattr(module, name, counted)
    try:
        queue.put((np.asarray(backend[index].positions).tolist(), len(opened)))
    except Exception as error:  # the parent asserts on what the child hit
        queue.put((repr(error), len(opened)))


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="the platform cannot fork",
)
def test_a_forked_worker_reads_through_files_of_its_own(source):
    """A loader worker on Linux is a fork of a process that has already read,
    and inherits its open files, which neither libhdf5 nor LMDB supports
    using across a fork. The child reads what the parent read, and has to
    open the file again rather than read through the inherited handle."""
    path, name, _ = source
    backend = _open(path, name)
    expected = np.asarray(backend[0].positions).tolist()
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_read_in_child, args=(backend, 0, queue))
    child.start()
    read, opened = queue.get(timeout=60)
    child.join()
    assert read == expected, read
    assert opened >= 1, "the child read through the file its parent opened"


def test_threads_reading_one_backend_read_what_one_thread_reads(source):
    """The file cache hands every thread the same open file. Reads through it
    from several threads at once return the structures a single reader gets,
    whether by index or by range."""
    path, name, _ = source
    backend = _open(path, name)
    expected = list(backend.iter_range())
    order = [index % len(backend) for index in range(0, 7 * 200, 7)]
    with ThreadPoolExecutor(8) as pool:
        by_index = list(pool.map(backend.__getitem__, order))
        by_range = list(pool.map(lambda _: list(backend.iter_range()), range(16)))
    assert all(
        _same(read, expected[index])
        for read, index in zip(by_index, order, strict=True)
    )
    assert all(
        len(read) == len(expected) and all(map(_same, read, expected))
        for read in by_range
    )


def test_no_backend_imports_a_framework(source):
    path, name, _ = source
    probe = (
        "import json, sys, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "from mace_core.data import KeySpecification, open_dataset\n"
        "spec = KeySpecification.from_defaults()\n"
        "spec.add_embedding_features({'label': {'per': 'graph'}})\n"
        f"backend = open_dataset({path!r}, format={name!r}, key_spec=spec)\n"
        "list(backend.iter_range())\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert not modules & {"torch", "jax", "jaxlib", "mace"}


# A corrupt entry, per format. Each names the file and the index it failed at.


def test_a_v2_shard_that_is_not_hdf5_raises_naming_it(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / "train_2.h5").write_bytes(b"not an hdf5 file")
    backend = _open(str(directory), "hdf5")
    with pytest.raises(
        DataBackendError, match=r"train_2\.h5' cannot be read: OSError.*signature"
    ) as error:
        list(backend.iter_range())
    assert error.value.index == 4


def test_a_missing_v2_shard_is_an_error_at_open(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / "train_1.h5").unlink()
    with pytest.raises(DataBackendError, match=r"train_1.h5.*does not exist"):
        _open(str(directory), "hdf5")


# The read options, per the table every shard and LMDB backend follows.


@pytest.mark.parametrize(
    "read_options",
    [
        ReadOptions(config_type_weights={"type0": 3.0}),
        READ_OPTIONS.model_copy(update={"keep_isolated_atoms": True}),
    ],
    ids=["other weights", "isolated atoms kept"],
)
def test_the_hdf5_format_refuses_read_options_it_was_not_prepared_with(
    tmp_path, read_options
):
    with pytest.raises(DataBackendError, match=r"read_options \(prepared with"):
        _open(str(write_prepared(tmp_path)), "hdf5", read_options=read_options)


@pytest.mark.parametrize(
    "read_options", [ReadOptions(), READ_OPTIONS], ids=["defaults", "prepared"]
)
def test_the_hdf5_format_takes_the_default_and_the_prepared_read_options(
    tmp_path, read_options
):
    path = str(write_prepared(tmp_path))
    assert len(_open(path, "hdf5", read_options=read_options))


def test_the_hdf5_format_takes_only_the_file_keys_it_was_prepared_from(tmp_path):
    """Refused whether or not the dataset holds the property."""
    prepared = KEY_SPEC.copy().set_file_keys({"energy": "dft_energy"})
    write_dataset(configurations(), tmp_path / "data", shard_size=2, key_spec=prepared)
    path = str(tmp_path / "data")
    assert len(open_dataset(path, format="hdf5", key_spec=prepared)) == 5
    for name in ("energy", "polarizability"):
        key_spec = prepared.copy().set_file_keys({name: "other"})
        with pytest.raises(DataBackendError, match=rf"file_keys\.{name} \(prepared"):
            open_dataset(path, format="hdf5", key_spec=key_spec)


# require_labels, per format.


def _unlabelled(n: int = 3) -> list[Configuration]:
    return [
        configuration([8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96 + 0.1 * i]], {})
        for i in range(n)
    ]


def test_a_v2_dataset_counting_no_label_is_refused_unless_not_required(tmp_path):

    directory = tmp_path / "unlabelled"
    write_dataset(_unlabelled(), directory, shard_size=2, key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="counts no structure labelled"):
        _open(str(directory), "hdf5")
    assert len(_open(str(directory), "hdf5", require_labels=False)) == 3


def test_a_v2_dataset_with_forces_alone_is_labelled(tmp_path):

    forces_only = [
        configuration(
            [8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], {"forces": np.ones((2, 3))}
        ),
        *_unlabelled(1),
    ]
    directory = tmp_path / "forces"
    write_dataset(forces_only, directory, shard_size=2, key_spec=KEY_SPEC)
    assert len(_open(str(directory), "hdf5")) == 2


def test_the_v2_round_trip_reproduces_every_field(tmp_path):
    """Every field and label as written, each label of the type it had."""
    backend = _open(str(write_prepared(tmp_path)), "hdf5")
    for written, read in zip(configurations(), backend.iter_range(), strict=True):
        assert _same(read, written)
        for name, value in written.properties.items():
            if value is not None and not isinstance(value, np.ndarray):
                assert type(read.properties[name]) is type(value), name


def test_iter_range_refuses_a_step_that_is_not_positive(source):
    path, name, _ = source
    with pytest.raises(DataBackendError, match="positive step"):
        list(_open(path, name).iter_range(0, None, 0))


def test_a_structure_error_names_the_dataset_and_its_index(tmp_path):
    """The source is the dataset as opened, the index is its own; the shard
    the structure sits in is named in the reason."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_1.h5", "a") as shard:
        del shard["positions"]
    with pytest.raises(DataBackendError) as error:
        _open(str(directory), "hdf5")[3]
    assert error.value.source == str(directory)
    assert error.value.index == 3
    assert "structure 1 of" in str(error.value) and "train_1.h5" in str(error.value)


class _Index:
    """An integer only through ``__index__``, as a 0-d tensor from a sampler
    is."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


def test_every_backend_takes_an_index_that_is_an_integer_by_index(source):
    path, name, _ = source
    backend = _open(path, name)
    assert np.array_equal(backend[_Index(1)].positions, backend[1].positions)


def test_a_key_spec_declaring_no_required_label_is_refused_clearly(source):
    """No key to look for is not the same as a dataset without labels."""
    path, name, _ = source
    spec = KeySpecification(graph_keys={"polarizability": "polarizability"})
    with pytest.raises(DataBackendError, match=r"declares none of .*require_labels"):
        open_dataset(path, format=name, key_spec=spec)
    assert len(open_dataset(path, format=name, key_spec=spec, require_labels=False))
