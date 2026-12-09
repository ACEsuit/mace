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
import zlib

import h5py
import numpy as np
import pytest
from mace_core.data import Configuration, DataBackendError, open_dataset
from mace_core.data.backends.lmdb import ASEDBBackend
from mace_core.data.conformance import _same, check_data_backend
from mace_core_shard_fixtures import (
    KEY_SPEC,
    configuration,
    configurations,
    lmdb_atoms,
    lmdb_row,
    write_lmdb,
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


@pytest.fixture(params=sorted(SOURCES))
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


def test_close_releases_the_lmdb_environments_and_a_later_read_reopens_them(
    tmp_path,
):
    import lmdb

    path = tmp_path / "corpus.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    backend = _open(str(path), "lmdb")
    first = backend[0]
    with pytest.raises(lmdb.Error, match="already open"):
        lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    backend.close()
    lmdb.open(str(path), subdir=False, readonly=True, lock=False).close()
    assert np.array_equal(backend[0].positions, first.positions)


def test_two_backends_on_one_source_read_side_by_side(source):
    """Two openings of one dataset read independently; for LMDB, which refuses
    to open a file twice in a process, they share one environment."""
    path, name, _ = source
    one, two = _open(path, name), _open(path, name)
    assert np.array_equal(one[1].positions, two[1].positions)


def _read_in_child(backend, index, queue) -> None:
    """Read ``index`` and report it with how many files the read opened, as
    counted at the two libraries' open calls."""
    import lmdb

    opened = []
    for module, name in ((h5py, "File"), (lmdb, "open")):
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
    with pytest.raises(DataBackendError, match=r"train_2.h5") as error:
        list(backend.iter_range())
    assert error.value.index == 4


def test_a_missing_v2_shard_is_an_error_at_open(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / "train_1.h5").unlink()
    with pytest.raises(DataBackendError, match=r"train_1.h5.*does not exist"):
        _open(str(directory), "hdf5")


def test_a_corrupt_lmdb_row_raises_naming_the_database_and_index(tmp_path):
    rows = [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)]
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, rows)
    import lmdb

    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.put(b"2", b"not compressed json")
    environment.close()
    backend = _open(str(path), "lmdb")
    assert backend[0].is_labelled("energy")
    with pytest.raises(DataBackendError, match=r"data.aselmdb.*row 2") as error:
        backend[1]
    assert error.value.index == 1


def test_an_lmdb_file_that_is_no_database_is_refused(tmp_path):
    path = tmp_path / "data.aselmdb"
    path.write_bytes(b"not a database")
    with pytest.raises(DataBackendError, match=r"data.aselmdb"):
        _open(str(path), "lmdb")


# The read options, per the table every shard and LMDB backend follows.


@pytest.mark.parametrize(
    "option", [{"config_type_weights": {"type0": 2.0}}, {"keep_isolated_atoms": True}]
)
def test_the_hdf5_format_refuses_a_parsing_option(tmp_path, option):
    with pytest.raises(DataBackendError, match=next(iter(option))):
        _open(str(write_prepared(tmp_path)), "hdf5", **option)


def test_the_hdf5_format_takes_the_default_options(tmp_path):
    path = str(write_prepared(tmp_path))
    assert len(_open(path, "hdf5", config_type_weights={}, keep_isolated_atoms=False))


def test_lmdb_applies_config_type_weights_per_row(tmp_path):
    """The frozen reader never applied them to an LMDB source; v1 does, and
    the inventory records the DROP."""
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    weighted = _open(str(path), "lmdb", config_type_weights={"type0": 0.25})
    assert [s.config_type for s in weighted.iter_range()] == ["type0", "type1"]
    assert [s.weight for s in weighted.iter_range()] == [0.25, 1.0]


def test_lmdb_refuses_keep_isolated_atoms(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    with pytest.raises(DataBackendError, match="keep_isolated_atoms"):
        _open(str(path), "lmdb", keep_isolated_atoms=True)


def test_lmdb_reports_no_isolated_atoms(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    assert _open(str(path), "lmdb").isolated_atom_energies() == {}


# require_labels, per format.


def _unlabelled(n: int = 3) -> list[Configuration]:
    return [
        configuration([8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96 + 0.1 * i]], {})
        for i in range(n)
    ]


def test_a_v2_dataset_counting_no_label_is_refused_unless_not_required(tmp_path):
    from mace_core.data_spec import write_shards

    directory = tmp_path / "unlabelled"
    write_shards(_unlabelled(), directory, shard_size=2, key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="counts no structure labelled"):
        _open(str(directory), "hdf5")
    assert len(_open(str(directory), "hdf5", require_labels=False)) == 3


def test_a_v2_dataset_with_forces_alone_is_labelled(tmp_path):
    from mace_core.data_spec import write_shards

    forces_only = [
        configuration(
            [8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], {"forces": np.ones((2, 3))}
        ),
        *_unlabelled(1),
    ]
    directory = tmp_path / "forces"
    write_shards(forces_only, directory, shard_size=2, key_spec=KEY_SPEC)
    assert len(_open(str(directory), "hdf5")) == 2


def test_an_unlabelled_lmdb_database_is_refused_on_its_first_row(tmp_path):
    labelled = tmp_path / "a.aselmdb"
    write_lmdb(labelled, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    frames = lmdb_atoms(2, 2)
    for atoms in frames:
        atoms.calc = None
    unlabelled = tmp_path / "b.aselmdb"
    write_lmdb(unlabelled, [lmdb_row(atoms) for atoms in frames])
    source = f"{labelled}:{unlabelled}"
    with pytest.raises(DataBackendError, match=r"b.aselmdb.*first row") as error:
        _open(source, "lmdb")
    assert error.value.index == 2
    assert len(_open(source, "lmdb", require_labels=False)) == 4


def test_the_v2_round_trip_reproduces_every_field(tmp_path):
    """Every field and label as written, each label of the type it had."""
    backend = _open(str(write_prepared(tmp_path)), "hdf5")
    for written, read in zip(configurations(), backend.iter_range(), strict=True):
        assert _same(read, written)
        for name, value in written.properties.items():
            if value is not None and not isinstance(value, np.ndarray):
                assert type(read.properties[name]) is type(value), name


def test_lmdb_labels_are_arrays_as_the_calculator_holds_them(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    structure = _open(str(path), "lmdb")[0]
    assert isinstance(structure.properties["forces"], np.ndarray)
    assert structure.properties["forces"].dtype == np.float64
    assert structure.properties["stress"].shape == (3, 3)


@pytest.mark.parametrize("with_energy", [True, False])
def test_every_calculator_result_of_an_lmdb_row_is_read(tmp_path, with_energy):
    """ase stores a dipole beside the energy at the top level of a row; a row
    with an energy keeps it too."""
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = lmdb_atoms(1, 3)[0]
    labels = dict(atoms.calc.results) if with_energy else {}
    atoms.calc = SinglePointCalculator(
        atoms, dipole=np.array([0.1, 0.2, 0.3]), **labels
    )
    path = tmp_path / "dipole.aselmdb"
    write_lmdb(path, [lmdb_row(atoms)])
    structure = _open(str(path), "lmdb", require_labels=False)[0]
    np.testing.assert_array_equal(structure.properties["dipole"], [0.1, 0.2, 0.3])
    assert structure.is_labelled("energy") == with_energy


@pytest.mark.parametrize("stored", [-1.0, 5.0], ids=["same", "different"])
def test_an_lmdb_label_held_twice_must_agree(tmp_path, stored):
    """A row holding ``REF_energy`` and a calculator energy: the same value
    reads, a different one is refused rather than overwritten."""
    atoms = lmdb_atoms(1, 4)[0]
    atoms.calc.results["energy"] = -1.0
    atoms.info["REF_energy"] = stored
    path = tmp_path / "twice.aselmdb"
    write_lmdb(path, [lmdb_row(atoms)])
    if stored == -1.0:
        assert _open(str(path), "lmdb")[0].properties["energy"] == -1.0
        return
    with pytest.raises(DataBackendError, match=r"'REF_energy'.*ambiguous") as error:
        _open(str(path), "lmdb", require_labels=False)[0]
    assert error.value.index == 0


def test_a_refused_lmdb_open_closes_what_it_opened(tmp_path):
    """No backend comes back from a refused open to close its environments,
    so the open closes them; one another backend holds stays open."""
    import lmdb

    held = tmp_path / "held.aselmdb"
    write_lmdb(held, [lmdb_row(atoms) for atoms in lmdb_atoms(1, 5)])
    holder = ASEDBBackend.open(str(held), key_spec=KEY_SPEC)
    unlabelled = lmdb_atoms(1, 6)[0]
    unlabelled.calc = None
    refused = tmp_path / "unlabelled.aselmdb"
    write_lmdb(refused, [lmdb_row(unlabelled)])
    with pytest.raises(DataBackendError, match="carries none of"):
        ASEDBBackend.open(f"{held}:{refused}", key_spec=KEY_SPEC)
    # LMDB refuses a second open of a file still open in this process.
    lmdb.open(str(refused.resolve()), subdir=False, readonly=True, lock=False).close()
    np.testing.assert_array_equal(holder[0].positions, lmdb_atoms(1, 5)[0].positions)
    holder.close()


def test_an_empty_part_in_an_lmdb_source_is_refused(tmp_path, monkeypatch):
    """``Path("")`` is the working directory, which may hold a database."""
    path = tmp_path / "real.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    write_lmdb(elsewhere / "stray.aselmdb", [lmdb_row(a) for a in lmdb_atoms(1, 2)])
    monkeypatch.chdir(elsewhere)
    assert not ASEDBBackend.sniff(f"{path}:")
    with pytest.raises(DataBackendError, match="empty part"):
        _open(f"{path}:", "lmdb")


def test_an_empty_lmdb_database_is_refused_unless_labels_are_not_required(tmp_path):
    path = tmp_path / "empty.aselmdb"
    write_lmdb(path, [])
    with pytest.raises(DataBackendError, match="holds no row"):
        _open(str(path), "lmdb")
    assert not len(_open(str(path), "lmdb", require_labels=False))


def test_an_unlabelled_lmdb_names_the_file_keys_it_looked_for(tmp_path):
    frames = lmdb_atoms(1, 2)
    frames[0].calc = None
    path = tmp_path / "b.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in frames])
    with pytest.raises(DataBackendError, match="REF_energy"):
        _open(str(path), "lmdb")


def test_a_missing_lmdb_row_raises_naming_it(tmp_path):
    import lmdb

    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)])
    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.delete(b"3")
    environment.close()
    backend = _open(str(path), "lmdb")
    with pytest.raises(DataBackendError, match="row 3") as error:
        backend[2]
    assert error.value.index == 2


def test_an_lmdb_row_in_ase_array_encoding_decodes_complex_values(tmp_path):
    """ase writes arrays as ``__ndarray__`` objects; a complex one included."""
    import zlib

    import lmdb
    from ase.io.jsonio import encode

    atoms = lmdb_atoms(1, 1)[0]
    row = lmdb_row(atoms)
    row["data"] = {"__arrays__": {"phases": np.array([1 + 2j, 3 + 4j, 5 + 6j])}}
    path = tmp_path / "encoded.aselmdb"
    environment = lmdb.open(str(path), subdir=False, map_size=2**24)
    with environment.begin(write=True) as transaction:
        transaction.put(b"1", zlib.compress(encode(row).encode()))
        transaction.put(b"nextid", zlib.compress(b"2"))
    environment.close()
    spec = KEY_SPEC.copy().add_embedding_features({"phases": {"per": "atom"}})
    structure = open_dataset(path, format="lmdb", key_spec=spec)[0]
    assert np.array_equal(structure.properties["phases"], [1 + 2j, 3 + 4j, 5 + 6j])
    assert structure.properties["energy"] == atoms.get_potential_energy()


def test_iter_range_refuses_a_step_that_is_not_positive(source):
    path, name, _ = source
    with pytest.raises(DataBackendError, match="positive step"):
        list(_open(path, name).iter_range(0, None, 0))


def test_an_lmdb_directory_without_databases_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing")
    with pytest.raises(DataBackendError, match=r"holds no \.aselmdb or \.lmdb file"):
        _open(str(tmp_path), "lmdb")


def test_an_lmdb_part_that_does_not_exist_is_refused(tmp_path):
    path = tmp_path / "real.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(1, 1)])
    with pytest.raises(DataBackendError, match="no such file or directory"):
        _open(f"{path}:{tmp_path / 'missing.aselmdb'}", "lmdb")


def test_a_structure_error_names_the_dataset_and_its_index(tmp_path):
    """The source is the dataset as opened, the index is its own; the shard
    the structure sits in is named in the reason."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_1.h5", "a") as shard:
        del shard["configs/1/positions"]
    with pytest.raises(DataBackendError) as error:
        _open(str(directory), "hdf5")[3]
    assert error.value.source == str(directory)
    assert error.value.index == 3
    assert "structure 1 of" in str(error.value) and "train_1.h5" in str(error.value)


def test_a_hidden_sidecar_in_an_lmdb_directory_is_not_a_database(tmp_path):
    """Copying onto some volumes leaves ``._`` sidecars beside each file."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    write_lmdb(directory / "data.aselmdb", [lmdb_row(a) for a in lmdb_atoms(2, 1)])
    (directory / "._data.aselmdb").write_bytes(b"AppleDouble")
    assert ASEDBBackend.sniff(str(directory))
    assert len(_open(str(directory), "lmdb")) == 2


def test_a_database_named_twice_is_refused(tmp_path):
    """Its rows would be read twice."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    path = directory / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    for source in (f"{path}:{path}", f"{path}:{directory}"):
        with pytest.raises(DataBackendError, match="named more than once"):
            _open(source, "lmdb")


def test_an_empty_database_between_labelled_ones_is_skipped(tmp_path):
    first, empty, last = (tmp_path / f"{name}.aselmdb" for name in ("a", "b", "c"))
    write_lmdb(first, [lmdb_row(atoms) for atoms in lmdb_atoms(1, 1)])
    write_lmdb(empty, [])
    write_lmdb(last, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 2)])
    backend = _open(f"{first}:{empty}:{last}", "lmdb")
    assert len(backend) == 3
    assert backend[1].is_labelled("energy")


def test_lmdb_refuses_a_nine_number_stress_as_the_xyz_parser_does(tmp_path):
    """One parser for both formats: nine numbers do not say whether they were
    written row by row, so the configuration refuses them."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = Atoms("OH2", positions=np.eye(3), cell=np.eye(3) * 6.0, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((3, 3)))
    row = lmdb_row(atoms)
    row["data"] = {"REF_stress": list(range(9))}
    path = tmp_path / "stress9.aselmdb"
    write_lmdb(path, [row])
    with pytest.raises(DataBackendError, match="A flat list of nine is refused"):
        _open(str(path), "lmdb", require_labels=False)[0]


def test_a_symbolic_link_and_its_database_are_one_database(tmp_path):
    directory = tmp_path / "corpus"
    directory.mkdir()
    write_lmdb(directory / "a.aselmdb", [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    (directory / "b.aselmdb").symlink_to(directory / "a.aselmdb")
    with pytest.raises(DataBackendError, match="named more than once"):
        _open(str(directory), "lmdb")


def test_two_directories_linking_one_database_share_it(tmp_path):
    """Train and validation sets made of links into one corpus, read in one
    process."""
    corpus = tmp_path / "part.aselmdb"
    write_lmdb(corpus, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    for name in ("train", "valid"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "part.aselmdb").symlink_to(corpus)
    train = _open(str(tmp_path / "train"), "lmdb")
    valid = _open(str(tmp_path / "valid"), "lmdb")
    assert np.array_equal(train[1].positions, valid[1].positions)


def _write_pickled_lmdb(path) -> None:
    """A fairchem dataset of pickled objects: keys from 0 and a length."""
    import pickle

    import lmdb

    environment = lmdb.open(str(path), subdir=False, map_size=2**20)
    with environment.begin(write=True) as transaction:
        for index in range(3):
            transaction.put(str(index).encode("ascii"), pickle.dumps({"x": index}))
        transaction.put(b"length", pickle.dumps(3))
    environment.close()


@pytest.mark.parametrize("alone", [True, False])
def test_an_lmdb_that_is_no_ase_database_is_refused(tmp_path, alone):
    """Read as an empty database it would drop its rows without a word."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    _write_pickled_lmdb(directory / "oc20.lmdb")
    if not alone:
        write_lmdb(
            directory / "a.aselmdb", [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)]
        )
    with pytest.raises(DataBackendError, match=r"oc20\.lmdb.*no nextid"):
        _open(str(directory), "lmdb", require_labels=False)


def test_a_malformed_lmdb_header_raises_naming_the_database(tmp_path):
    path = tmp_path / "bad.aselmdb"
    row = lmdb_row(lmdb_atoms(1, 1)[0])
    write_lmdb(path, [row], deleted=[])
    import lmdb

    environment = lmdb.open(str(path), subdir=False, map_size=2**24)
    with environment.begin(write=True) as transaction:
        transaction.put(b"deleted_ids", zlib.compress(b"7"))
    environment.close()
    with pytest.raises(DataBackendError, match=r"bad\.aselmdb"):
        _open(str(path), "lmdb")


def _close_and_reopen_in_child(backend, path, queue) -> None:
    import lmdb

    backend.close()
    try:
        lmdb.open(str(path), subdir=False, readonly=True, lock=False).close()
        queue.put("reopened")
    except Exception as error:  # the parent asserts on what the child hit
        queue.put(repr(error))


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="the platform cannot fork",
)
def test_close_in_a_forked_worker_releases_the_inherited_environments(tmp_path):
    path = (tmp_path / "data.aselmdb").resolve()
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    backend = _open(str(path), "lmdb")
    backend[0]
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(
        target=_close_and_reopen_in_child, args=(backend, path, queue)
    )
    child.start()
    outcome = queue.get(timeout=60)
    child.join()
    assert outcome == "reopened", outcome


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


@pytest.mark.parametrize(
    ("source", "windows", "parts"),
    [
        (r"C:\data\a.aselmdb", True, [r"C:\data\a.aselmdb"]),
        (r"C:\a.aselmdb:d:/b", True, [r"C:\a.aselmdb", "d:/b"]),
        (r"corpus:C:\a.aselmdb", True, ["corpus", r"C:\a.aselmdb"]),
        ("c:corpus", True, ["c", "corpus"]),
        ("a:/data/b.aselmdb", False, ["a", "/data/b.aselmdb"]),
    ],
)
def test_an_lmdb_source_keeps_a_windows_drive_letter_whole(source, windows, parts):
    from mace_core.data.backends.lmdb import _source_parts

    assert _source_parts(source, windows=windows) == parts
