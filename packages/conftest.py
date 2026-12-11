"""Fixtures shared by the tests of every package under ``packages/``, and the
``gpu`` half of the capability contract ``tests/conftest.py`` keeps for the
legacy tree."""

import os

import pytest


def _requires_gpu() -> bool:
    caps = os.environ.get("MACE_REQUIRE_CAPS", "").split(",")
    return "gpu" in {cap.strip() for cap in caps}


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Fail a ``gpu`` test that a job guaranteeing ``gpu`` cannot run, instead
    of letting the test's own CUDA skip hide a runner without a device. Runs
    before the skipping plugin; torch is imported only for such a job, since
    the mace-core tests run without it."""
    if item.get_closest_marker("gpu") is None or not _requires_gpu():
        return
    import torch

    if not torch.cuda.is_available():
        pytest.fail(
            "MACE_REQUIRE_CAPS guarantees ['gpu'] but no GPU is visible to "
            "torch: the job is broken, not the test.",
            pytrace=False,
        )


@pytest.fixture
def install_distribution(tmp_path, monkeypatch):
    """Install a plugin distribution beside the tested packages.

    A distribution is a ``.dist-info`` directory on ``sys.path``: its metadata
    is all ``importlib.metadata`` reads, so an entry point declared there is
    found the way an installed third-party package's is. The fixture returns
    ``install(name, entry_points)``, which declares ``entry_points``,
    ``{group: ["name = module:object", ...]}``, in a distribution ``name``
    under the test's ``tmp_path`` and puts that directory on ``sys.path`` for
    the test.
    """

    def install(name, entry_points):
        info = tmp_path / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
        )
        sections = [
            f"[{group}]\n" + "\n".join(lines) for group, lines in entry_points.items()
        ]
        (info / "entry_points.txt").write_text("\n\n".join(sections) + "\n")
        monkeypatch.syspath_prepend(str(tmp_path))

    return install


@pytest.fixture
def fresh_requirement_registry(monkeypatch):
    """A requirement registry that has resolved no kind yet, so a test's
    kinds resolve against the entry points it installs."""
    from mace_core.graph import requirement_registry

    monkeypatch.setattr(requirement_registry, "_RESOLVED", {})


@pytest.fixture
def register_requirement_kinds(fresh_requirement_registry, install_distribution):
    """Register batch requirement classes under their kinds, the way an
    installed distribution does, so a layout holding them is valid. Returns
    ``register(*classes)``; each class is a module-level name."""
    del fresh_requirement_registry

    def register(*classes):
        install_distribution(
            "requirement_kinds",
            {
                "mace.batch_requirements": [
                    f"{cls.kind} = {cls.__module__}:{cls.__qualname__}"
                    for cls in classes
                ]
            },
        )

    return register
