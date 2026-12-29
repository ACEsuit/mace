"""Fixtures shared by the tests of every package under ``packages/``, and the
``gpu`` half of the capability contract ``tests/conftest.py`` keeps for the
legacy tree."""

import os

import pytest


def _required_caps() -> set[str]:
    return {
        cap.strip()
        for cap in os.environ.get("MACE_REQUIRE_CAPS", "").split(",")
        if cap.strip()
    }


def _check_provider_cap(name: str, required: bool) -> None:
    from mace_core.neighbors import (
        NeighborBackendNotAvailableError,
        get_neighbor_backend,
    )

    try:
        get_neighbor_backend(name, framework="torch")
    except NeighborBackendNotAvailableError as failure:
        if required:
            pytest.fail(
                f"MACE_REQUIRE_CAPS guarantees [{name!r}] but the provider "
                f"is unavailable: {failure}",
                pytrace=False,
            )
        pytest.skip(f"{name} provider unavailable: {failure}")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Fail a capability-marked test when ``MACE_REQUIRE_CAPS`` guarantees that
    capability and it is missing, instead of letting a skip hide a broken job.
    Runs before the skipping plugin; torch is imported only when a test carries
    one of these markers, since the mace-core tests run without it."""
    required = _required_caps()
    no_gpu = False
    if item.get_closest_marker("gpu") is not None:
        import torch

        no_gpu = not torch.cuda.is_available()
    if no_gpu and "gpu" in required:
        pytest.fail(
            "MACE_REQUIRE_CAPS guarantees ['gpu'] but no GPU is visible to "
            "torch: the job is broken, not the test.",
            pytrace=False,
        )
    for provider in ("nvalchemi", "matscipy_gpu"):
        if item.get_closest_marker(provider) is not None:
            _check_provider_cap(provider, required=provider in required)
    if no_gpu:
        pytest.skip("needs a GPU")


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
