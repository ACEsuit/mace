import importlib.util
import os
import resource
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Capability model
#
# Each optional requirement of a test (a GPU, an optional dependency, network
# access, an external binary) is a "capability", expressed as a pytest marker
# (registered in pyproject.toml). The contract is:
#
#   * locally, a test whose capability is unavailable is SKIPPED;
#   * in CI, each job exports MACE_REQUIRE_CAPS with the capabilities it
#     guarantees (because it installed them / runs on a GPU host); a test that
#     would skip for one of those capabilities FAILS instead. A job can never
#     again go green while silently skipping the thing it exists to test.
#
# Vendor is deliberately NOT a capability: tests always use device="cuda"
# (valid on ROCm too) and GPU jobs select by marker expression per vendor
# (e.g. "gpu and not cueq" on AMD hosts, since cuEquivariance is NVIDIA-only).
# ---------------------------------------------------------------------------


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _gpu_available() -> bool:
    try:
        import torch

        # True on ROCm builds as well; torch.version.hip distinguishes vendors.
        return torch.cuda.is_available()
    except ImportError:
        return False


CAPABILITY_PROBES = {
    "gpu": _gpu_available,
    "cueq": lambda: _module_available("cuequivariance"),
    "oeq": lambda: _module_available("openequivariance"),
    "polar": lambda: _module_available("graph_longrange"),
    "les": lambda: _module_available("les"),
    "magnetic": lambda: _module_available("sphericart"),
    # Never autodetected: network access is an explicit opt-in so that PR jobs
    # stay deterministic and downloads live only in jobs that chose them.
    "network": lambda: os.environ.get("MACE_CI_ALLOW_NETWORK", "") == "1",
}

_capability_cache: dict = {}


def capability_available(cap: str) -> bool:
    if cap not in _capability_cache:
        _capability_cache[cap] = CAPABILITY_PROBES[cap]()
    return _capability_cache[cap]


def required_caps() -> set:
    return {
        cap.strip()
        for cap in os.environ.get("MACE_REQUIRE_CAPS", "").split(",")
        if cap.strip()
    }


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # tryfirst: must run before the builtin skipping plugin, so that a
    # required-but-unavailable capability fails even if a legacy
    # @pytest.mark.skipif on the same test would have skipped it.
    missing = [
        cap
        for cap in CAPABILITY_PROBES
        if item.get_closest_marker(cap) is not None and not capability_available(cap)
    ]
    if not missing:
        return
    # A guaranteed-but-missing capability outranks any other skip reason: the
    # job promised it, so its absence is a broken job, not a skippable test.
    broken = sorted(set(missing) & required_caps())
    if broken:
        pytest.fail(
            f"MACE_REQUIRE_CAPS guarantees {broken} but unavailable on this "
            f"host — the CI job is broken (bad install or wrong runner), "
            f"not the test.",
            pytrace=False,
        )
    pytest.skip(f"requires capabilities {sorted(missing)}")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # tryfirst: the zero-collection guard must see the WHOLE collection, before
    # any plugin deselects tests.
    # A guaranteed capability with zero collected tests is the other silent
    # failure mode (module-level skips, empty parametrizations): the job would
    # pass while testing nothing.
    for cap in required_caps():
        if not any(item.get_closest_marker(cap) for item in items):
            raise pytest.UsageError(
                f"MACE_REQUIRE_CAPS guarantees '{cap}' but no collected test "
                f"carries that marker — nothing would exercise it."
            )


def pytest_configure(config):
    """Validate MACE_REQUIRE_CAPS, isolate cache per xdist worker, and guard
    known plugin reseed issues."""
    unknown = required_caps() - set(CAPABILITY_PROBES)
    if unknown:
        raise pytest.UsageError(
            f"MACE_REQUIRE_CAPS contains unknown capabilities: {sorted(unknown)}; "
            f"known: {sorted(CAPABILITY_PROBES)}"
        )

    os.environ.setdefault("TORCHINDUCTOR_DISABLE_PCH", "1")
    # Ensure inductor does not use stale precompiled headers across test runs.
    try:
        import torch._inductor.config as inductor_config

        inductor_config.cpp_cache_precompile_headers = False
    except (ImportError, AttributeError):
        pass
    if hasattr(config.option, "randomly_reset_seed"):
        # Some environments with pytest-randomly + thinc can produce invalid seeds.
        config.option.randomly_reset_seed = False

    # Every number the goldens and parity suites compare against comes from the
    # installed legacy package, so a run against an edited checkout or any
    # other commit than the pinned one is refused rather than reported:
    # importing tests.oracle checks both. Without the oracle installed there is
    # nothing to check: the tests that need it fail on import.
    if _module_available("mace"):
        try:
            import tests.oracle  # noqa: F401
        except (ImportError, RuntimeError) as exc:
            raise pytest.UsageError(str(exc)) from exc

    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        cache_root = Path(tempfile.gettempdir()) / f"mace_cache_{worker}"
        cache_root.mkdir(parents=True, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = str(cache_root)
        print(f"[XDIST] Worker {worker} using cache {cache_root}")


# ---------------------------------------------------------------------------
# Shared data fixtures
#
# Canonical copies of the fitting/pretraining configuration fixtures that used
# to be duplicated verbatim across test files. Files whose data differs (extra
# keys, different seeds/sizes) keep their own local fixture, which shadows
# these by name.
# ---------------------------------------------------------------------------


@pytest.fixture(name="fitting_configs")
def fixture_fitting_configs():
    from tests.helpers import make_fitting_configs

    return make_fitting_configs()


# ru_maxrss is in bytes on macOS and in kilobytes on Linux.
_MAXRSS_TO_BYTES = 1 if sys.platform == "darwin" else 2**10


def _peak_rss_gb():
    """High-water mark of this process plus its reaped children, in GiB.

    Children count because tests that train do their real work in
    ``run_mace_train`` subprocesses.
    """
    return (
        _MAXRSS_TO_BYTES
        * (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        )
        / (2**30)
    )


def _mem_available_gb():
    """System-wide free memory, or None where /proc/meminfo does not exist.

    The counterpart of the disc figure below: a CI runner that is killed
    outright ("the runner has received a shutdown signal") leaves no other
    trace of having run out of memory, and per-test peak RSS alone cannot
    tell a big-but-fine test from the one that crossed the line.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (2**20)
    except OSError:
        pass
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    """Print disc, memory and duration after each test.

    Under xdist this hook fires in two processes: the worker that ran the
    test, whose stdout never reaches the log, and then the controller, which
    is the line you actually see. Only the worker's rusage describes the
    test — a still-live child does not count towards the controller's
    RUSAGE_CHILDREN, so measuring on the controller reports its own idle
    footprint and the figure stays flat no matter what the test allocates.
    So the worker stashes the numbers on the report (tryfirst, ahead of the
    xdist hook that serialises it — `TestReport` round-trips unknown
    attributes through its `**extra`) and the controller prints them.
    """
    if report.when != "call":
        return
    if os.environ.get("PYTEST_XDIST_WORKER"):
        report.mace_peak_rss_gb = _peak_rss_gb()
        report.mace_mem_available_gb = _mem_available_gb()
        return
    if hasattr(report, "mace_peak_rss_gb"):
        peak, mem_available = report.mace_peak_rss_gb, report.mace_mem_available_gb
    else:  # no xdist: this process is the one that ran the test
        peak, mem_available = _peak_rss_gb(), _mem_available_gb()
    _total, _used, free = shutil.disk_usage("/")
    mem = "" if mem_available is None else f"mem: {mem_available:.3f}GB free, "
    print(
        f"\n[METRICS] "
        f"{report.nodeid}: "
        f"disc: {free / (2**30):.3f}GB free, "
        f"{mem}"
        f"peak rss: {peak:.3f}GB, "
        f"time: {report.duration:.2f}s"
    )
