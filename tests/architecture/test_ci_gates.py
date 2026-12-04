"""The CI gates that cannot check themselves.

Each guard here is against a job that stays green while measuring nothing:

* A capability whose tests exist but which no job names in `require-caps` is
  the skip-or-fail contract with nothing on the other end: every test that
  needs it skips in every job, and the suite reports success by absence.
* The parity job needs both the legacy oracle and the v1 stack in one
  environment. A job that lost an install, or stopped naming the directory,
  would compare nothing.
* A pull request is tested against its base as it stood, so only a push run
  tests the merged branch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
GITLAB_PIPELINE = REPO_ROOT / ".github" / "gitlab" / "ci.yml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


_CAPS_KEYS = ("require-caps", "MACE_REQUIRE_CAPS")


def _guaranteed_capabilities() -> set[str]:
    """Every capability some pipeline promises to have installed.

    A recursive walk of the workflows rather than a per-job reader, because the
    promise is spelled two ways there: the `require-caps` input of the run-tests
    action, and a plain `MACE_REQUIRE_CAPS` env on a job that calls pytest
    itself. The GitLab pipeline is read as text instead -- it uses GitLab's
    `!reference` tag, which `yaml.safe_load` refuses -- so only its quoted
    `REQUIRE_CAPS` values are matched, never the prose that mentions the name.

    The other direction needs no test here: a required capability that is not a
    capability at all is a `pytest.UsageError` from `pytest_configure`, so the
    job that misspells one fails on its first collection.
    """
    found: set[str] = set()

    def record(value: str) -> None:
        found.update(cap.strip() for cap in value.split(",") if cap.strip())

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _CAPS_KEYS and isinstance(value, str):
                    record(value)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for path in sorted(WORKFLOWS.glob("*.yaml")) + sorted(WORKFLOWS.glob("*.yml")):
        walk(yaml.safe_load(path.read_text(encoding="utf-8")))

    pipeline = GITLAB_PIPELINE.read_text(encoding="utf-8")
    for match in re.finditer(r'REQUIRE_CAPS:\s*"([^"]*)"', pipeline):
        record(match.group(1))
    return found


def test_every_capability_is_guaranteed_by_some_job():
    """A capability no job requires can only ever skip, and skips read as green.

    The probe is the point: locally an absent optional dependency has to skip.
    What makes the skip a hole is a capability that is *never* required
    anywhere, because then no run distinguishes "this feature works" from "this
    feature was never installed".
    """
    from tests.conftest import (  # noqa: PLC0415
        CAPABILITY_PROBES,
    )

    orphans = sorted(set(CAPABILITY_PROBES) - _guaranteed_capabilities())
    assert not orphans, (
        f"no CI job guarantees {orphans} via require-caps / MACE_REQUIRE_CAPS, "
        f"so every test marked with one of them skips in every job and the "
        f"suite is green by absence. Either give the capability a job that "
        f"installs it and names it, or drop the marker."
    )


# ---------------------------------------------------------------------------
# the parity job: the only job that installs both stacks and runs tests/parity
# ---------------------------------------------------------------------------


def _parity_job() -> dict:
    core = yaml.safe_load((WORKFLOWS / "ci-core.yaml").read_text(encoding="utf-8"))
    return core["jobs"]["parity"]


def test_a_pr_job_runs_the_parity_suite_with_both_stacks_installed():
    steps = _parity_job()["steps"]
    uses = [step.get("uses", "") for step in steps]
    runs = "\n".join(step.get("run", "") for step in steps)

    assert "./.github/actions/setup-mace" in uses, "the legacy package is not installed"
    assert "packages/mace-core" in runs and "packages/mace-torch" in runs
    tests = [
        step["with"]["tests"]
        for step in steps
        if step.get("uses") == "./.github/actions/run-tests"
    ]
    assert tests and {"tests/parity", "tests/golden"} <= set(tests[0].split())


# ---------------------------------------------------------------------------
# post-merge runs
# ---------------------------------------------------------------------------


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["ci-core", "ci-extensions"])
def test_pr_workflows_also_run_after_a_merge_into_each_base(name):
    """Every branch pull requests merge into gets a push run."""
    # PyYAML reads the `on:` key as the boolean True.
    branches = _workflow(name)[True]["push"]["branches"]
    assert {"main", "develop", "mace-reforge"} <= set(branches)
