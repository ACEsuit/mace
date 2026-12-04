#!/usr/bin/env python3
"""Assert that every governed file is reached by the toolchain, and that the
toolchain's version pins agree.

The governed trees are `packages/**` and the declared seams; ruff (lint and
format) owns them, and ty type-checks `packages/**`. A hook's `files:` is not
the whole story, since pre-commit drops anything the global `exclude:` matches
before the hook sees it, so a file can look owned and be reached by nothing.
This computes each hook's effective file set from the configuration that
actually runs rather than from a table in a document.

Everything else is ungoverned on purpose. `tests/` in particular is not
formatted, by a standing decision.

Run from the repository root:  python3 tests/architecture/check_toolchain_ownership.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / ".pre-commit-config.yaml"
CI = REPO / ".github" / "workflows" / "ci-core.yaml"

#: The hooks every governed file must be reached by.
FORMAT_AND_LINT = ("ruff-check", "ruff-format")

GOVERNED = ("packages/",)
SEAMS = ("tests/parity/", "tests/conftest.py", "tests/oracle.py")


def check_pins() -> list[str]:
    """The ruff hook rev and the packages-lint job must name one ruff version,
    the job must pin ty, which the hook runs from the ambient environment, and
    its ruff step must check the same files the hooks reach."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    hook_rev = next(
        (
            repo["rev"].lstrip("v")
            for repo in config["repos"]
            if "ruff-pre-commit" in (repo.get("repo") or "")
        ),
        None,
    )
    ci = CI.read_text(encoding="utf-8")
    ruff_job = re.search(r"ruff==(?P<v>[\w.]+)", ci)
    problems = []
    if hook_rev is None:
        problems.append("  the ruff pre-commit hook has no rev")
    if ruff_job is None:
        problems.append("  ruff is not pinned in the packages-lint CI job")
    elif hook_rev is not None and ruff_job["v"] != hook_rev:
        problems.append(f"  ruff: pre-commit rev is {hook_rev}, CI pins {ruff_job['v']}")
    if re.search(r"\bty==[\w.]+", ci) is None:
        problems.append("  ty is not pinned in the packages-lint CI job")
    ci_paths = re.search(r'paths="(?P<paths>[^"]*)"', ci)
    if ci_paths is None or set(ci_paths["paths"].split()) != set(GOVERNED + SEAMS):
        problems.append(
            f"  the packages-lint ruff paths must be {sorted(GOVERNED + SEAMS)}, "
            f"the set the hooks reach"
        )
    return problems


def tracked_python_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return out.stdout.split()


def hook_patterns() -> dict[str, str]:
    """hook id -> its `files:` regex, resolved through the YAML anchors."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return {
        hook["id"]: hook.get("files", "")
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] in FORMAT_AND_LINT
    }


def global_exclude() -> re.Pattern:
    """The top-level `exclude:`, which every hook is filtered through."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pattern = (config.get("exclude") or "").strip()
    return re.compile(pattern) if pattern else re.compile(r"(?!)")


def owns(regex: re.Pattern, excluded: re.Pattern, path: str) -> bool:
    """A hook reaches a path only if `files:` matches and the exclude does not."""
    return bool(regex.match(path)) and not excluded.match(path)


def main() -> int:
    patterns = hook_patterns()
    missing = sorted(set(FORMAT_AND_LINT) - set(patterns))
    if missing:
        print(f"hooks absent from the config: {missing}")
        return 1
    unscoped = sorted(name for name, pattern in patterns.items() if not pattern)
    if unscoped:
        print(f"hooks with no `files:` scope, so they claim the whole tree: {unscoped}")
        return 1

    excluded = global_exclude()
    files = tracked_python_files()
    unreached = {
        name: [
            path
            for path in files
            if path.startswith(GOVERNED + SEAMS)
            and not owns(re.compile(pattern), excluded, path)
        ]
        for name, pattern in patterns.items()
    }
    unreached = {name: paths for name, paths in unreached.items() if paths}
    for name, paths in unreached.items():
        print(f"governed files {name} does not reach: {len(paths)}, e.g. {paths[:5]}")
    if unreached:
        return 1

    pin_problems = check_pins()
    if pin_problems:
        print("toolchain configuration disagrees:")
        print("\n".join(pin_problems))
        return 1

    governed = sum(1 for path in files if path.startswith(GOVERNED + SEAMS))
    print(
        f"ownership ok  ({governed} governed files, "
        f"{len(files) - governed} deliberately ungoverned)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
