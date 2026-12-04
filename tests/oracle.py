"""Where the legacy oracle lives.

The oracle is develop at the commit in ``ORACLE_COMMIT``, checked out into
``.oracle/`` and installed editable by ``.github/scripts/install_oracle.sh``. Code that
reads legacy files rather than importing them (sources, tracked models,
develop's own tests) resolves them against :data:`LEGACY_ROOT`, the checkout
the installed ``mace`` package comes from.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORACLE_COMMIT = (REPO_ROOT / "ORACLE_COMMIT").read_text(encoding="utf-8").strip()


def _legacy_root() -> Path:
    spec = importlib.util.find_spec("mace")
    if spec is None:
        raise ImportError(
            "the legacy oracle is not installed: run .github/scripts/install_oracle.sh"
        )
    if spec.origin is None:
        locations = list(spec.submodule_search_locations or [])
        raise ImportError(
            f"`mace` resolves to a namespace package at {locations}, which shadows "
            f"the oracle: delete the leftover directory"
        )
    return Path(spec.origin).resolve().parents[1]


#: The checkout holding the installed ``mace`` package: ``LEGACY_ROOT / "mace"``
#: is the legacy source tree.
LEGACY_ROOT = _legacy_root()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(LEGACY_ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def installed_commit() -> str:
    """The commit the installed oracle was checked out at, if it is unedited."""
    try:
        toplevel, commit = _git("rev-parse", "--show-toplevel", "HEAD").splitlines()
    except subprocess.CalledProcessError:
        toplevel, commit = "", ""
    if Path(toplevel).resolve() != LEGACY_ROOT:
        raise RuntimeError(
            f"the installed mace package comes from {LEGACY_ROOT}, which is not "
            f"the root of a git checkout: install the oracle editable with "
            f".github/scripts/install_oracle.sh"
        )
    # Editable, so an edit in the checkout changes the oracle under the same commit.
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"the oracle checkout at {LEGACY_ROOT} has local edits")
    return commit


if (commit := installed_commit()) != ORACLE_COMMIT:
    raise ImportError(
        f"the installed legacy oracle is at {commit}, but ORACLE_COMMIT pins "
        f"{ORACLE_COMMIT}: rerun .github/scripts/install_oracle.sh"
    )
