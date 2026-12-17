#!/usr/bin/env bash
# Check out the legacy oracle (develop at the commit in ORACLE_COMMIT) into
# .oracle/ and install it editable, with any extras given as arguments:
#
#     .github/scripts/install_oracle.sh               # mace-torch
#     .github/scripts/install_oracle.sh polar,les     # mace-torch[polar,les]
#
# The launcher is reinstalled after it: both declare the mace_* console
# scripts, the last install owns them, and they have to run the launcher.
#
# Editable, not a wheel: the goldens read files a wheel does not ship (the
# tracked foundation models, the legacy sources and develop's own tests), and
# tests/oracle.py finds them next to the installed `mace` package.
#
# Set PIP_INSTALL to choose the installer, e.g. PIP_INSTALL="uv pip install"
# (default: python -m pip install).
set -euo pipefail
cd "$(dirname "$0")/../.."

commit=$(tr -d '[:space:]' < ORACLE_COMMIT)
if [[ ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ORACLE_COMMIT must hold one full 40-character commit SHA, got '$commit'" >&2
    exit 1
fi

if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
    # A shallow clone (CI's default checkout) fetches just the one commit; a
    # full clone fetches it with its history, so it does not turn shallow.
    depth=""
    if [ "$(git rev-parse --is-shallow-repository)" = true ]; then
        depth="--depth 1"
    fi
    git fetch --quiet $depth https://github.com/ACEsuit/mace.git "$commit"
fi
# Forget a registered worktree whose directory was deleted (rm -rf, or the
# `git clean -ffdx` a reused CI runner does), and only check out in place when
# .oracle is a worktree: in a plain directory `git -C` would walk up and detach
# this repository's own HEAD.
git worktree prune
if [ -f .oracle/.git ]; then
    git -C .oracle checkout --quiet --detach "$commit"
else
    git worktree add --quiet --detach .oracle "$commit"
fi

target=".oracle"
if [ "$#" -gt 0 ] && [ -n "$1" ]; then
    target=".oracle[$1]"
fi
# The oracle's setup.cfg does not cap torch, and torch 2.16 has no
# torch.jit.script, which e3nn 0.4.4 calls at import. Without the cap every
# test that loads the oracle fails before it is collected.
${PIP_INSTALL:-python -m pip install} -e "$target" "torch<2.16"
${PIP_INSTALL:-python -m pip install} --force-reinstall --no-deps -e packages/mace-launcher
