#!/usr/bin/env python3
"""Generate the CI configuration that `capabilities.toml` owns.

Two regions of `ci-extensions.yaml` are derived from the manifest rather than
maintained beside it: the `outputs:` map and the `filters:` block of the
`changes` job, which decide which extension jobs a pull request starts.

WHY GENERATED. A path list only ever goes stale in the direction nothing
checks: a capability that ports to `packages/` keeps an extension job watching
paths that no longer matter to it. Driving the filters from the manifest makes
a default flip touch the manifest and the flag default, and nothing else.

    python3 tests/architecture/generate_ci.py            # same as --check
    python3 tests/architecture/generate_ci.py --check    # exit 1 on drift
    python3 tests/architecture/generate_ci.py --write    # rewrite in place
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Importable both as a script and as `tests.architecture.generate_ci`, so the
# meta-test and the command line share one module rather than two copies of it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.architecture import capabilities

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

CI_EXTENSIONS = WORKFLOWS / "ci-extensions.yaml"

#: Region name -> (file, the indentation the block sits at). A region is
#: delimited in the workflow by
#:     # >>> generated from capabilities.toml: <name>
#:     # <<< generated from capabilities.toml: <name>
#: and everything between the markers is replaced. The markers are comments in
#: every position they are used, including inside the `filters:` block scalar,
#: which dorny/paths-filter parses as YAML.
BEGIN = "# >>> generated from capabilities.toml: {name}"
END = "# <<< generated from capabilities.toml: {name}"

GENERATOR = "tests/architecture/generate_ci.py"


def _filter_outputs() -> list[str]:
    """The `changes` job's outputs: one per capability that owns a filter.

    The `|| 'true'` fallback is what makes the job correct outside a pull
    request: the filter step is skipped on push, dispatch and schedule, every
    output is then empty, and the fallback runs everything.
    """
    lines = [
        "# Outside a pull request the filter step below is skipped and every",
        "# output is empty, so the `|| 'true'` fallback runs everything.",
    ]
    for entry in capabilities.ci_filters():
        lines.append(
            f"{entry.name}: ${{{{ steps.filter.outputs.{entry.name} || 'true' }}}}"
        )
    return lines


def _wrap(text: str, width: int, prefix: str) -> list[str]:
    """Wrap a note into comment lines, so a long rationale stays readable."""
    words = text.split()
    lines: list[str] = []
    current = prefix
    for word in words:
        candidate = f"{current} {word}" if current != prefix else f"{prefix}{word}"
        if len(candidate) > width and current != prefix:
            lines.append(current)
            current = f"{prefix}{word}"
        else:
            current = candidate
    if current != prefix:
        lines.append(current)
    return lines


def _filter_body() -> list[str]:
    """The paths-filter `filters:` document.

    The shared set is emitted as a YAML anchor rather than repeated, exactly as
    the hand-written version did: a change to the model, the tools, the data
    layer or the capability contract can break any extension, so every filter
    starts from it.
    """
    lines = ["shared: &shared"]
    lines += [f"  - '{path}'" for path in capabilities.shared_ci_paths()]
    for entry in capabilities.ci_filters():
        lines.append(f"{entry.name}:")
        lines.append("  - *shared")
        for path in entry.paths:
            note = entry.path_notes.get(path)
            if note:
                lines += _wrap(note, 78, "  # ")
            lines.append(f"  - '{path}'")
    return lines


#: Region name -> (path, the lines to put between the markers).
REGIONS: dict[str, tuple[Path, list[str]]] = {}


def _regions() -> dict[str, tuple[Path, list[str]]]:
    return {
        "filter-outputs": (CI_EXTENSIONS, _filter_outputs()),
        "filter-paths": (CI_EXTENSIONS, _filter_body()),
    }


def _replace(text: str, name: str, body: list[str]) -> str:
    """Swap the body of one generated region, preserving its indentation."""
    begin = BEGIN.format(name=name)
    end = END.format(name=name)
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == begin]
    ends = [i for i, line in enumerate(lines) if line.strip() == end]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        raise SystemExit(
            f"region {name!r}: expected exactly one begin and one end marker, "
            f"found {len(starts)} and {len(ends)}. The markers are\n"
            f"  {begin}\n  {end}"
        )
    indent = lines[starts[0]][: len(lines[starts[0]]) - len(lines[starts[0]].lstrip())]
    rendered = [f"{indent}{line}" if line else "" for line in body]
    return "\n".join(lines[: starts[0] + 1] + rendered + lines[ends[0] :]) + "\n"


def render(path: Path) -> str:
    """The full text one workflow file should have, given the manifest."""
    text = path.read_text(encoding="utf-8")
    for name, (owner, body) in _regions().items():
        if owner == path:
            text = _replace(text, name, body)
    return text


def files() -> list[Path]:
    seen: list[Path] = []
    for owner, _ in _regions().values():
        if owner not in seen:
            seen.append(owner)
    return seen


def drift() -> list[Path]:
    """The workflow files whose generated regions no longer match the manifest."""
    return [
        path for path in files() if path.read_text(encoding="utf-8") != render(path)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the files")
    parser.add_argument("--check", action="store_true", help="exit 1 on drift")
    args = parser.parse_args()

    problems = capabilities.problems()
    if problems:
        print("capabilities.toml is not valid, so nothing was generated:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    if args.write:
        for path in files():
            rendered = render(path)
            if path.read_text(encoding="utf-8") == rendered:
                print(f"unchanged  {path.relative_to(REPO_ROOT)}")
                continue
            path.write_text(rendered, encoding="utf-8")
            print(f"written    {path.relative_to(REPO_ROOT)}")
        return 0

    stale = drift()
    for path in stale:
        print(f"STALE      {path.relative_to(REPO_ROOT)}")
    if stale:
        print(
            "\nThe generated regions disagree with tests/architecture/"
            "capabilities.toml. Edit the manifest, never the region, then run:\n"
            f"    python3 {GENERATOR} --write"
        )
        return 1
    for path in files():
        print(f"in sync    {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
