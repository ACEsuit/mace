"""Installing a plugin distribution beside the tested packages, for a test.

A distribution is a ``.dist-info`` directory on ``sys.path``: its metadata is
all ``importlib.metadata`` reads, so an entry point declared there is found
the way an installed third-party package's is.
"""

from collections.abc import Mapping, Sequence


def install_distribution(path, monkeypatch, name, entry_points) -> None:
    """Declare ``entry_points`` in a distribution ``name`` under ``path`` and
    put ``path`` on ``sys.path`` for the test.

    Args:
        path: A directory of the test's own, such as ``tmp_path``.
        monkeypatch: The test's ``monkeypatch``, which undoes the path.
        name: The distribution's name, unique under ``path``.
        entry_points: ``{group: ["name = module:object", ...]}``.
    """
    assert isinstance(entry_points, Mapping)
    info = path / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
    )
    sections = [
        f"[{group}]\n" + "\n".join(lines)
        for group, lines in entry_points.items()
        if isinstance(lines, Sequence)
    ]
    (info / "entry_points.txt").write_text("\n\n".join(sections) + "\n")
    monkeypatch.syspath_prepend(str(path))
