"""The Grasshopper examples, read only to list on each component's page the examples that use it.

The example pages themselves are written by hand: docs/grasshopper/examples/<name>/index.md, next to <name>.ghx.
"""

from __future__ import annotations

from pathlib import Path


def definitions(examples_dir: Path) -> dict[str, Path]:
    """The example definitions, ``<name>/<name>.ghx`` in ``examples_dir``, by name."""
    return {p.parent.name: p for p in sorted(Path(examples_dir).glob("*/*.ghx")) if p.stem == p.parent.name}


def components_in(ghx: Path, guids: dict[str, str]) -> set[str]:
    """The components whose GUID occurs in a .ghx file."""
    text = Path(ghx).read_text(encoding="utf-8").lower()
    return {key for key, guid in guids.items() if guid in text}
