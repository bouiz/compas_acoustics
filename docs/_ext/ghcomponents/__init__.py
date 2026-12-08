"""Generated pages of the documentation: the Grasshopper component reference.

``generate()`` writes docs/grasshopper/components/ (gitignored) and checks that the committed component screenshots
in docs/_images/components/ match their components. ``invoke docs-components`` and the MkDocs build
(docs/_ext/mkdocs_hooks.py) call it. The example pages are written by hand; see docs/developer_guide/docs.md.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import checks
from . import render
from .examples import components_in
from .examples import definitions
from .fingerprints import load
from .fingerprints import stale_components
from .specs import COMPONENT_BASE_CS
from .specs import CSHARP_DIR
from .specs import REPO
from .specs import SPECS_DIR
from .specs import load_components
from .specs import read_component_guids
from .specs import read_subcategory_order


class DocsCheckError(Exception):
    """The documentation's images or sources are out of step; the message says what and how to fix it."""


@dataclass
class Paths:
    specs: Path
    component_base_cs: Path
    csharp: Path
    examples: Path
    docs: Path
    images: Path
    equivalents: Path
    notes: Path

    @classmethod
    def default(cls) -> "Paths":
        docs = REPO / "docs"
        return cls(
            specs=SPECS_DIR,
            component_base_cs=COMPONENT_BASE_CS,
            csharp=CSHARP_DIR,
            examples=docs / "grasshopper" / "examples",
            docs=docs,
            images=docs / "_images",
            equivalents=docs / "grasshopper" / "python_equivalents.json",
            notes=docs / "grasshopper" / "notes",
        )


class _Writer:
    """Writes files only when their content changed, and remembers what it wrote."""

    def __init__(self):
        self.written = []

    def bytes(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        self.written.append(path)

    def text(self, path: Path, text: str) -> None:
        self.bytes(path, text.encode("utf-8"))


def _link(page: Path, target: Path) -> str:
    """``target`` as MkDocs reads it from ``page``: relative to the page's folder."""
    return Path(os.path.relpath(target, Path(page).parent)).as_posix()


def generate(paths: Paths | None = None, *, check: bool = True) -> list[Path]:
    """Write the component pages; with ``check``, raise DocsCheckError listing every problem found."""
    paths = paths or Paths.default()
    components = load_components(paths.specs)
    order = read_subcategory_order(paths.component_base_cs)
    guids = read_component_guids(paths.csharp)
    equivalents = json.loads(paths.equivalents.read_text(encoding="utf-8")) if paths.equivalents.exists() else {}
    fingerprints = load(paths.images / "fingerprints.json")

    gh_components = paths.docs / "grasshopper" / "components"
    out = _Writer()

    used_in = {}
    for name, ghx in definitions(paths.examples).items():
        for key in components_in(ghx, guids):
            used_in.setdefault(key, []).append(name)

    for c in components:
        large = paths.images / "icons" / (c.key + ".png")  # tools/icons.py draws it at four times the size
        out.bytes(gh_components / "_icons" / (c.key + ".png"), (large if large.exists() else c.icon).read_bytes())
        notes = paths.notes / (c.key + ".md")
        page = gh_components / (c.key + ".md")
        out.text(
            page,
            render.component_page(
                c,
                image=_link(page, paths.images / "components" / (c.key + ".png")),
                icon="_icons/{}.png".format(c.key),
                notes=notes if notes.exists() else None,
                used_in=sorted(used_in.get(c.key, [])),
                python=equivalents.get(c.key),
            ),
        )
    out.text(gh_components / "index.md", render.overview_page(components, order, lambda c: "_icons/{}.png".format(c.key)))

    for path in gh_components.rglob("*"):
        if path.is_file() and path not in out.written:
            path.unlink()

    if check:
        report = checks.run(
            components=stale_components(components, fingerprints, paths.images),
            unknown_subcategories=[(c.key, c.subcategory) for c in components if c.subcategory not in order],
            missing_equivalents=[c.key for c in components if c.key not in equivalents],
        )
        if report:
            raise DocsCheckError("The documentation is out of step with its sources.\n\n" + "\n\n".join(report))
    return out.written
