# Contributing to the documentation

The documentation is built with MkDocs. Every page is written by hand except the Grasshopper component reference,
which is generated from the plugin. The build checks that the committed component screenshots still match their
components and fails, with instructions, when they do not.

## Build the documentation

```bash
pip install -e ".[dev,docs]"
invoke docs
```

`invoke docs` first runs `invoke docs-components` (which generates the component pages and runs the checks), then
builds the HTML into `dist/docs`. A plain `mkdocs build` (or `mkdocs serve`) and the CI build run the same generator,
through the hook in `docs/_ext/mkdocs_hooks.py`. The CI builds with `--strict`: a warning, such as a broken link or a
missing image, fails it.

## Add an example

Each example is one folder that holds everything it needs: the script or definition, its images and its page.
Python examples are in `docs/python/examples/`, Grasshopper examples in `docs/grasshopper/examples/`; the two
lists are independent. `examples/` at the root of the repository only points here.

```text
docs/grasshopper/examples/
  index.md                    the list of examples
  <name>/
    index.md                  the page
    <name>.ghx                the definition
    canvas.png                the whole Grasshopper canvas
    viewport.png              the Rhino viewport (or viewport.gif, an animation)
    viewport_<view>.png       further viewports, if any (.png or .gif)
docs/python/examples/
  index.md
  <name>/
    index.md
    <name>.py                 the script
    scene.png                 the scene in the COMPAS viewer, before the script computes anything
    figure_<n>.png            each matplotlib figure it shows, from 1
    viewer_<n>.png            each COMPAS viewer it opens, from 1
    ...                       any file the script reads, such as an .obj
```

`<name>` is lowercase with underscores, and the folder, the `.ghx` or `.py` and the page's links all use the same
one. An example that exists in both Python and Grasshopper has the same name in both folders.

### A Grasshopper example

1. Save the definition as `docs/grasshopper/examples/<name>/<name>.ghx`: as `.ghx` (XML, so that git can diff it),
   with each stage in a labelled group. Internalise its geometry (right-click a parameter, *Internalise data*) so
   that it opens without a Rhino model.
2. Save the images into the same folder: `canvas.png` (in Grasshopper, *File > Export Quick Image* or *Export
   Hi-Res Image*) and `viewport.png` or `viewport.gif` (a capture or a recording of the Rhino viewport). Keep GIFs
   short; they are committed.
3. Write `index.md`:

    ````markdown
    # The title of the example

    A paragraph on what the definition does.

    Download the definition: [<name>.ghx](<name>.ghx)

    ![The definition on the Grasshopper canvas](canvas.png)

    ![The Rhino viewport](viewport.png)

    ## Walkthrough

    1. **Group name.** What the group does. Link each component to its page, as
       [Source](../../components/CA_Source.md).
    ````

4. Add a link to `docs/grasshopper/examples/index.md`, in a paragraph of its own: `[The title](<name>/index.md)`.
5. If there is a Python example of the same name, link it: `[Python](../../../python/examples/<name>/index.md)`.

The component pages list, under *Used in*, the examples whose `.ghx` uses them; the generator finds them by name
(`<name>/<name>.ghx`).

### A Python example

Each Python example page is a short tutorial: it builds the script step by step, explains each step, and ends with
the whole script.

1. Save the script as `docs/python/examples/<name>/<name>.py`, starting with a one-line docstring, its title. Use
   plain `#` comments to mark its parts. A file the script reads goes in the same folder, read from there with
   `os.path.join(os.path.dirname(os.path.abspath(__file__)), "file.obj")`.
2. Run it and save what it shows into the same folder: `scene.png` for a COMPAS viewer of the scene before the
   script computes anything, `figure_<n>.png` for each matplotlib figure, `viewer_<n>.png` for a screenshot of each
   COMPAS viewer the script opens.
3. Write `index.md` in these sections:

    * **The title and an introduction**: what the script does, starting with "This example ...", and a link to the
      Grasshopper example of the same name, if there is one.
    * **Setup**: the commands that create an environment and install `compas_acoustics` (and `compas_viewer` if the
      script opens a viewer), and the name of the file to create.
    * **The steps**: one `###` heading per step ("First step: ...", "Second step: ..."), each with a sentence or two
      and its lines of the script. A step that only checks the scene in the viewer shows `scene.png`; the whole
      script leaves that step out. The last step gives the command that runs the script, then what it prints and the
      figures it shows.
    * **The whole script**: a download link, and the script included with a snippet, so that the page always shows
      the current file.
    * **Conclusion**: what the reader did and what to try next.

    The steps and the output are written by hand. The whole script comes from the file:

    ````markdown
    ## The whole script

    Here is the whole script in one piece, ready to copy, paste and run. You can also download it:
    [<name>.py](<name>.py).

    ```python
    ;--8<-- "docs/python/examples/<name>/<name>.py"
    ```
    ````

4. Add a link to `docs/python/examples/index.md`, in a paragraph of its own: `[The title](<name>/index.md)`.

### Then

Run `mkdocs build --strict` (or `mkdocs serve`) and read the page: a broken link or a missing image fails the build.
Commit the folder and the changed `index.md`.

When an example changes, update its steps, its printed output and its images with it; nothing checks that they
still match. The introduction page shows viewports of the Grasshopper examples `billiard`, `visualise_energy_map` and
`rays`.

## The component reference

The generator is `docs/_ext/ghcomponents`. It writes `docs/grasshopper/components/`, which git ignores; edit its
sources instead:

* `src/compas_acoustics_ghcsharp/CompasAcoustics.Grasshopper/Components/Specs/<CA_name>/metadata.json` and `icon.png`;
* the panel order from `ComponentBase.Subcategories` in `ComponentBase.cs`, and the GUIDs from the C# classes;
* `docs/grasshopper/python_equivalents.json`;
* `docs/grasshopper/notes/<CA_name>.md`: text added to a component's page under *Notes*. Link other components
  relative to the generated page, as `[Source](CA_Source.md)`;
* `docs/_images/components/<CA_name>.png`, the screenshot;
* `docs/_images/icons/<CA_name>.png`, each icon at four times the size, which the pages use instead of `icon.png`.

`docs/_images/fingerprints.json` records the port names of each component when its screenshot was taken. The checks
compare it with the components.

### Make the screenshots

Component screenshots
:   Need Rhino 8 with the current plugin installed (`invoke yakerize`, then install the `.yak` of `dist/yak_package`).
    Open Rhino 8 and Grasshopper, open `docs/_tools/capture_grasshopper.py` in Rhino's ScriptEditor and run it. It
    captures what is missing or out of date and updates the fingerprints. Set `ALL = True` at the top of the script
    to capture everything. Commit `docs/_images/`.

Component icons
:   `tools/icons.py` draws them. After a change to an icon, run `python tools/icons.py`: it writes the plugin's
    `icon.png` and the large copy in `docs/_images/icons/`. `tests/test_icons.py` fails when either is out of date.

## When the build fails

Each failure names what is wrong and how to fix it. The sections below repeat the fix for each kind.

### Component screenshots are out of date { #screenshots }

A component has no screenshot, or its ports changed since the screenshot was taken (the message names the ports
added or removed). Make the screenshots as above and commit `docs/_images/`.

### A component is in an unknown panel { #subcategories }

A component's `subcategory` in its `metadata.json` is not in `ComponentBase.Subcategories` in
`src/compas_acoustics_ghcsharp/CompasAcoustics.Grasshopper/Components/ComponentBase.cs`. Add it there, where its
place in the list sets its place in the ribbon and in the docs.

### A component has no Python equivalent entry { #python-equivalents }

Every component needs an entry in `docs/grasshopper/python_equivalents.json`: the dotted path of the
`compas_acoustics` class or function it corresponds to, or `null` for a component that exists only in
Grasshopper.

## Before a release

1. Run `capture_grasshopper.py` with `ALL = True`: a plugin change can alter a component without changing its ports.
2. Rerun the Python examples and reopen the Grasshopper examples; update the images and printed output that changed.
3. `mkdocs build --strict` and read the changed pages.
