# Contributing

Contributions are welcome and very much appreciated!

## Code contributions

We accept code contributions through pull requests.
In short, this is how that works.

1. Fork [the repository](https://github.com/gramaziokohler/compas_acoustics) and clone the fork:

   ```bash
   git clone https://github.com/<yourgithub_username>/compas_acoustics.git
   cd compas_acoustics
   ```

2. Create an environment, for example with conda, and install the package in editable mode with its development and
   documentation dependencies:

   ```bash
   conda create -n acoustics python=3.12
   conda activate acoustics
   pip install -e ".[dev,docs]"
   ```

3. Make sure all tests pass:

   ```bash
   invoke test
   ```

4. Start making your changes on a branch off **main**.
5. Make sure lint and all tests still pass:

   ```bash
   invoke lint
   invoke test
   ```

   If you changed the Grasshopper plugin (`src/compas_acoustics_ghcsharp/`), also run its tests (they need the .NET 8 SDK):

   ```bash
   dotnet test src/compas_acoustics_ghcsharp/CompasAcoustics.sln
   ```

6. Add a line about your change to the `Unreleased` section of `CHANGELOG.md`.
7. Add yourself to the authors in `CITATION.cff`, the only list of authors edited by hand: `invoke sync-authors`
   copies it into `pyproject.toml` on release, and the docs read it when they are built.
8. Commit your changes and push your branch to GitHub.
9. Create a [pull request](https://help.github.com/articles/about-pull-requests/) through the GitHub website.

During development, use [pyinvoke](http://docs.pyinvoke.org/) tasks on the
command line to ease recurring operations:

* `invoke clean`: Clean all generated artifacts.
* `invoke check`: Run various code and documentation style checks.
* `invoke docs`: Generate the component pages and build the documentation.
* `invoke test`: Run all tests and checks in one swift command.
* `invoke bench`: Time the benchmark rooms and hash their results. A pull request that changes speed or memory quotes
  a comparison of before and after; `benchmarks/README.md` says how.
* `invoke`: Show available tasks.

## Grasshopper plugin development

The plugin is `src/compas_acoustics_ghcsharp/CompasAcoustics.sln`: build it with `invoke build-gha` (or `dotnet build`),
and test it with `dotnet test` as step 5 describes.
Each component takes its names, descriptions, ports and icon from `src/compas_acoustics_ghcsharp/CompasAcoustics.Grasshopper/Components/Specs/<CA_name>/`.
After a change to `src/compas_acoustics/pb/protobuf_defs/compas_acoustics/pb/generated/acoustics.proto`, run `invoke generate` (Python and C# bindings)
and `python tests/pb_fixtures/generate.py` (the payloads the C# tests read).

## Materials library

Materials are grouped in categories (`MaterialCategory`). To update the materials that come from pyroomacoustics, run:

```bash
python tools/import_backend_materials.py
```

## Documentation

The documentation is built with MkDocs from `docs/`. How to build it, add an example, and update the Grasshopper
component screenshots is in
[Contributing to the documentation](https://gramaziokohler.github.io/compas_acoustics/latest/developer_guide/docs.html).
How the Grasshopper plugin talks to its Python worker is in
[The Grasshopper worker](https://gramaziokohler.github.io/compas_acoustics/latest/developer_guide/worker.html).

## Bug reports

When [reporting a bug](https://github.com/gramaziokohler/compas_acoustics/issues) please include:

* Operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

## Feature requests

When [proposing a new feature](https://github.com/gramaziokohler/compas_acoustics/issues) please include:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
