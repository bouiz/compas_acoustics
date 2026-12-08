[![Made with COMPAS](https://compas.dev/badge.svg)](https://compas.dev)

# compas_acoustics

compas_acoustics simulates, analyses and auralises the acoustics of rooms modelled with COMPAS or in Rhino and Grasshopper. It computes impulse responses with the image source method and ray tracing (Mono), and with a hybrid engine of image sources, edge diffraction and a directional feedback delay network (Binaural, Ambisonics); it derives room acoustic parameters (ISO 3382) from them and convolves them with anechoic recordings to listen to a design.

## Features

- **Simulation methods**: `Mono` (image sources and ray tracing, with pyroomacoustics), `Binaural` and `Ambisonics` (a hybrid of image sources, edge diffraction and a directional feedback delay network), all through `scene.simulate`.
- **Analysis**: reverberation times, clarity and definition, direct-to-reverberant ratio, lateral fraction, stage support, strength and STI from an impulse response (`Analyser`).
- **Auralisation**: convolve mono, binaural or ambisonic responses with anechoic recordings (`Auraliser`), and play them (`AudioPlayer`).
- **Materials library**: absorbing and scattering materials in categories, searchable from Python and Grasshopper.
- **Grasshopper plugin**: components for Rhino 8 on Windows and macOS that run every computation in a Python worker.

## Installation

The [installation guide](https://gramaziokohler.github.io/compas_acoustics/latest/installation.html) has the details.

**Python** (3.9 or newer; the `Binaural` and `Ambisonics` methods need 3.11 or newer):

```bash
pip install compas_acoustics
```

**Rhino 8 / Grasshopper** (Windows and macOS): install `compas_acoustics` from Rhino's Package Manager and restart
Rhino. Then place the **Worker** component (Util panel) in Grasshopper and press **Install**: it creates the
worker, the Python 3.12 environment the components compute in.

For development, [CONTRIBUTING.md](https://github.com/gramaziokohler/compas_acoustics/blob/main/CONTRIBUTING.md) describes the setup and the workflow.

## Getting started

To get started with `compas_acoustics` look at the [Python](https://gramaziokohler.github.io/compas_acoustics/latest/python/examples/index.html) and [Grasshopper](https://gramaziokohler.github.io/compas_acoustics/latest/grasshopper/examples/index.html) examples.

## Documentation

The [online documentation](https://gramaziokohler.github.io/compas_acoustics) has the installation guide, step-by-step
Python examples, Grasshopper examples, a reference of every Grasshopper component, troubleshooting, and the API
reference.

## License

The code is released under the [MIT license](https://github.com/gramaziokohler/compas_acoustics/blob/main/LICENSE). The package also ships data under its own licences, some
stricter than MIT: the HRTF set of `Binaural` is CC BY-SA 3.0 (share-alike), and the two speech recordings are
CC BY-NC 4.0 (no commercial use). The [License and credits](https://gramaziokohler.github.io/compas_acoustics/latest/license.html)
page lists every source and its licence.

## Issue Tracker

If you find a bug or if you have a problem with running the code, please file an issue on the [Issue Tracker](https://github.com/gramaziokohler/compas_acoustics/issues).
