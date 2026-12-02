# Installation

## Install in Python

### User

Create a environment, for example with conda:

```bash
conda create -n acoustics python=3.12
conda activate acoustics
```

Then install `compas_acoustics` from PyPI:

```bash
pip install compas_acoustics
```

If you want to install the latest `main` instead, install it from the git repository:

```bash
pip install "compas_acoustics @ git+https://github.com/gramaziokohler/compas_acoustics.git"
```

### Developer

If you wish to contribute to or modify COMPAS Acoustics, fork the repository and clone the fork

```bash
git clone https://github.com/<yourgithub_username>/compas_acoustics.git
cd compas_acoustics
```

Create a new environment if necessary

```bash
conda create -n acoustics python=3.12
conda activate acoustics
```

Install the package in editable mode with its development dependencies

```
pip install -e ".[dev, docs]"
```

See [Contributing to the documentation](developer_guide/docs.md) for building the documentation.

## Install in Grasshopper

The Grasshopper components are a compiled plugin for Rhino 8 on MacOS and Windows.

### Install

1. In Rhino
    - run `PackageManager`
    - search for `compas_acoustics`
    - install it
    - restart Rhino
2. Once you are back in Rhino, start Grasshopper and look for the **COMPAS Acoustics** tab.
3. Place the **Install Worker** component from the Util panel in the canvas.
3. Press **Install** and wait until the component says *installed*. To see the installation progress, plug the `log` output to a panel component.

The first installation downloads the worker's packages so it takes a few minutes. Rhino stays responsive, and no restart is needed afterwards.

_If it says that Rhino's Python is not set up, run once the `ScriptEditor` command in Rhino and then press **Install** again._

### The worker

The worker starts with the first component that needs it (a few seconds; half a minute the first time) and stops
with Rhino.

The **Worker** component (Util panel) shows the worker's state; every component's right-click menu has
*Open worker log*. See [Troubleshooting](troubleshooting.md) when the worker does not start. How the worker works, and
how to run it from another Python, is in the developer guide's [The Grasshopper worker](developer_guide/worker.md).

### Update

Update `compas_acoustics` in Rhino's Package Manager and restart Rhino, then press **Install** on the Install Worker
component: it replaces the worker with the newest `compas_acoustics` the plugin works with.

### Uninstall

1. Uninstall `compas_acoustics` in Rhino's Package Manager and close Rhino.
2. Delete `~/.compas_acoustics/`, which holds the worker.