# The Grasshopper worker

The Grasshopper plugin is written in C# and never runs Python inside Rhino. Everything `compas_acoustics` computes runs
in the *worker*, a separate Python 3.12 process. This page describes how the plugin and the worker talk to each other.

## What runs where

Every acoustics computation is a call to the worker, from building a source or a material to running a simulation.
There are two kinds of calls:

- **Synchronous calls**, for quick work: Source, Receiver, Acoustic Object, Model, Material Library, Construct
  Material, Regularized Fitness, Scattering Sample, Polar Preview, and the Audio Player's loading and playback.
- **Background runs**, for long work: the Simulate components, Analyse IR, Auralise, Scattering Lab, and the
  Visualise components. These keep the canvas responsive. The component polls the worker for its stage and can cancel
  the run.

Some components never call the worker. Deconstruct Material only unpacks a material, Plot 2D draws in C#, and Worker
manages the worker itself. Previews and the playback of rays also run in C#, on data the worker
already returned.

## The environment

The Worker component's **Install** creates a uv-managed CPython 3.12 environment with `compas_acoustics` in `~/.compas_acoustics` and
records its interpreter in `~/.compas_acoustics/worker.json`. A Python script can use the same worker through
`compas_acoustics.worker.client()`.

### Use another interpreter

To run the worker from another Python, for example an environment with a development checkout of `compas_acoustics`,
set the environment variable `COMPAS_ACOUSTICS_WORKER_PYTHON` to that interpreter's path. The plugin and
`compas_acoustics.worker.client()` use it instead of the interpreter in `worker.json`, as long as the file exists.

The interpreter needs Python 3.11 or later and a `compas_acoustics` that matches the plugin's version and protobuf
schema (see [Compatibility](#compatibility)). For a checkout, `pip install -e .` in that environment.

The plugin reads the variable from Rhino's process, so set it before Rhino starts:

**Windows:** open *Edit the system environment variables*, then *Environment Variables…*, and add a user variable:

```
COMPAS_ACOUSTICS_WORKER_PYTHON = C:\path\to\venv\Scripts\python.exe
```

Then restart Rhino.

**macOS:** Rhino started from the Dock or Finder doesn't see variables exported in `~/.zshrc`. Either start Rhino from
a terminal:

```bash
COMPAS_ACOUSTICS_WORKER_PYTHON=~/venvs/acoustics/bin/python \
  "/Applications/Rhino 8.app/Contents/MacOS/Rhinoceros"
```

or set it for all apps until the next restart of the computer, and then start Rhino as usual:

```bash
launchctl setenv COMPAS_ACOUSTICS_WORKER_PYTHON ~/venvs/acoustics/bin/python
```

The [Worker](../grasshopper/components/CA_Worker.md) component's `python` output shows which interpreter the plugin
uses.

## The protocol

Every Rhino session starts its own worker: the plugin runs `python -m compas_acoustics.worker.service` on a free port
of `127.0.0.1` and shares a random token with it. The worker answers only requests that carry the token. Every call is an HTTP request whose body is a protobuf message with the function's name and
arguments. The worker answers with a protobuf message, too.

Each `compas_acoustics` data type has its own protobuf message, defined in
`src/compas_acoustics/pb/protobuf_defs/compas_acoustics/pb/generated/acoustics.proto`. The conversions are registered
with `compas_pb` on the Python side and with CompasPb on the C# side. Objects on Grasshopper wires are saved in `.gh`
files as the same protobuf bytes, so a saved definition keeps its data without a running worker.

## Compatibility

When the worker starts, the plugin checks the worker's `compas_acoustics` version and a hash of its message schema. If
either one doesn't match the plugin, the plugin stops that worker and asks the user to press **Install** on the Worker component again. A
change to `acoustics.proto` therefore needs a new worker, and the C# test `Schema_Hash_MatchesTheProtoFiles` checks
that the plugin's copy of the hash is up to date.

## Lifetime

The worker starts with the first call of a Rhino session and runs up to half the CPU cores' worth of background runs at
once, at most four. If it stops answering, the plugin restarts it once. It stops with Rhino, and it also exits on its
own when Rhino's process ends. Its log is opened with **Open worker log** in any component's right-click menu.
