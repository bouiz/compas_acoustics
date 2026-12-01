# Troubleshooting

Each entry gives the symptom, its usual cause and the fix. When none fits, open the worker log (right-click any
component, **Open worker log**) and [report an issue](https://github.com/gramaziokohler/compas_acoustics/issues)
with the log, your operating system and the Rhino version.

## The worker does not start

**Symptom:** components stay red with *The worker at ... could not be started*, *exited while starting* or *did not
answer within ... s*.

**Cause:** the worker's Python environment is missing or broken, often after an interrupted first installation
(it downloads several GB), or something blocks local connections on `127.0.0.1`.

**Fix:** press **Install** on the Worker component and wait until it says *running*. Check that a firewall or
security tool allows Rhino's local connections. The log names the Python it tried to start.

## The worker is being installed

**Symptom:** *The worker is being installed: recompute when the Worker component says running.*

**Cause:** an installation is running, perhaps started on another Worker component. No component can start a worker
until it ends.

**Fix:** wait until the Worker component says *running*, then recompute the component. If the installation fails, see
[If an installation fails](installation/grasshopper.md#if-an-installation-fails).

## "Press Install on the Worker component again"

**Symptom:** *... runs compas_acoustics ..., the Grasshopper plugin ... needs compas_acoustics ...: press Install on
the Worker component again*, or *schema mismatch: press Install* on the Worker component.

**Cause:** the plugin and the worker come from different releases, for example after updating only one of them, or
`COMPAS_ACOUSTICS_WORKER_PYTHON` points at an environment with another version.

**Fix:** press **Install** on the Worker component, which installs the plugin's version. If you set
`COMPAS_ACOUSTICS_WORKER_PYTHON`, install the same `compas_acoustics` version there or unset it.

## The worker stays busy after Cancel

**Symptom:** the component shows the run as cancelled, but the worker is still busy.

**Cause:** Cancel takes effect when the current step ends. A ray trace that has started runs to its end. A run that
waits for its [extra search processes](#extra-python-processes-during-a-simulation) stops almost at once.

Ray-traced simulations that overlap in one worker or Python process take turns for their image source searches and
ray traces, so that each gives the same responses as on its own; rendering can still overlap. Cancel does not end the
wait for another simulation's search and trace. After the wait, a cancelled run does not start a ray trace of its own.
If it does not trace its own responses or reference, it can still do one image source search before it stops. This
applies to Simulate Mono without ray tracing, and to Simulate Binaural and Simulate Ambisonics with connected Mono
responses or an Eyring or Sabine tail.

**Fix:** none is needed; the worker is free when the step ends.

## Extra Python processes during a simulation

**Symptom:** Activity Monitor or Task Manager shows extra Python processes.

**Cause:** a long image source search (estimated at 4 s or more for all sources) runs at the same time as the ray
trace, in up to one extra process per source, with one core left for the trace. Each search process needs at least
about 170 MB. A small extra process stops them if the worker or script ends. This applies to Mono with ray tracing,
and to Binaural and Ambisonics when they trace their own reference, but not to responses passed in as the reference,
such as Mono responses connected in Grasshopper.

**Fix:** none is needed. Python scripts do not need an `if __name__ == "__main__":` guard for this. Where Python runs
inside another program and `sys.executable` is not a Python program, the search runs without extra processes.

## The image source search in processes of its own failed

**Symptom:** the warning *The image source search in processes of its own failed (...): it runs in this one, which is
slower.*

**Cause:** the extra processes could not be started or failed; the brackets say why.

**Fix:** none is needed for the result: the run starts again without the extra processes and gives the same
responses, more slowly.

## A simulation uses a lot of memory

**Symptom:** memory use is high while Binaural or Ambisonics renders.

**Cause:** they render several source-receiver pairs at once, as many as are estimated to fit in half of the
computer's memory. One pair always runs, even if it needs more.

**Fix:** none is needed; the number of pairs follows the computer's memory.

## Binaural or Ambisonics is missing in Python

**Symptom:** `ca.Binaural` or `ca.Ambisonics` raises `ImportError: ... needs Python >= 3.11`.

**Cause:** they need Python 3.11 or newer (pyFDN, spharpy and multislope); on 3.9 and 3.10, Rhino 8's Python among
them, `compas_acoustics` leaves them out.

**Fix:** use an environment with Python 3.11 or newer. In Grasshopper the Simulate Binaural and Simulate Ambisonics
components work anyway: they run in the worker, which has Python 3.12.

## macOS blocks the plugin

**Symptom:** Grasshopper does not load `CompasAcoustics.gha`, or macOS says the file cannot be checked.

**Cause:** files downloaded from the internet carry the quarantine attribute.

**Fix:** remove it from the plugin folder (Grasshopper: *File > Special Folders > Components Folder*), then restart
Rhino:

```bash
xattr -dr com.apple.quarantine "<Components Folder>/compas_acoustics"
```

## Windows blocks the plugin

**Symptom:** Grasshopper reports the plugin as blocked.

**Fix:** in the Components Folder, right-click each file of `compas_acoustics`, choose *Properties* and tick
*Unblock*; restart Rhino.

## Old components appear next to the new ones

**Symptom:** an older version of a component (for example an Audio Player) appears, or Grasshopper reports a
component ID conflict.

**Cause:** a copy installed another way: a plugin in Grasshopper's Libraries folder from an earlier installer, CPython
components (`.ghuser`) of an earlier version in UserObjects, or a developer build folder listed in Grasshopper's settings.

**Fix:** delete the `compas_acoustics` folder from *File > Special Folders > Components Folder* and `compas_acoustics`
files from *File > Special Folders > User Object Folder*, remove extra folders listed by Rhino's
`GrasshopperDeveloperSettings` command, and restart Rhino.

## Where the logs are

* The worker's log: right-click any component, **Open worker log**. It is a temporary file named
  `compas_acoustics_worker_<process>.log`, one per Rhino session.
* The installation's log: the `log` output of the Worker component.
* The worker's environment: `~/.compas_acoustics/worker.json` names its Python.
