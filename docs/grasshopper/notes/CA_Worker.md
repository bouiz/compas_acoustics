The component sets up once on your computer. You don't start or stop it: it starts by itself when a component first needs
it, which takes a few seconds (about half a minute the very first time), and closes with Rhino.

This component installs the worker, restarts it and shows its state, for example `compas_acoustics 0.2.0, schema ok`. During an installation every Worker component shows the same state, log and error, and dims Install and Restart. Every component's right-click menu has **Open worker log**, which opens the worker's log file: read it when a component turns red and its message is not enough.

**Install** creates the worker with a `compas_acoustics` version this plugin works with, and the same message schema,
and starts it. It asks before it replaces an installed worker. The first installation can download several GB and
take a few minutes. **Restart** stops the worker and starts it again, and **Open log** opens what it printed.

Messages you may see:

`No worker: press Install on the Worker component.`
:   The worker was never created on this computer. Press **Install** on this component.

`The worker is being installed: recompute when the Worker component says running.`
:   No component can start a worker during an installation. Wait until the Worker component says *running*, then
    recompute the component.

`... needs compas_acoustics ...: press Install on the Worker component again.` / `schema mismatch: press Install`
:   The versions or message schemas of the plugin and the worker do not match, for example after an update. The second
    message is on the body of this component. Press **Install** on it.

`The worker does not answer: ... Recompute to start it again.`
:   The worker stopped, or someone stopped it. Recompute the component.

More in [Troubleshooting](../../troubleshooting.md). The developer guide's
[The Grasshopper worker](../../developer_guide/worker.md) describes how the worker works inside.