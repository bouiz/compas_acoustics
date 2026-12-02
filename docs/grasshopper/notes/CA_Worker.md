The component sets up once on your computer. You don't start or stop it: it starts by itself when a component first needs
it, which takes a few seconds (about half a minute the very first time), and closes with Rhino.

This component shows its state, for example `compas_acoustics 0.2.0, schema ok`. Every component's right-click menu has **Open worker log**, which opens the worker's log file: read it when a component turns red and its message is not enough.

Messages you may see:

`No worker: use the Install Worker component.`
:   The worker was never created on this computer. Press **Install** on the [Install Worker](CA_Install_Worker.md) component.

`... is not this version's ...: use Install Worker again.` / `schema mismatch: use Install Worker again`
:   The plugin and the worker come from different releases, for example after an update. Press **Install** on the
    Install Worker component.

`The worker does not answer: ... Recompute to start it again.`
:   The worker stopped (or was stopped). Recompute the component.

More in [Troubleshooting](../../troubleshooting.md). How the worker works inside is described for developers in
[The Grasshopper worker](../../developer_guide/worker.md).