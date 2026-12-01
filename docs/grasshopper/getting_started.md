# Getting started in Grasshopper

After [installing the plugin](../installation/grasshopper.md), the components are in the **COMPAS Acoustics** tab,
in panels from left to right in the order a definition uses them. [Concepts](../concepts.md) explains the terms.

## How a definition flows

1. **Elements.** Turn Rhino geometry into acoustic objects: pick a material from the
   [Material Library](components/CA_Material_Library.md) or make one with
   [Construct Material](components/CA_Construct_Material.md), then give each mesh (or closed polyline) its
   material in [Acoustic Object](components/CA_Acoustic_Object.md); turn Breps into meshes with Mesh Brep first. Place a [Source](components/CA_Source.md) and a
   [Receiver](components/CA_Receiver.md).
2. **Model.** Collect objects, sources and receivers in an [Acoustic Scene](components/CA_Model.md).
3. **Simulation.** Run [Simulate Mono](components/CA_Simulate_Mono.md),
   [Simulate Binaural](components/CA_Simulate_Binaural.md) or [Simulate Ambisonics](components/CA_Simulate_Ambisonics.md).
   They return the impulse responses, one per source and receiver (`irs`), which go straight to the next components.
4. **Analysis.** [Analyse Impulse Response](components/CA_Analyse_IR.md) gives the room acoustic parameters of the
   source and receiver its dropdowns choose (all, or one), and [Plot 2D](components/CA_Plot_2D.md) draws them on the
   canvas, all parameters or the one its dropdown names. Several pairs or scenes share a chart, see
   [Comparing results in Plot 2D](#comparing-results-in-plot-2d).
5. **Auralisation.** [Auralise](components/CA_Auralise.md) convolves a recording (the Anechoic sound dropdown: a bundled
   anechoic recording, or a file of yours with Load...) with the responses of the pairs its dropdowns choose, or adds the
   sources, see [Auralising several sources](#auralising-several-sources); [Audio Player](components/CA_Audio_Player.md), in the
   same panel, plays it.
6. **Display.** Show reflection paths, rays, a billiard of sound particles or an energy map with its
   [colour bar](#reading-the-energy-map) in the Rhino viewport.

[A simple simulation in a shoebox room](examples/simple_simulation_shoebox.md) builds steps 1 to 5 for a shoebox
room. Every component is described in [Components](components/index.md).

## Using the components

Choices sit on the component bodies (switches, dropdowns, buttons); a wire into the same input wins over the
control. The long runs (simulations, analysis, auralisation, rays) work in the background: the canvas stays
responsive, the message shows the time and the worker's stage, and Cancel stops the run. The component shows the run
as cancelled at once; the worker can stay busy until the step it is in ends (see
[Troubleshooting](../troubleshooting.md#the-worker-stays-busy-after-cancel)). Material Library opens a
searchable picker on a click of its body; Plot 2D draws its charts on the canvas; the Audio Player shows the signal
(an auralisation, a file, or an impulse response from Simulate) and plays, pauses, seeks and sets the
volume.

## Comparing results in Plot 2D

[Plot 2D](components/CA_Plot_2D.md) draws all its inputs of one parameter in one chart, for example several
source-receiver pairs, or the same pair in several scenes.

* The legend names each line by what differs: the scene, the pair or both. Lines that cannot be told apart are
  numbered. The title shows what the lines have in common. Name the scenes you want to compare: scenes without names
  are numbered. The outputs of Analyse Impulse Response do not have the scene and pair in their titles; Plot 2D adds
  them.
* With several lines, the legend also gives each line's overall value, and pointing at a band shows the name and value
  of each line. Labels that do not fit are counted, for example "+3 more".
* Time and frequency responses on different grids stay in separate charts.
* A band without a value leaves a gap in its line.
* STI and LF always run from 0 to 1, and D50 from 0 to 100 %. An impulse response in dB runs from its floor to its
  peak, for example -100 to 0 dB. Other charts leave space where values come close to the top or bottom of the axis;
  reverberation times start at 0.

## Auralising several sources

When more than one source is chosen (Source on All in a scene with several sources, or several indices),
[Auralise](components/CA_Auralise.md) adds them at each receiver. A remark on the component says so.

* Each source plays the sound set on its [Source](components/CA_Source.md) component. A source without a sound is an
  error, and the sound chosen on Auralise is not used.
* There is one signal per receiver, in branch `{receiver}`. With Level on Relative, the gain comes from the same mix
  at every connected receiver.
* **Save auralisation** writes one file per receiver (`<name>_mic_<receiver>.wav`). **Save RIR** still writes every
  source-receiver pair.

Every anechoic sound is first brought to the same loudness, see [Auralisation](../concepts.md#auralisation).

## Reading the energy map

[Visualise Energy Map](components/CA_Visualise_Energy_Map.md) draws a 4 m long colour bar in the plane of the map,
centred along its right edge: as seen in the Top view or, for a wall, from the side its normal points to.

* The title is `dB(A)` or, for one band, for example `SPL 500 Hz [dB]`. Both ends are labelled to 0.1 dB, more finely
  if the scale is under about 0.5 dB, with round steps in between.
* An end that levels go past reads `<=` or `>=`: with a fixed `range`, or `<=` with points that no energy reaches.
* If all levels are equal, there is a single box with one number.
* A grey box labelled "outside" appears if parts of the map are outside the room or inside an obstacle.
* If the ends of `range` are equal or not finite, the component warns and uses the lowest and highest level instead.

Changing the band or the range updates the bar without a new run. The Preview button shows or hides the map and the
bar together.

## The worker

The components compute nothing themselves: they send the work to the *worker*, the Python 3.12 environment
the Worker component's **Install** created. It starts with the first component that needs it, a few seconds (half a
minute the first time), and stops with Rhino.

The [Worker](components/CA_Worker.md) component (Util panel) installs it, restarts it and shows its state, for example
`compas_acoustics 0.1.0, schema ok`. Every component's right-click menu has **Open worker log**, which opens the
worker's log file: read it when a component turns red and its message is not enough. During an installation every
Worker component shows the same state, log and error, and Install and Restart are dimmed.

Messages you may see:

`No worker: press Install on the Worker component.`
:   The worker was never created on this computer. Press **Install** on the [Worker](components/CA_Worker.md) component.

`The worker is being installed: recompute when the Worker component says running.`
:   No component can start a worker during an installation. Wait until the Worker component says *running*, then
    recompute the component.

`... needs compas_acoustics ...: press Install on the Worker component again.` / `schema mismatch: press Install`
:   The versions or message schemas of the plugin and the worker do not match, for example after an update. The second
    message is on the body of the Worker component. Press **Install** on it.

`The worker does not answer: ... Recompute to start it again.`
:   The worker stopped (or was stopped). Recompute the component.

More in [Troubleshooting](../troubleshooting.md).
