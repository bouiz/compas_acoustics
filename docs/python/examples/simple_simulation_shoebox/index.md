# A simple simulation in a shoebox room

This example builds a shoebox room from scratch in Python, gives each of its surfaces its own material, simulates the
room's impulse response with image sources and ray tracing, and analyses it. You can follow it step by step, or jump
to [the whole script](#the-whole-script) and run it right away.

A similar simulation in Grasshopper: [A simple simulation in a shoebox room](../../../grasshopper/examples/simple_simulation_shoebox/index.md).

## Setup

Create a new environment and install COMPAS Acoustics and the COMPAS viewer.
```bash
conda create -n acoustics python=3.12
conda activate acoustics
pip install compas_acoustics compas_viewer
```

Create a python file called `simple_simulation_shoebox.py`. Each of the following steps adds a few lines to it.

## Simulate a shoebox room

A simulation needs three things: a scene that holds the room, the sources and the receivers; materials that tell the
simulation how each surface absorbs and scatters sound; and a method that computes the sound's travel from each source
to each receiver.

### First step: a source and a receiver

Let's start with an empty scene and place a source and a receiver in it. Their directions make them face each other.

```python
from compas.geometry import Vector

import compas_acoustics as ca

scene = ca.Scene(name="Demo Scene", description="This is a demo scene.")

source = ca.Source(x=4.0, y=3.0, z=1.5, name="source", direction=Vector(-3, -2, 0))
receiver = ca.Receiver(x=1.0, y=1.0, z=1.1, name="receiver", direction=Vector(3, 2, 0))

scene.add_source(source)
scene.add_receiver(receiver)
```

### Second step: the materials

Now let's create the materials for the room's surfaces. Each material lists how much sound it absorbs and how much
it scatters in each octave band. A single number applies the same coefficient to every band.

```python
concrete = ca.AcousticMaterial(
    name="concrete",
    absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05],
    scattering_coefficients=[0.01, 0.01, 0.03, 0.05, 0.1, 0.1, 0.1],
)
brickwall = ca.AcousticMaterial(
    name="brickwall",
    absorption_coefficients=[0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04],
    scattering_coefficients=[0.01, 0.01, 0.03, 0.05, 0.2, 0.25, 0.3],
)
carpet = ca.AcousticMaterial(
    name="carpet",
    absorption_coefficients=[0.07, 0.31, 0.49, 0.81, 0.66, 0.54, 0.48],
    scattering_coefficients=0.2,
)
acoustic_plaster = ca.AcousticMaterial(
    name="acoustic_plaster",
    absorption_coefficients=[0.17, 0.36, 0.66, 0.65, 0.62, 0.68, 0.80],
    scattering_coefficients=0.2,
)
```

### Third step: the room

The library of acoustic objects builds a shoebox room from its dimensions. We pass it one material per surface and
add the room to the scene.

```python
room = ca.AcousticObjectsLibrary.shoebox_room(
    length=5,
    width=4,
    height=3,
    materials={
        "floor": carpet,
        "left_wall": brickwall,
        "front_wall": acoustic_plaster,
        "right_wall": acoustic_plaster,
        "back_wall": brickwall,
        "ceiling": concrete,
    },
)
scene.add_acoustic_objects(room)
```

### Fourth step: check the scene

Before we go on, let's look at the scene. The COMPAS viewer shows the room, the source in green and the receiver in
red. These lines only serve this check, so the whole script at the end leaves them out. Close the viewer to let the
script go on.

```python
from compas.colors import Color
from compas.geometry import Point
from compas_viewer import Viewer

viewer = Viewer()
for acoustic_object in scene.acoustic_objects:
    viewer.scene.add(acoustic_object.acoustic_geometry, name=acoustic_object.name, opacity=0.5)
for source in scene.sources:
    viewer.scene.add(Point(*source.position), name=source.name, pointcolor=Color.green(), pointsize=40)
for receiver in scene.receivers:
    viewer.scene.add(Point(*receiver.position), name=receiver.name, pointcolor=Color.red(), pointsize=40)
viewer.show()
```

![The room, the source and the receiver in the COMPAS viewer](scene.png)

### Fifth step: simulate

The scene is ready, so we can simulate it. The `Mono` method finds the early reflections with image sources and the
late ones with ray tracing. It returns one room impulse response for each source-receiver pair.

```python
rirs = scene.simulate(ca.Mono(ray_tracing=True, n_rays=10000, air_absorption=True))
```

### Sixth step: analyse

Our scene has a single source and a single receiver, so it has a single impulse response. The analyser computes the
room acoustic parameters from it, prints them as a table and plots the reverberation time.

```python
ir = next(iter(rirs.values()))
analyser = ca.Analyser(ir)
analyser.analyse()
analyser.print_table()
analyser.plot("T30")
```

Now we can run the script:
```bash
python simple_simulation_shoebox.py
```

The terminal shows the parameters per octave band:

```text
                   125     250     500    1000    2000    4000    8000
----------------------------------------------------------------------
EDT               0.92    0.62    0.34    0.09    0.21     0.2    0.14
T20               1.56    0.87    0.27    0.23    0.21     0.2    0.17
T30               1.59    1.05    0.33    0.23    0.22    0.21    0.17
C50               0.41    3.68    9.18   18.21   14.63   16.01   19.34
C80               3.87    7.59   16.73    23.9   24.01   24.54   29.59
D50              52.35   69.99   89.23   98.51   96.67   97.55   98.85
DRR             -20.09   -9.66   -3.32   -5.48   -8.07   -5.53   -5.49
Ts              0.0738  0.0441  0.0191  0.0104   0.015  0.0137  0.0116
STI               0.59    0.69    0.82    0.94    0.89     0.9    0.93
G                31.74   23.31   18.02   21.37   19.92   19.87   19.28
SPL             131.74  123.31  118.02  121.37  119.92  119.87  119.28
LF                 nan     nan     nan     nan     nan     nan     nan
LFC                nan     nan     nan     nan     nan     nan     nan
```

And a window opens with the reverberation time of the room:

![The reverberation time T30 of the room, per octave band](figure_1.png)

## The whole script

Here is the whole script in one piece, ready to copy, paste and run. You can also download it:
[simple_simulation_shoebox.py](simple_simulation_shoebox.py).

```python
--8<-- "docs/python/examples/simple_simulation_shoebox/simple_simulation_shoebox.py"
```

## Conclusion

We've simulated a shoebox room and analysed its acoustics with a few lines of Python! From here, try other materials
on the surfaces and see how the reverberation time changes, or swap the shoebox for your own room with
[A room from OBJ files](../obj/index.md).
