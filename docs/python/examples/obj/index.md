# A room from OBJ files

This example reads a room and a table from OBJ files instead of building the room from code. Each group in an OBJ
file becomes one acoustic object with its own material, so a room drawn in Rhino keeps its layers. The table stands
free in the room as an obstacle. The example simulates the room with image sources and ray tracing and analyses its
impulse response. You can follow it step by step, or jump to [the whole script](#the-whole-script) and run it right
away.

## Setup

Create a new environment and install COMPAS Acoustics and the COMPAS viewer.
```bash
conda create -n acoustics python=3.12
conda activate acoustics
pip install compas_acoustics compas_viewer
```

Download the two OBJ files of this example, [sample_room.obj](sample_room.obj) and
[sample_table.obj](sample_table.obj), into a new folder. Then create a python file called `obj.py` in the same
folder. Each of the following steps adds a few lines to it.

## Simulate a room from OBJ files

### First step: a source and a receiver

Let's start with an empty scene and place a source and a receiver in it.

```python
import os

import compas_acoustics as ca

scene = ca.Scene(name="Demo Scene", description="This is a demo scene.")

source = ca.Source(x=1.5, y=3.0, z=1.5, name="source_1")
receiver = ca.Receiver(x=2.0, y=2.0, z=1.0, name="receiver_1")

scene.add_source(source)
scene.add_receiver(receiver)
```

### Second step: the materials

Now let's create a material for each kind of surface in the room, and one for the table. Each material lists how much
sound it absorbs and how much it scatters in each octave band.

```python
concrete = ca.AcousticMaterial(
    name="concrete",
    absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05],
    scattering_coefficients=[0.01, 0.01, 0.03, 0.05, 0.1, 0.1, 0.1],
)
plasterboard = ca.AcousticMaterial(
    name="plasterboard",
    absorption_coefficients=[0.15, 0.1, 0.06, 0.04, 0.04, 0.05, 0.05],
    scattering_coefficients=[0.01, 0.01, 0.03, 0.05, 0.2, 0.1, 0.1],
)
glass = ca.AcousticMaterial(
    name="glass",
    absorption_coefficients=[0.1, 0.07, 0.05, 0.03, 0.02, 0.02, 0.02],
    scattering_coefficients=0.05,
)
plywood = ca.AcousticMaterial(
    name="plywood",
    absorption_coefficients=[0.18, 0.12, 0.1, 0.09, 0.08, 0.07, 0.07],
    scattering_coefficients=[0.05, 0.3, 0.03, 0.5, 0.6, 0.7, 0.7],
)
```

### Third step: the room

The room's OBJ file has one group per kind of surface, the way Rhino exports one group per layer. We read it into
one acoustic object per group, map each group name to a material, and add the room to the scene. The script finds
the OBJ files in its own folder.

```python
folder = os.path.dirname(os.path.abspath(__file__))

room = ca.AcousticObject.from_obj(
    os.path.join(folder, "sample_room.obj"),
    materials={
        "floor": concrete,
        "plasterboard": plasterboard,
        "glass": glass,
        "ceiling": concrete,
    },
    name="sample_room",
)
scene.add_acoustic_objects(room)
```

### Fourth step: the table

The table does not bound the room: it stands free inside it. We read it with a single material and give its group the
obstacle role, so the simulation reflects sound from both sides of its surfaces.

```python
table = ca.AcousticObject.from_obj(os.path.join(folder, "sample_table.obj"), materials=plywood, name="sample_table")
ca.AcousticObject.assign_roles_by_group(table, {"wood": "obstacle"})
scene.add_acoustic_objects(table)
```

### Fifth step: check the scene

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

![The room, the table, the source and the receiver in the COMPAS viewer](scene.png)

### Sixth step: simulate and analyse

The scene is ready, so we can simulate it. The `Mono` method returns one room impulse response for each
source-receiver pair. Our scene has a single pair, so the analyser takes its impulse response, prints the room
acoustic parameters as a table and plots the reverberation time.

```python
rirs = scene.simulate(ca.Mono(ray_tracing=True, n_rays=10000, air_absorption=True))

ir = next(iter(rirs.values()))
analyser = ca.Analyser(ir)
analyser.analyse()
analyser.print_table()
analyser.plot("T30")
```

Now we can run the script:
```bash
python obj.py
```

The terminal shows the parameters per octave band:

```text
                   125     250     500    1000    2000    4000    8000
----------------------------------------------------------------------
EDT                3.8     4.5    4.06    3.64    3.35    1.81    0.93
T20               4.53    5.73     4.1    4.22    3.72    2.06    1.11
T30               4.98    5.79    4.25    4.34    3.84    2.28    1.16
C50              -3.35   -4.66   -3.25   -3.92    -4.0   -0.15    3.66
C80              -2.72   -2.12   -2.03   -1.92    -2.1    2.33    6.07
D50              31.64   25.48   32.11   28.87   28.46   49.12   69.91
DRR             -10.25   -9.09   -9.64  -11.26  -10.73   -8.03   -5.73
Ts              0.2232   0.271   0.235  0.2335  0.2225  0.0995  0.0476
STI                0.4    0.36     0.4    0.39    0.39    0.53    0.67
G                27.09   28.28   29.03   30.32   29.62   27.19    25.3
SPL             127.09  128.28  129.03  130.32  129.62  127.19   125.3
LF                 nan     nan     nan     nan     nan     nan     nan
LFC                nan     nan     nan     nan     nan     nan     nan
```

And a window opens with the reverberation time of the room:

![The reverberation time T30 of the room, per octave band](figure_1.png)

## The whole script

Here is the whole script in one piece, ready to copy, paste and run next to the two OBJ files. You can also download
it: [obj.py](obj.py).

```python
--8<-- "docs/python/examples/obj/obj.py"
```

## Conclusion

We've simulated a room drawn in another tool and analysed its acoustics! From here, export your own room from Rhino as
an OBJ file, one layer per material, and map its group names to your materials.
