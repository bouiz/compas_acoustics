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

The viewer shows what we drew, not whether it holds together. `check_scene` looks for what a simulation would run
into and changes nothing: edges that leave gaps in the room, faces drawn twice or wound the wrong way, boundary
surfaces that stand free, and sources or receivers closer than 10 cm to a surface. It returns one issue per kind
found, each with its locations as points and polylines, and gives each as a warning. Here it finds none.

```python
from compas_acoustics.room import check_scene

for issue in check_scene(scene):
    print(issue.kind, issue.count, issue.points)
```

`check_scene(scene, thorough=True)` also traces rays from the sources and receivers, to find surfaces between them,
rays that leave the room and parts of it no ray reaches; it takes longer on large models. `scene.simulate(method,
check=True)` runs the same checks as warnings before it simulates.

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
EDT               3.85    4.52    4.13    3.67    3.44    1.83    0.94
T20               4.66    5.77    4.08    4.19    3.68    2.07    1.12
T30               5.06     5.9    4.27    4.36    3.84    2.28    1.17
C50              -3.37    -4.5   -3.14   -3.95   -3.95   -0.13    3.75
C80              -2.81   -2.22   -2.02   -2.06    -2.2    2.19    5.98
D50              31.53   26.21   32.65    28.7    28.7   49.28   70.34
DRR             -10.18   -9.01   -9.57  -11.23  -10.64   -7.94   -5.66
Ts              0.2236  0.2721  0.2357   0.235  0.2253  0.1001  0.0472
STI                0.4    0.37    0.41    0.39    0.39    0.53    0.67
G                27.02   28.21   28.97   30.29   29.54   27.12   25.24
SPL             127.02  128.21  128.97  130.29  129.54  127.12  125.24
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
