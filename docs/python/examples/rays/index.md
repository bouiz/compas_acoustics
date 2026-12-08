# Visualise the specular rays of the package's display tracer

This example traces specular rays from the sources of a shoebox room and shows them in the COMPAS viewer. It sends all
rays into a spotlight cone, keeps the rays of a single source and cuts them after a few reflections, so you can follow
each path through the room. The simulation methods do not use these rays: they only show how sound travels. You can
follow the example step by step, or jump to [the whole script](#the-whole-script) and run it right away.

The same idea in Grasshopper: [Visualise rays](../../../grasshopper/examples/rays/index.md).

## Setup

Create a new environment and install COMPAS Acoustics and the COMPAS viewer.
```bash
conda create -n acoustics python=3.12
conda activate acoustics
pip install compas_acoustics compas_viewer
```

Create a python file called `rays.py`. Each of the following steps adds a few lines to it.

## Trace and display rays

### First step: two sources and a receiver

Let's start with an empty scene and place two sources and a receiver in it.

```python
from compas.geometry import Vector

import compas_acoustics as ca

scene = ca.Scene(name="Ray Demo Scene", description="Specular ray visualisation.")

source_1 = ca.Source(x=4.0, y=3.0, z=1.5, name="source_1")
source_2 = ca.Source(x=1.0, y=1.0, z=1.5, name="source_2")
receiver_1 = ca.Receiver(x=2.0, y=2.0, z=1.6, name="receiver_1")

scene.add_source(source_1)
scene.add_source(source_2)
scene.add_receiver(receiver_1)
```

### Second step: the room

Now let's add a shoebox room. Specular rays only need to know where the surfaces are, so a single material for all
of them is enough.

```python
concrete = ca.AcousticMaterial(name="concrete", absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05])
room = ca.AcousticObjectsLibrary.shoebox_room(length=5, width=4, height=3, materials=concrete)
scene.add_acoustic_objects(room)
```

### Third step: check the scene

Before we go on, let's look at the scene. The COMPAS viewer shows the room, the sources in green and the receiver in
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

![The room, the two sources and the receiver in the COMPAS viewer](scene.png)

### Fourth step: trace the rays

A ray field traces rays from every source of the scene and follows their reflections off the room's surfaces. A
direction and a half angle send all rays into a spotlight cone instead of all around the source.

```python
cone_axis = Vector(-0.2, -1, 0)
rays = ca.RayField.from_scene(scene, n_rays=100, max_reflection_order=3, direction=cone_axis, angle=25)
print(f"Traced {len(rays)} rays into the 25 degree cone.")
```

### Fifth step: keep one source

The ray field holds the rays of both sources. We filter it to keep the rays of the first source only.

```python
filtered = rays.filter(source=source_1)
print(f"{len(filtered)} rays emitted from source_1.")
```

### Sixth step: display

Finally, we display the rays together with the scene. The viewer cuts each ray after its third reflection; a travel
time in milliseconds cuts the rays after that time instead.

```python
filtered.display_in_viewer(scene=scene, reflection_order=3)
```

Now we can run the script:
```bash
python rays.py
```

The terminal shows how many rays the script traced and kept:

```text
Traced 200 rays into the 25 degree cone.
100 rays emitted from source_1.
```

And the viewer opens with the rays of the first source:

![The rays of one source in the COMPAS viewer](viewer_1.png)

## The whole script

Here is the whole script in one piece, ready to copy, paste and run. You can also download it: [rays.py](rays.py).

```python
--8<-- "docs/python/examples/rays/rays.py"
```

## Conclusion

We've traced and displayed the specular rays of a source! From here, change the cone's direction and angle, or cut
the rays by travel time to see how far sound travels in a given time.
