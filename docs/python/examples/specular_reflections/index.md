# Visualise the specular reflection paths of the image source method

This example finds the specular reflection paths from a source to a receiver in a shoebox room, the same paths the
image source method of the simulation finds, and shows them in the COMPAS viewer. You can follow it step by step, or
jump to [the whole script](#the-whole-script) and run it right away.

The same idea in Grasshopper: [Visualise specular reflections](../../../grasshopper/examples/specular_reflections/index.md).

## Setup

Create a new environment and install COMPAS Acoustics and the COMPAS viewer.
```bash
conda create -n acoustics python=3.12
conda activate acoustics
pip install compas_acoustics compas_viewer
```

Create a python file called `specular_reflections.py`. Each of the following steps adds a few lines to it.

## Find and display reflection paths

### First step: a source and a receiver

Let's start with an empty scene and place a source and a receiver in it.

```python
import compas_acoustics as ca

scene = ca.Scene(name="Specular Demo Scene", description="Specular reflection visualisation.")

source = ca.Source(x=1.5, y=1.5, z=1.6, name="source")
receiver = ca.Receiver(x=5.0, y=3.0, z=1.5, name="receiver")

scene.add_source(source)
scene.add_receiver(receiver)
```

### Second step: the room

Now let's add a shoebox room. The reflection paths only depend on where the surfaces are, so a single material for
all of them is enough.

```python
concrete = ca.AcousticMaterial(name="concrete", absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05])
room = ca.AcousticObjectsLibrary.shoebox_room(length=7, width=5, height=3, materials=concrete)
scene.add_acoustic_objects(room)
```

### Third step: check the scene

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

### Fourth step: find the paths

The image source method mirrors the source across the room's surfaces. Each mirror image that the receiver can see
gives one reflection path, and its reflection order counts the surfaces the sound bounces off on the way. We find the
paths up to the second order and print, for each order, how many paths there are and when the first one arrives.

```python
reflections = ca.SpecularReflections.from_scene(scene, 2)
for order in reflections.orders:
    paths = reflections.filter(order=order)
    print(f"order {order}: {len(paths)} paths, the first after {min(p.travel_time for p in paths):.2f} ms")
```

### Fifth step: display

Finally, we display the first and second order paths together with the scene. The direct sound, order zero, stays
out of the picture.

```python
reflections.filter(order=[1, 2]).display_in_viewer(scene)
```

Now we can run the script:
```bash
python specular_reflections.py
```

The terminal shows the paths of each order:

```text
order 0: 1 paths, the first after 11.07 ms
order 1: 6 paths, the first after 13.91 ms
order 2: 18 paths, the first after 18.59 ms
```

And the viewer opens with the reflection paths:

![The first and second order reflection paths in the COMPAS viewer](viewer_1.png)

## The whole script

Here is the whole script in one piece, ready to copy, paste and run. You can also download it:
[specular_reflections.py](specular_reflections.py).

```python
--8<-- "docs/python/examples/specular_reflections/specular_reflections.py"
```

## Conclusion

We've found and displayed the early reflections of a room! From here, move the source or the receiver and see how the
paths and their arrival times change.
