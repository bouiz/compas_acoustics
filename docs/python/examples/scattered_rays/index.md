# Visualise scattered rays

This example shows what the scattering coefficient of a surface does. At each reflection, a ray spawns extra
scattered rays, and the surface's scattering coefficient decides how many and in which directions: a smooth surface
spawns few rays close to the mirror direction, while a diffusing surface spawns many rays spread toward the surface
normal. The simulation methods do not use these rays: they only show the idea. You can follow the example step by
step, or jump to [the whole script](#the-whole-script) and run it right away.

## Setup

Create a new environment and install COMPAS Acoustics and the COMPAS viewer.
```bash
conda create -n acoustics python=3.12
conda activate acoustics
pip install compas_acoustics compas_viewer
```

Create a python file called `scattered_rays.py`. Each of the following steps adds a few lines to it.

## Trace and display scattered rays

### First step: a source and a receiver

Let's start with an empty scene and place a source and a receiver in it.

```python
import compas_acoustics as ca

scene = ca.Scene(name="Scattered Ray Demo", description="Scattered ray visualisation.")

source_1 = ca.Source(x=4.0, y=3.0, z=1.5, name="source_1")
receiver_1 = ca.Receiver(x=2.0, y=2.0, z=1.6, name="receiver_1")

scene.add_source(source_1)
scene.add_receiver(receiver_1)
```

### Second step: the room

Now let's build a shoebox room from two materials. Concrete leaves out its scattering coefficients, so it scatters
only a little and reflects almost like a mirror. The diffuser scatters strongly, more so at high frequencies. We put
the diffuser on three walls, so you can compare the two kinds of surface side by side.

```python
concrete = ca.AcousticMaterial(
    name="concrete",
    absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05],
)
diffusing = ca.AcousticMaterial(
    name="diffuser",
    absorption_coefficients=[0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.3],
    scattering_coefficients=[0.4, 0.5, 0.6, 0.7, 0.7, 0.8, 0.8],
)
room = ca.AcousticObjectsLibrary.shoebox_room(
    length=5,
    width=4,
    height=3,
    materials={
        "floor": concrete,
        "left_wall": diffusing,
        "front_wall": concrete,
        "right_wall": diffusing,
        "back_wall": diffusing,
        "ceiling": concrete,
    },
)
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

### Fourth step: trace the rays

A ray field traces a few specular rays from the source. With scattering on, each reflection also spawns scattered
rays. A fixed random seed makes the scattered directions the same on every run.

```python
rays = ca.RayField.from_scene(
    scene,
    n_rays=5,
    max_reflection_order=4,
    include_scattering=True,
    scatter_density=10,
    scatter_max_bounces=1,
    random_seed=42,
)
print(f"Traced {len(rays)} specular rays and {len(rays.scattered_rays)} scattered rays.")
```

### Fifth step: display all rays

We display all rays together with the scene, up to their third reflection. The viewer draws the specular and the
scattered rays in different colours.

```python
rays.display_in_viewer(scene=scene, show_scattered=True, reflection_order=3)
```

### Sixth step: display a single ray

With all rays at once, the scattering is hard to see. The tracer numbers the rays of each source from zero, so we
filter the field down to one of them and display it with its own scattered rays. The second viewer opens once you
close the first one.

```python
single = rays.filter(source=source_1, ray_index=1)
single.display_in_viewer(scene=scene, show_specular=True, show_scattered=True, reflection_order=3)
```

Now we can run the script:
```bash
python scattered_rays.py
```

The terminal shows how many rays the script traced:

```text
Traced 5 specular rays and 65 scattered rays.
```

The first viewer shows all rays:

![Specular and scattered rays in the COMPAS viewer](viewer_1.png)

And the second one a single ray with its scattered rays:

![A single specular ray and its scattered rays in the COMPAS viewer](viewer_2.png)

## The whole script

Here is the whole script in one piece, ready to copy, paste and run. You can also download it:
[scattered_rays.py](scattered_rays.py).

```python
--8<-- "docs/python/examples/scattered_rays/scattered_rays.py"
```

## Conclusion

We've made the scattering coefficient visible! From here, change the diffuser's scattering coefficients and see how
the scattered rays gather around the mirror direction or spread out.
