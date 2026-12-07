"""Visualise the specular rays of the package's display tracer."""

from compas.geometry import Vector

import compas_acoustics as ca

# A scene with two sources and a receiver
scene = ca.Scene(name="Ray Demo Scene", description="Specular ray visualisation.")

source_1 = ca.Source(x=4.0, y=3.0, z=1.5, name="source_1")
source_2 = ca.Source(x=1.0, y=1.0, z=1.5, name="source_2")
receiver_1 = ca.Receiver(x=2.0, y=2.0, z=1.6, name="receiver_1")

scene.add_source(source_1)
scene.add_source(source_2)
scene.add_receiver(receiver_1)

# A concrete shoebox room
concrete = ca.AcousticMaterial(name="concrete", absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05])
room = ca.AcousticObjectsLibrary.shoebox_room(length=5, width=4, height=3, materials=concrete)
scene.add_acoustic_objects(room)

# Trace the rays of every source into a spotlight cone
cone_axis = Vector(-0.2, -1, 0)
rays = ca.RayField.from_scene(scene, n_rays=100, max_reflection_order=3, direction=cone_axis, angle=25)
print(f"Traced {len(rays)} rays into the 25 degree cone.")

# Keep only the rays of the first source
filtered = rays.filter(source=source_1)
print(f"{len(filtered)} rays emitted from source_1.")

# Display them up to the third reflection (or up to a travel time, with travel_time_ms=...)
filtered.display_in_viewer(scene=scene, reflection_order=3)
