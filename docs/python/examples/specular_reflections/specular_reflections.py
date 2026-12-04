"""Visualise the specular reflection paths of the image source method."""

import compas_acoustics as ca

# A scene with a source and a receiver
scene = ca.Scene(name="Specular Demo Scene", description="Specular reflection visualisation.")

source = ca.Source(x=1.5, y=1.5, z=1.6, name="source")
receiver = ca.Receiver(x=5.0, y=3.0, z=1.5, name="receiver")

scene.add_source(source)
scene.add_receiver(receiver)

# A concrete shoebox room
concrete = ca.AcousticMaterial(name="concrete", absorption_coefficients=[0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05])
room = ca.AcousticObjectsLibrary.shoebox_room(length=7, width=5, height=3, materials=concrete)
scene.add_acoustic_objects(room)

# Find the image-source paths up to the second order
reflections = ca.SpecularReflections.from_scene(scene, 2)
for order in reflections.orders:
    paths = reflections.filter(order=order)
    print(f"order {order}: {len(paths)} paths, the first after {min(p.travel_time for p in paths):.2f} ms")

# Display the first and second order reflections
reflections.filter(order=[1, 2]).display_in_viewer(scene)
