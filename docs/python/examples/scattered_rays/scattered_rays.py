"""Visualise scattered rays, the package's display illustration of the scattering coefficient."""

import compas_acoustics as ca

# A scene with a source and a receiver
scene = ca.Scene(name="Scattered Ray Demo", description="Scattered ray visualisation.")

source_1 = ca.Source(x=4.0, y=3.0, z=1.5, name="source_1")
receiver_1 = ca.Receiver(x=2.0, y=2.0, z=1.6, name="receiver_1")

scene.add_source(source_1)
scene.add_receiver(receiver_1)

# A shoebox room with smooth concrete and three diffusing walls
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

# Trace specular rays and the scattered rays they spawn at each reflection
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

# Display all rays: specular and scattered ones in distinct styles
rays.display_in_viewer(scene=scene, show_scattered=True, reflection_order=3)

# Display a single ray and its scattered rays
single = rays.filter(source=source_1, ray_index=1)
single.display_in_viewer(scene=scene, show_specular=True, show_scattered=True, reflection_order=3)
