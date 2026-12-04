"""A room from OBJ files."""

import os

import compas_acoustics as ca

# A scene with a source and a receiver
scene = ca.Scene(name="Demo Scene", description="This is a demo scene.")

source = ca.Source(x=1.5, y=3.0, z=1.5, name="source_1")
receiver = ca.Receiver(x=2.0, y=2.0, z=1.0, name="receiver_1")

scene.add_source(source)
scene.add_receiver(receiver)

# Acoustic materials: absorption and scattering coefficients per octave band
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

# The room, one acoustic object per OBJ group (Rhino layer), one material per group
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

# The table stands free in the room: an obstacle that reflects sound from both sides
table = ca.AcousticObject.from_obj(os.path.join(folder, "sample_table.obj"), materials=plywood, name="sample_table")
ca.AcousticObject.assign_roles_by_group(table, {"wood": "obstacle"})
scene.add_acoustic_objects(table)

# Simulate with image sources plus ray tracing
rirs = scene.simulate(ca.Mono(ray_tracing=True, n_rays=10000, air_absorption=True))

# Analyse the impulse response of the only source-receiver pair
ir = next(iter(rirs.values()))
analyser = ca.Analyser(ir)
analyser.analyse()
analyser.print_table()
analyser.plot("T30")
