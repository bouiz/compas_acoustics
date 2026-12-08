"""A simple simulation in a shoebox room."""

from compas.geometry import Vector

import compas_acoustics as ca

# A scene with a source and a receiver that face each other
scene = ca.Scene(name="Demo Scene", description="This is a demo scene.")

source = ca.Source(x=4.0, y=3.0, z=1.5, name="source", direction=Vector(-3, -2, 0))
receiver = ca.Receiver(x=1.0, y=1.0, z=1.1, name="receiver", direction=Vector(3, 2, 0))

scene.add_source(source)
scene.add_receiver(receiver)

# Acoustic materials: absorption and scattering coefficients per octave band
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

# A shoebox room with one material per surface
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

# Simulate with image sources plus ray tracing
rirs = scene.simulate(ca.Mono(ray_tracing=True, n_rays=10000, air_absorption=True))

# Analyse the impulse response of the only source-receiver pair
ir = next(iter(rirs.values()))
analyser = ca.Analyser(ir)
analyser.analyse()
analyser.print_table()
analyser.plot("T30")
