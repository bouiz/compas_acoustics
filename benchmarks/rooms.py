"""The benchmark rooms. Each function returns a :class:`compas_acoustics.Scene` with named sources and receivers.

``n_sources`` and ``n_receivers`` take the first so many of a room's positions (default all of them), so that one room
gives cases of several sizes. Sources are ``s01``, ``s02``, ..., receivers ``r01``, ``r02``, ...

Changing a room changes what every earlier result refers to: add a room instead.
"""

import os

from compas.datastructures import Mesh

import compas_acoustics as ca

__all__ = ["ROOMS", "shoebox", "small_office", "large_hall", "l_corridor", "hil_d24_1"]

HIL_OBJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hil_d24_1.obj")

# The OBJ's layers to materials of the library, with one scattering coefficient for every band (None: the library's).
HIL_MATERIALS = {
    "concrete": ("unpainted_concrete", None),
    "acoustic_plaster": ("acoustical_plaster_25mm", None),
    "ceiling": ("ceiling_plasterboard", 0.4),
    "carpet": ("carpet_hairy", None),
    "plywood": ("wood_16mm", 0.3),
    "plastic_chairs": ("chairs_unoccupied_plastic", 0.4),
    "foam_chairs": ("chairs_medium_upholstered", 0.4),
}
# The layers that stand inside the closed box of the room
HIL_OBSTACLES = ("carpet", "plywood", "plastic_chairs", "foam_chairs")


def shoebox(n_sources=None, n_receivers=None):
    """A 6 x 5 x 3 m box (90 m3): 6 faces, 4 sources, 4 receivers."""
    materials = {
        "floor": _material("concrete_floor", 0.05),
        "ceiling": _material("ceiling_plasterboard", 0.1),
    }
    walls = _material("plasterboard", 0.05)
    materials.update({name: walls for name in ("left_wall", "front_wall", "right_wall", "back_wall")})
    objects = ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=materials, name="shoebox")
    sources = _grid([1.5, 2.5], [1.2, 3.8], 1.5)
    receivers = _grid([3.6, 4.8], [1.6, 3.4], 1.2)
    return _scene("shoebox", objects, sources, receivers, n_sources, n_receivers)


def small_office(n_sources=None, n_receivers=None):
    """A 5 x 4 x 3 m office (60 m3) with carpet, an absorbing ceiling, a desk and a cabinet: a short reverberation.

    18 faces (6 of the room, 12 of the two obstacles), 16 sources, 2 receivers.
    """
    furniture = _material("wood_16mm", 0.4)
    objects = _box(
        "room",
        (0, 0, 0),
        (5, 4, 3),
        floor=_material("carpet_tufted_9.5mm", 0.1),
        ceiling=_material("ceiling_fissured_tile", 0.1),
        walls=_material("plasterboard", 0.05),
    )
    objects += _box("desk", (1.0, 2.6, 0), (2.6, 3.4, 0.75), furniture, furniture, furniture, role="obstacle")
    objects += _box("cabinet", (4.2, 0.4, 0), (4.7, 1.6, 1.9), furniture, furniture, furniture, role="obstacle")
    sources = _grid([0.8, 1.8, 2.8, 3.8], [0.8, 1.6, 2.2, 3.4], 1.2)
    receivers = [[3.2, 1.2, 1.2], [1.6, 2.0, 1.2]]
    return _scene("small_office", objects, sources, receivers, n_sources, n_receivers)


def large_hall(n_sources=None, n_receivers=None):
    """A 30 x 20 x 12 m hall (7200 m3), concrete with a wooden floor and a stage block: long responses.

    12 faces (6 of the room, 6 of the stage), 16 sources, 2 receivers.
    """
    wood = _material("stage_floor", 0.2)
    concrete = _material("unpainted_concrete", 0.05)
    objects = _box("room", (0, 0, 0), (30, 20, 12), floor=wood, ceiling=concrete, walls=concrete)
    objects += _box("stage", (0, 4, 0), (6, 16, 1.0), wood, wood, wood, role="obstacle")
    sources = _grid([2.0, 3.5, 5.0, 8.0], [6.0, 9.0, 12.0, 14.0], 2.5)
    receivers = [[18.0, 10.0, 1.2], [26.0, 6.0, 1.2]]
    return _scene("large_hall", objects, sources, receivers, n_sources, n_receivers)


def l_corridor(n_sources=None, n_receivers=None):
    """An L-shaped corridor, 2.5 m wide and 3 m high, legs of 24 m and 16 m: not convex, one edge to diffract around.

    8 faces (an L-shaped floor and ceiling, 6 walls), 16 sources, 2 receivers. ``r01`` is in the leg along x,
    ``r02`` in the leg along y; the first 8 sources are in the leg along x.
    """
    height = 3.0
    outline = [(0.0, 0.0), (24.0, 0.0), (24.0, 16.0), (21.5, 16.0), (21.5, 2.5), (0.0, 2.5)]
    floor = [[x, y, 0.0] for x, y in outline]
    ceiling = [[x, y, height] for x, y in reversed(outline)]
    walls = [[[*a, 0.0], [*a, height], [*b, height], [*b, 0.0]] for a, b in zip(outline, outline[1:] + outline[:1])]
    objects = [
        _surface("corridor_floor", [floor], _material("linoleum_on_concrete", 0.05)),
        _surface("corridor_ceiling", [ceiling], _material("ceiling_fissured_tile", 0.1)),
        _surface("corridor_walls", walls, _material("plasterboard", 0.05)),
    ]
    sources = _grid([1.5, 5.0, 9.0, 13.0], [0.8, 1.7], 1.5) + _grid([22.3, 23.2], [5.0, 9.0, 13.0, 15.0], 1.5)
    # r02 is around the corner from the first sources, which reach it by reflections of order 2 and by diffraction
    receivers = [[18.0, 1.25, 1.2], [22.75, 2.8, 1.2]]
    return _scene("l_corridor", objects, sources, receivers, n_sources, n_receivers)


def hil_d24_1(n_sources=None, n_receivers=None):
    """Lecture room HIL D 24.1 (ETH Hoenggerberg) from its Rhino OBJ export, Y-up: 376 triangles in 7 layers.

    The sources and receivers are the points of the file's ``sources`` and ``receivers`` layers, in file order.
    """
    objects = ca.AcousticObject.from_obj(HIL_OBJ, name="hil_d24_1")
    for acoustic_object in objects:
        # Rhino names the group after the layer path, "Acoustics <layer>"
        layer = acoustic_object.group.split()[-1]
        acoustic_object.material = _material(*HIL_MATERIALS[layer])
        acoustic_object.role = "obstacle" if layer in HIL_OBSTACLES else "boundary"
        mesh = acoustic_object.acoustic_geometry
        for vertex in mesh.vertices():
            mesh.vertex_attributes(vertex, "xyz", _z_up(mesh.vertex_coordinates(vertex)))
    points = _obj_points(HIL_OBJ)
    return _scene("hil_d24_1", objects, points["sources"], points["receivers"], n_sources, n_receivers)


ROOMS = {room.__name__: room for room in (shoebox, small_office, large_hall, l_corridor, hil_d24_1)}


def _material(name, scattering=None):
    """The library's material ``name``, with ``scattering`` in every band when given (most library ones have none)."""
    material = ca.MaterialsLibrary().material_from_name(name)
    if scattering is not None:
        material.scattering_coefficients = scattering
    return material


def _surface(name, polygons, material, role="boundary"):
    """One acoustic object of the polygons, each a list of corners."""
    vertices = [corner for polygon in polygons for corner in polygon]
    faces, start = [], 0
    for polygon in polygons:
        faces.append(list(range(start, start + len(polygon))))
        start += len(polygon)
    return ca.AcousticObject(Mesh.from_vertices_and_faces(vertices, faces), material, name=name, role=role)


def _box(name, low, high, floor, ceiling, walls, role="boundary"):
    """The six faces of an axis-aligned box. An obstacle is one object, so that it counts as a closed solid."""
    x0, y0, z0 = low
    x1, y1, z1 = high
    bottom = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]
    top = [[x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1]]
    sides = [
        [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]],
        [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]],
        [[x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [x0, y1, z0]],
        [[x0, y1, z0], [x0, y1, z1], [x0, y0, z1], [x0, y0, z0]],
    ]
    if role == "obstacle":
        return [_surface(name, [bottom, top] + sides, walls, role=role)]
    return [_surface(f"{name}_floor", [bottom], floor), _surface(f"{name}_ceiling", [top], ceiling), _surface(f"{name}_walls", sides, walls)]


def _grid(xs, ys, z):
    return [[x, y, z] for y in ys for x in xs]


def _z_up(point):
    """A point of a Y-up OBJ export, which writes (x, y, z) as (x, z, -y), in the Z-up frame."""
    x, y, z = point
    return [x, -z, y]


def _obj_points(path):
    """The positions of the OBJ's point (``p``) elements by layer: ``AcousticObject.from_obj`` reads faces only."""
    vertices, layers, layer = [], {}, None
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "v":
                vertices.append([float(value) for value in tokens[1:4]])
            elif tokens[0] == "g":
                layer = tokens[-1]
            elif tokens[0] == "p":
                for token in tokens[1:]:
                    index = int(token)
                    layers.setdefault(layer, []).append(_z_up(vertices[index if index < 0 else index - 1]))
    return layers


def _scene(name, objects, sources, receivers, n_sources, n_receivers):
    for what, n, points in (("n_sources", n_sources, sources), ("n_receivers", n_receivers, receivers)):
        if n is not None and not 1 <= n <= len(points):
            raise ValueError(f"{what} of {name} must be 1 to {len(points)}, got {n}")
    scene = ca.Scene(name)
    scene.add_acoustic_objects(objects)
    for i, point in enumerate(sources[:n_sources], 1):
        scene.add_source(ca.Source(f"s{i:02d}", *point))
    for i, point in enumerate(receivers[:n_receivers], 1):
        scene.add_receiver(ca.Receiver(f"r{i:02d}", *point))
    return scene
