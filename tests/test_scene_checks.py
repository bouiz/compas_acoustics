"""The scene checks: each kind found where it occurs and nowhere else, nothing changed, and simulations unchanged."""

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from compas.datastructures import Mesh

import compas_acoustics as ca
from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.room import checks
from compas_acoustics.room.checks import SceneCheckWarning
from compas_acoustics.room.checks import SceneIssue
from compas_acoustics.room.checks import check_scene
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.geometry import _segments
from compas_acoustics.simulation_methods import Mono

WALL = AcousticMaterial("wall", 0.2, 0.1)
WOOD = AcousticMaterial("wood", 0.1, 0.3)

# a 7 x 5 x 3 m room, as the library builds it
SOURCE = (1.5, 1.5, 1.6)
RECEIVER = (5.0, 3.0, 1.5)


def kinds(scene, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [issue.kind for issue in check_scene(scene, warn=False, **options)]


def issue_of(scene, kind, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (issue,) = [issue for issue in check_scene(scene, warn=False, **options) if issue.kind == kind]
    return issue


def mesh_object(vertices, faces, name, role="boundary", material=WALL):
    return AcousticObject(Mesh.from_vertices_and_faces(vertices, faces), material, name=name, role=role)


def box(x0, y0, z0, x1, y1, z1, name, role="boundary", material=WALL, skip=()):
    """A box, its faces wound outward; ``skip`` leaves out faces by name (bottom, top, south, east, north, west)."""
    vertices = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
    named = {
        "bottom": [0, 3, 2, 1],
        "top": [4, 5, 6, 7],
        "south": [0, 1, 5, 4],
        "east": [1, 2, 6, 5],
        "north": [2, 3, 7, 6],
        "west": [3, 0, 4, 7],
    }
    return mesh_object(vertices, [f for k, f in named.items() if k not in skip], name, role, material)


def panel(x, y0, y1, z0, z1, name="panel", role="obstacle"):
    """A rectangle in the plane x = ``x``."""
    return mesh_object([[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]], [[0, 1, 2, 3]], name, role, WOOD)


def scene_of(objects, sources=(SOURCE,), receivers=(RECEIVER,)):
    scene = Scene("checks")
    scene.add_acoustic_objects(list(objects))
    for k, position in enumerate(sources):
        scene.add_source(Source(f"s{k}", *position))
    for k, position in enumerate(receivers):
        scene.add_receiver(Receiver(f"r{k}", *position))
    return scene


def room_objects(leaves=6):
    """The library's 7 x 5 x 3 m room; ``leaves=5`` leaves its ceiling out."""
    return AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL)[:leaves]


def shoebox(leaves=6, **options):
    return scene_of(room_objects(leaves), **options)


# ---------------------------------------------------------------------------
# No issue where there is none
# ---------------------------------------------------------------------------


def test_a_closed_shoebox_has_no_issue():
    assert kinds(shoebox()) == []
    assert kinds(shoebox(), thorough=True) == []


def test_a_shoebox_with_a_cabinet_and_a_panel_has_no_issue():
    # a closed cabinet standing on the floor, its base on it, and a free-standing panel: obstacles
    cabinet = box(5.5, 0.5, 0.0, 6.5, 1.5, 1.2, "cabinet", role="obstacle", material=WOOD)
    scene = scene_of(room_objects() + [cabinet, panel(3.0, 3.8, 4.8, 0.0, 2.0)])
    assert kinds(scene) == []
    assert kinds(scene, thorough=True) == []


def test_a_t_junction_seam_is_no_open_edge():
    # the west wall in two objects (so not merged), the floor's west edge running past their seam unsplit
    west_a = mesh_object([[0, 0, 0], [0, 0, 3], [0, 2.5, 3], [0, 2.5, 0]], [[0, 1, 2, 3]], "west a")
    west_b = mesh_object([[0, 2.5, 0], [0, 2.5, 3], [0, 5, 3], [0, 5, 0]], [[0, 1, 2, 3]], "west b")
    scene = scene_of([box(0, 0, 0, 7, 5, 3, "room", skip=("west",)), west_a, west_b])
    geometry = RoomGeometry.from_scene(scene)
    assert geometry.is_closed
    assert kinds(scene) == []


def test_the_edges_are_split_as_the_room_geometry_splits_them():
    west_a = mesh_object([[0, 0, 0], [0, 0, 3], [0, 2.5, 3], [0, 2.5, 0]], [[0, 1, 2, 3]], "west a")
    west_b = mesh_object([[0, 2.5, 0], [0, 2.5, 3], [0, 5, 3], [0, 5, 0]], [[0, 1, 2, 3]], "west b")
    cabinet = box(5.5, 0.0, 0.0, 6.5, 1.0, 1.2, "cabinet", role="obstacle", material=WOOD)  # its corners on the walls' edges
    geometry = RoomGeometry.from_scene(scene_of([box(0, 0, 0, 7, 5, 3, "room", skip=("west",)), west_a, west_b, cabinet]))
    drawn = checks._Drawn(geometry)
    edges = checks._BoundaryEdges(drawn)
    ours = sorted(map(tuple, edges.segments.tolist()))
    theirs = sorted((i, p, q) for i in range(drawn.n_boundary) for p, q in _segments(drawn.vertices, drawn.faces[i]))
    assert ours == theirs


def test_upstreams_obj_example_has_no_issue():
    folder = Path(ca.__file__).parents[2] / "docs" / "python" / "examples" / "obj"
    if not folder.exists():
        pytest.skip("the documentation's examples are not in this installation")
    room = AcousticObject.from_obj(
        str(folder / "sample_room.obj"),
        materials={"floor": WALL, "plasterboard": WALL, "glass": WALL, "ceiling": WALL},
        name="sample_room",
    )
    table = AcousticObject.from_obj(str(folder / "sample_table.obj"), materials=WOOD, name="sample_table")
    AcousticObject.assign_roles_by_group(table, {"wood": "obstacle"})
    scene = scene_of(room + table, sources=[(1.5, 3.0, 1.5)], receivers=[(2.0, 2.0, 1.0)])
    assert kinds(scene) == []
    assert kinds(scene, thorough=True) == []


# ---------------------------------------------------------------------------
# One scene per kind
# ---------------------------------------------------------------------------


def test_every_open_edge_is_reported_in_gaps():
    issue = issue_of(shoebox(leaves=5), "open_edges")
    assert kinds(shoebox(leaves=5)) == ["open_edges"]
    assert issue.count == 1 and issue.severity == "warning"
    assert "24.00 m" in issue.message
    (line,) = issue.polylines
    assert len(line) == 5 and line[0] == line[-1]  # the ceiling's outline, closed
    # two gaps: the ceiling and a hole cut into the floor's corner
    room = box(0, 0, 0, 7, 5, 3, "room", skip=("top", "bottom"))
    floor = mesh_object([[0, 0, 0], [1, 0, 0], [1, 1, 0], [7, 1, 0], [7, 5, 0], [0, 5, 0]], [[5, 4, 3, 2, 1, 0]], "floor")
    issue = issue_of(scene_of([room, floor]), "open_edges")
    assert issue.count == 2
    assert len(issue.points) == 2


def test_an_edge_of_three_faces_is_non_manifold():
    # two rooms sharing one wall, drawn once: its edges are each used by three faces
    a = box(0, 0, 0, 5, 5, 3, "room a", skip=("east",))
    b = box(5, 0, 0, 10, 5, 3, "room b", skip=("west",))
    shared = mesh_object([[5, 0, 0], [5, 5, 0], [5, 5, 3], [5, 0, 3]], [[0, 1, 2, 3]], "shared wall")
    scene = scene_of([a, b, shared], sources=[(1.5, 1.5, 1.6)], receivers=[(8.0, 3.0, 1.5)])
    assert kinds(scene) == ["non_manifold_edges"]
    issue = issue_of(scene, "non_manifold_edges")
    assert issue.count == 4 and "up to 3" in issue.message


def test_a_face_drawn_twice_is_a_duplicate():
    floor_again = mesh_object([[0, 0, 0], [7, 0, 0], [7, 5, 0], [0, 5, 0]], [[0, 1, 2, 3]], "floor again")
    scene = scene_of(room_objects() + [floor_again])
    assert kinds(scene) == ["duplicate_faces"]
    assert issue_of(scene, "duplicate_faces").count == 1
    # an obstacle face drawn twice
    scene = scene_of(room_objects() + [panel(3.0, 1.0, 2.0, 0.0, 2.0), panel(3.0, 1.0, 2.0, 0.0, 2.0, name="panel again")])
    assert kinds(scene) == ["duplicate_faces"]


def test_a_wall_wound_against_its_neighbours_in_an_open_boundary():
    # an open boundary keeps its winding: the flipped wall faces the other way (a closed one is wound outward)
    objects = room_objects(leaves=5)
    objects[1].acoustic_geometry.flip_cycles()
    assert kinds(scene_of(objects)) == ["open_edges", "inconsistent_winding"]
    issue = issue_of(scene_of(objects), "inconsistent_winding")
    assert issue.count == 1 and issue.face_ids == (1,)
    closed = room_objects()
    closed[1].acoustic_geometry.flip_cycles()
    assert kinds(scene_of(closed)) == []


def test_a_free_standing_boundary_panel_is_isolated():
    scene = scene_of(room_objects() + [panel(3.0, 1.0, 2.0, 0.5, 2.0, role="boundary")])
    # its open edges are this issue's, not gaps in the room
    assert kinds(scene) == ["isolated_faces"]
    issue = issue_of(scene, "isolated_faces")
    assert issue.count == 1 and "role='obstacle'" in issue.message
    # a closed box drawn as boundary (a pillar) is legitimate
    pillar = box(3.0, 2.0, 0.5, 3.5, 2.5, 2.5, "pillar")
    assert kinds(scene_of(room_objects() + [pillar])) == []


def test_points_near_a_surface():
    scene = shoebox(receivers=[RECEIVER, (4.0, 3.0, 0.05)])
    assert kinds(scene) == ["near_surface"]
    issue = issue_of(scene, "near_surface")
    assert issue.count == 1 and issue.points == ((4.0, 3.0, 0.05),) and "0.050 m" in issue.message
    assert kinds(scene, min_distance=0.01) == []
    # near an obstacle too
    assert kinds(scene_of(room_objects() + [panel(3.0, 1.0, 2.0, 0.5, 2.0)], receivers=[(3.05, 1.5, 1.0)])) == ["near_surface"]
    # outside the room is Scene.simulate's warning, not this check's
    assert kinds(shoebox(receivers=[(7.05, 3.0, 1.5)])) == []
    with pytest.raises(ValueError, match="min_distance"):
        check_scene(shoebox(), min_distance=-1.0)


# ---------------------------------------------------------------------------
# The thorough checks
# ---------------------------------------------------------------------------


def wall_across(x=3.5):
    return panel(x, 0.0, 5.0, 0.0, 3.0, name="partition")


def test_a_source_and_a_receiver_in_separate_air_volumes():
    scene = scene_of(room_objects() + [wall_across()])
    assert kinds(scene) == []
    assert kinds(scene, thorough=True) == ["separate_air_volumes", "blocked_direct_path"]
    assert issue_of(scene, "separate_air_volumes", thorough=True).polylines == ((SOURCE, RECEIVER),)


def test_faces_no_ray_reaches():
    # both in the west half: the east half's faces are out of their reach
    scene = scene_of(room_objects() + [wall_across()], receivers=[(2.5, 3.0, 1.5)])
    assert kinds(scene, thorough=True) == ["unreached_faces"]
    issue = issue_of(scene, "unreached_faces", thorough=True)
    assert issue.severity == "info"
    # the wall at x = 7, whole, is beyond the partition; the floor and the others reach into the west half
    geometry = RoomGeometry.from_scene(scene)
    (east,) = [i for i, face in enumerate(geometry.faces) if np.allclose(geometry.vertices[list(face), 0], 7.0)]
    assert issue.face_ids == (east,)


def test_rays_leave_an_open_boundary():
    issue = issue_of(shoebox(leaves=5), "leaks", thorough=True)
    assert kinds(shoebox(leaves=5), thorough=True) == ["open_edges", "leaks"]
    assert issue.count == 1 and len(issue.points) > 0
    assert all(abs(p[2] - 3.0) > 1e-9 for p in issue.points)  # rays leave from the surfaces, not from the gap


def test_a_blocked_direct_path_is_info():
    scene = scene_of(room_objects() + [panel(3.0, 1.0, 3.5, 0.0, 2.5)])
    assert kinds(scene, thorough=True) == ["blocked_direct_path"]
    issue = issue_of(scene, "blocked_direct_path", thorough=True)
    assert issue.severity == "info" and issue.polylines == ((SOURCE, RECEIVER),)


def test_the_thorough_checks_are_seeded():
    scene = scene_of(room_objects() + [wall_across()], receivers=[(2.5, 3.0, 1.5)])
    assert check_scene(scene, thorough=True, warn=False) == check_scene(scene, thorough=True, warn=False)


# ---------------------------------------------------------------------------
# Nothing changes
# ---------------------------------------------------------------------------


def snapshot(geometry):
    return (
        geometry.vertices.copy(),
        copy.deepcopy((geometry.faces, geometry.face_materials, geometry.face_names, geometry.face_roles, geometry.obstacle_faces)),
        {name: (m.absorption.copy(), None if m.scattering is None else m.scattering.copy()) for name, m in geometry.materials.items()},
        (geometry.is_closed, geometry.open_edge),
    )


@pytest.mark.parametrize("leaves", [5, 6])
def test_nothing_in_the_scene_or_its_geometry_changes(leaves):
    objects = room_objects(leaves) + [panel(3.0, 1.0, 3.5, 0.0, 2.5), panel(3.0, 1.0, 3.5, 0.0, 2.5, name="again")]
    scene = scene_of(objects, receivers=[RECEIVER, (4.0, 3.0, 0.05)])
    before = json.dumps(scene.__data__, default=str, sort_keys=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geometry = RoomGeometry.from_scene(scene)
        kept = snapshot(geometry)
        assert check_scene(scene, thorough=True, geometry=geometry)
    after = snapshot(geometry)
    assert np.array_equal(kept[0], after[0]) and kept[1] == after[1] and kept[3] == after[3]
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(kept[2].values(), after[2].values()))
    assert json.dumps(scene.__data__, default=str, sort_keys=True) == before


def test_each_issue_warns_unless_told_not_to():
    scene = scene_of(room_objects(5), receivers=[RECEIVER, (4.0, 3.0, 0.05)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        issues = check_scene(scene)
    ours = [w for w in caught if issubclass(w.category, SceneCheckWarning)]
    assert [str(w.message) for w in ours] == [issue.message for issue in issues]
    assert issubclass(SceneCheckWarning, UserWarning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_scene(scene, warn=False)
    assert not [w for w in caught if issubclass(w.category, SceneCheckWarning)]


def test_an_issue_is_plain_data():
    issue = issue_of(shoebox(leaves=5), "open_edges")
    assert isinstance(issue, SceneIssue)
    data = issue.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert set(data) == {"kind", "severity", "message", "count", "points", "polylines", "face_ids"}


# ---------------------------------------------------------------------------
# Scene.simulate(check=)
# ---------------------------------------------------------------------------


def simulated(scene, **options):
    method = Mono(image_source_order=2, ray_tracing=True, n_rays=500, duration=0.2, seed=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rirs = scene.simulate(method, **options)
    return {key: np.array(ir.denormalized()) for key, ir in rirs.items()}, [w for w in caught if issubclass(w.category, SceneCheckWarning)]


def test_simulate_without_check_is_unchanged_and_with_check_only_warns():
    scene = shoebox(receivers=[RECEIVER, (4.0, 3.0, 0.05)])
    default, none = simulated(scene)
    unchecked, none_either = simulated(scene, check=False)
    checked, found = simulated(scene, check=True)
    assert not none and not none_either
    assert default.keys() == unchecked.keys() == checked.keys()
    assert all(np.array_equal(default[k], unchecked[k]) and np.array_equal(default[k], checked[k]) for k in default)
    assert [str(w.message) for w in found] == [issue.message for issue in check_scene(scene, warn=False)]
