"""set_diffraction_edges: a room diffracts at a chosen subset of its edges, and at all of them without a selection."""

import gc
import weakref

import numpy as np
import pytest
from compas.datastructures import Mesh
from compas.geometry import Box

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.hybrid import diffraction
from compas_acoustics.hybrid.diffraction import btms_paths
from compas_acoustics.hybrid.diffraction import clear_diffraction_edges
from compas_acoustics.hybrid.diffraction import diffraction_edges
from compas_acoustics.hybrid.diffraction import diffraction_paths
from compas_acoustics.hybrid.diffraction import enclosure_edges
from compas_acoustics.hybrid.diffraction import obstacle_edges
from compas_acoustics.hybrid.diffraction import set_diffraction_edges
from compas_acoustics.hybrid.pair import Pair
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.simulation_methods import Ambisonics
from compas_acoustics.simulation_methods import Binaural
from compas_acoustics.simulation_methods import SimulationContext

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
SOURCE = (2.0, 2.0, 1.5)
RECEIVER = (7.0, 5.0, 1.5)  # behind the pillar
F = np.logspace(np.log10(20.0), np.log10(16000.0), 40)
FAST = dict(tail="eyring", image_source_order=2, duration=0.3, seed=1)


def pillar_scene():
    """A shoebox with a pillar of the boundary (four room edges) and a free panel (four obstacle edges)."""
    scene = Scene("pillar and panel")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(10, 8, 3, materials=WALL))
    pillar = Mesh.from_shape(Box.from_corner_corner_height([4, 3, 0], [5, 4, 0], 3))
    scene.add_acoustic_object(AcousticObject(pillar, WALL, name="pillar"))
    panel = Mesh.from_vertices_and_faces([[3, 5, 0.5], [3, 6, 0.5], [3, 6, 2.5], [3, 5, 2.5]], [[0, 1, 2, 3]])
    scene.add_acoustic_object(AcousticObject(panel, WALL, name="panel", role="obstacle"))
    scene.add_source(Source("src", *SOURCE))
    scene.add_receiver(Receiver("rec", *RECEIVER))
    return scene


def room():
    return RoomGeometry.from_scene(pillar_scene())


def pair_of(geometry):
    return Pair(geometry, np.array(SOURCE), np.array(RECEIVER), np.eye(3), FS, 343.0)


def where(edge):
    return (*edge.start.tolist(), *edge.end.tolist())


def description(path, edges):
    """A diffraction path by value, its edge by position, since the index depends on the selection."""
    return (where(edges[path.edge]), path.order, path.zone, path.delay, path.distance, path.doa.tolist(), path.band_gain.tolist(), path.transfer(F).tolist())


def described(geometry):
    edges = diffraction_edges(geometry)
    return [description(p, edges) for p in diffraction_paths(pair_of(geometry), max_order=1)]


def test_without_a_selection_the_edges_are_the_obstacles_then_the_rooms():
    geometry = room()
    edges = diffraction_edges(geometry)
    assert [where(e) for e in edges] == [where(e) for e in obstacle_edges(geometry) + enclosure_edges(geometry)]
    assert len(edges) == 8


def test_a_subset_gives_exactly_the_subsets_paths():
    geometry = room()
    detected = diffraction_edges(geometry)
    every = described(geometry)
    for chosen in (detected[::2], detected[1::2], detected[-1:]):
        wanted = {where(e) for e in chosen}
        set_diffraction_edges(geometry, chosen)
        assert [where(e) for e in diffraction_edges(geometry)] == [where(e) for e in chosen]
        assert described(geometry) == [p for p in every if p[0] in wanted]
    assert len(every) > 1


def test_the_selection_keeps_the_order_of_detection():
    geometry = room()
    detected = diffraction_edges(geometry)
    set_diffraction_edges(geometry, detected[::-1] + detected[:2])
    assert [where(e) for e in diffraction_edges(geometry)] == [where(e) for e in detected]


def test_an_empty_selection_gives_no_paths():
    geometry = room()
    assert diffraction_paths(pair_of(geometry), max_order=1)  # fills the cache the selection must replace
    set_diffraction_edges(geometry, [])
    assert diffraction_edges(geometry) == []
    assert diffraction_paths(pair_of(geometry), max_order=1) == []
    assert btms_paths(pair_of(geometry), max_order=1) == []


def test_clearing_restores_every_edge():
    geometry = room()
    every = described(geometry)
    set_diffraction_edges(geometry, diffraction_edges(geometry)[:1])
    assert described(geometry) != every
    clear_diffraction_edges(geometry)
    assert described(geometry) == every
    clear_diffraction_edges(geometry)  # without a selection: nothing to do
    assert described(geometry) == every


def test_a_selection_replaces_the_previous_one():
    geometry = room()
    detected = diffraction_edges(geometry)
    set_diffraction_edges(geometry, detected[:1])
    set_diffraction_edges(geometry, detected[3:5])  # checked against every edge, not against the selection
    assert [where(e) for e in diffraction_edges(geometry)] == [where(e) for e in detected[3:5]]


def test_an_edge_of_another_room_raises_and_keeps_the_selection():
    geometry = room()
    set_diffraction_edges(geometry, diffraction_edges(geometry)[:1])
    scene = Scene("other")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(10, 8, 3, materials=WALL))
    pillar = Mesh.from_shape(Box.from_corner_corner_height([6, 3, 0], [7, 4, 0], 3))
    scene.add_acoustic_object(AcousticObject(pillar, WALL, name="pillar"))
    foreign = diffraction_edges(RoomGeometry.from_scene(scene))
    with pytest.raises(ValueError, match="4 of the 4 edges are not edges of this geometry"):
        set_diffraction_edges(geometry, foreign)
    assert len(diffraction_edges(geometry)) == 1


def test_something_that_is_not_an_edge_raises():
    geometry = room()
    with pytest.raises(TypeError, match="diffraction_edges"):
        set_diffraction_edges(geometry, [0, 1])


def test_a_selection_belongs_to_one_geometry_object():
    first, second = room(), room()
    set_diffraction_edges(first, [])
    assert diffraction_edges(first) == []
    assert len(diffraction_edges(second)) == 8


def test_a_selection_is_dropped_with_its_geometry():
    geometry = room()
    set_diffraction_edges(geometry, diffraction_edges(geometry)[:2])
    diffraction_paths(pair_of(geometry), max_order=0)
    gc.collect()
    held = len(diffraction._SELECTED)
    reference = weakref.ref(geometry)
    del geometry
    gc.collect()
    assert reference() is None
    assert len(diffraction._SELECTED) == held - 1


@pytest.mark.parametrize("tail", [dict(tail="eyring"), dict(tail="target", target_rt=0.4)], ids=["eyring", "target"])
@pytest.mark.parametrize("method", [Ambisonics, Binaural])
def test_a_hybrid_method_renders_the_selected_edges(method, tail):
    """The methods render with a copy of the context's geometry (capped absorption, for tail="target" a second one)."""
    context = SimulationContext.from_scene(pillar_scene())
    detected = diffraction_edges(context.geometry)
    settings = dict(FAST, **tail)

    def edges_rendered():
        run = method(diffraction=True, **settings)
        run.compute(context)
        (result,) = run.results.values()
        edges = diffraction_edges(result.core.pair.geometry)
        assert result.core.pair.geometry is not context.geometry
        return {where(edges[p.edge]) for p in result.core.diffraction_paths}

    every = edges_rendered()
    assert len(every) > 1
    one = next(e for e in detected if where(e) in every)
    set_diffraction_edges(context.geometry, [one])
    assert edges_rendered() == {where(one)}
    set_diffraction_edges(context.geometry, [])
    assert edges_rendered() == set()


def test_the_response_without_a_selection_is_unchanged():
    context = SimulationContext.from_scene(pillar_scene())

    def response(diffracting=True):
        (ir,) = Ambisonics(diffraction=diffracting, **FAST).compute(context).values()
        return np.asarray(ir.ir)

    default, off = response(), response(diffracting=False)
    assert not np.array_equal(default, off)
    set_diffraction_edges(context.geometry, diffraction_edges(context.geometry))
    assert np.array_equal(response(), default)
    set_diffraction_edges(context.geometry, [])
    assert np.array_equal(response(), off)
    clear_diffraction_edges(context.geometry)
    assert np.array_equal(response(), default)
