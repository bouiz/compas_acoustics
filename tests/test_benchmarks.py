"""The benchmark rooms and case table build. The cases of the table are not simulated (``invoke bench`` does that), only
a tiny one per method that every Python runs."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

import compas_acoustics as ca
from compas_acoustics.simulation_methods import SimulationContext

BENCHMARKS = pathlib.Path(__file__).parents[1] / "benchmarks"


def _load(name):
    """A script of ``benchmarks/``, which is not a package: they import each other by name, as when run."""
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rooms = _load("rooms")
memory = _load("memory")
run = _load("run")

# name: (faces as drawn, walls of the room, sources, receivers), as the README lists them
FACTS = {
    "shoebox": (6, 6, 4, 4),
    "small_office": (18, 30, 16, 2),
    "large_hall": (12, 18, 16, 2),
    "l_corridor": (8, 8, 16, 2),
    "hil_d24_1": (376, 274, 2, 3),
}


def test_every_room_is_listed():
    assert set(rooms.ROOMS) == set(FACTS)


@pytest.mark.parametrize("name", sorted(FACTS))
def test_the_room_closes_with_its_sources_and_receivers_inside(name):
    drawn, walls, sources, receivers = FACTS[name]
    scene = rooms.ROOMS[name]()
    context = SimulationContext.from_scene(scene)

    assert sum(o.acoustic_geometry.number_of_faces() for o in scene.acoustic_objects) == drawn
    assert len(context.geometry.faces) == walls
    assert context.geometry.is_closed
    assert (len(context.sources), len(context.receivers)) == (sources, receivers)
    assert not context.outside
    assert [s.name for s in context.sources][:1] == ["s01"]


def test_a_room_takes_the_first_sources_and_receivers():
    scene = rooms.small_office(n_sources=3, n_receivers=1)
    assert [s.name for s in scene.sources] == ["s01", "s02", "s03"]
    assert [r.name for r in scene.receivers] == ["r01"]
    with pytest.raises(ValueError):
        rooms.small_office(n_sources=17)


def test_the_corridor_legs_are_one_room():
    # a wall between the legs would silence one leg for the other
    geometry = SimulationContext.from_scene(rooms.l_corridor()).geometry
    assert geometry.volume == pytest.approx((24 * 2.5 + 13.5 * 2.5) * 3.0)


def test_every_case_fits_its_room():
    names = [case.name for case in run.CASES]
    assert len(names) == len(set(names))
    assert {c.name for c in run.selected("quick")} < {c.name for c in run.selected("full")} == set(names)
    for case in run.CASES:
        scene = rooms.ROOMS[case.room](n_sources=case.sources, n_receivers=case.receivers or None)
        assert len(scene.sources) == case.sources


@pytest.mark.parametrize("case", run.CASES, ids=lambda case: case.name)
def test_every_case_gives_settings_its_method_takes(case):
    reason = run.missing_for(case.method)
    if reason:
        pytest.skip(reason)
    settings = dict(case.settings, seed=run.SEED)
    if case.method == "energy_map":
        assert run.map_points(rooms.ROOMS[case.room](), settings["spacing"])
    else:
        run.method_class(case.method)(**settings)


TINY = [
    run.Case("tiny-mono", "shoebox", "mono", 1, 1, dict(image_source_order=1, ray_tracing=False, air_absorption=True)),
    run.Case("tiny-map", "shoebox", "energy_map", 1, 0, dict(spacing=2.0, image_source_order=1, n_rays=1000, duration=0.2)),
]


@pytest.mark.parametrize("case", TINY, ids=lambda case: case.name)
def test_a_case_runs_without_the_hybrid_methods(case, monkeypatch):
    # as below Python 3.11, where reading compas_acoustics.Ambisonics raises: here the runner's view of it has none
    monkeypatch.setattr(run, "ca", types.SimpleNamespace(Mono=ca.Mono, EnergyMap=ca.EnergyMap))
    assert run.missing_for(case.method) is None

    first, second = run.simulate(case), run.simulate(case)

    assert first["sha256"] == second["sha256"]
    assert first["receivers"] >= 1 and first["seconds"] > 0


def test_the_hash_depends_on_values_and_shapes():
    values = np.arange(6.0)
    assert run.digest([values]) == run.digest([values.copy()])
    assert run.digest([values]) != run.digest([values.reshape(2, 3)])
    assert run.digest([values]) != run.digest([values + 1e-15])


def test_the_memory_of_this_process_is_read():
    used, processes = memory.tree_memory(os.getpid())
    assert used > 10 * 2**20
    assert processes >= 1


def test_the_memory_of_a_started_process_is_added():
    # the child waits for a process of its own, which says when it runs and ends with its input
    inner = "import sys; print(flush=True); sys.stdin.read()"
    outer = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {inner!r}])"
    child = subprocess.Popen([sys.executable, "-c", outer], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        child.stdout.readline()
        used, processes = memory.tree_memory(child.pid)
    finally:
        child.communicate()
    assert processes >= 2
    assert used > 2 * 2**20


def test_two_reports_compare():
    row = {"name": "case", "sources": 1, "receivers": 1, "settings": {}, "status": "ok", "seconds": 2.0, "peak_bytes": 2**20, "sha256": "a" * 64}
    facts = {"compas_acoustics": "0", "commit": None, "python": "3", "os": "os", "cores": 1, "memory_bytes": 2**30, "pyroomacoustics": "0", "max_processes": None}
    before = {"machine": facts, "repeats": 1, "cases": [row]}
    after = json.loads(json.dumps(before))
    assert "| 1.00 |" in run.comparison(before, after) and "identical" in run.comparison(before, after)
    after["cases"][0].update(seconds=1.0, sha256="b" * 64)
    text = run.comparison(before, after)
    assert "| 0.50 |" in text and "different" in text
    assert "`aaaaaaaaaaaa`" in run.table(before)
