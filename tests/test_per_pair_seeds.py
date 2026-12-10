"""Seeded runs whose pairs are split over several runs."""

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.room import raytracing
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.pra import source_to_pra
from compas_acoustics.room.raytracing import directional_histograms
from compas_acoustics.room.raytracing import ray_traced_run
from compas_acoustics.simulation_methods import Mono

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
SOURCES = [Source("a", 1.5, 2.0, 1.5), Source("b", 5.0, 3.5, 1.2), Source("c", 2.0, 4.0, 1.6, directivity="cardioid", direction=[1, -0.3, 0])]
MICS = [[3.0, 1.0, 1.4], [5.5, 2.4, 1.2]]
DIRECTIONS = np.vstack([np.eye(3), -np.eye(3)])
OPTIONS = {"per_pair_seeds": True}
# the first tracer seed of a source at (1.5, 2, 1.5) with seed 1, as every process and session finds it
PINNED = 16713214027302687724


@pytest.fixture(autouse=True)
def in_this_process(monkeypatch):
    """Every run here traces in this process, however slow the machine: a pool waits for each result its processes took,
    with no limit, so a test that gives them work runs them in a subprocess of its own with a time limit."""
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", float("inf"))


@pytest.fixture(scope="module")
def geometry():
    scene = Scene("split")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    return RoomGeometry.from_scene(scene)


def run(geometry, sources, mics, **options):
    """``{(source name, mic index): (response, directional energy)}`` of one seeded run."""
    traced = ray_traced_run(
        geometry,
        [source_to_pra(SOURCES[s]) for s in sources],
        np.array([MICS[m] for m in mics]).T,
        FS,
        max_order=2,
        n_rays=4000,
        duration=0.4,
        seed=1,
        directions=[DIRECTIONS] * len(mics),
        **options,
    )
    return {(s, m): (traced.responses[j][i], traced.histograms[j][i].energy) for i, s in enumerate(sources) for j, m in enumerate(mics)}


def splits():
    everything = list(range(len(SOURCES))), list(range(len(MICS)))
    return {
        "by source": [([s], everything[1]) for s in everything[0]],
        "by receiver": [(everything[0], [m]) for m in everything[1]],
        "sources reversed": [(everything[0][::-1], everything[1])],
        "one pair a run": [([s], [m]) for s in everything[0] for m in everything[1]],
    }


@pytest.mark.parametrize("split", list(splits()))
def test_a_pair_is_the_same_in_any_split_of_the_run(geometry, split):
    joint = run(geometry, range(len(SOURCES)), range(len(MICS)), **OPTIONS)
    parts = {}
    for sources, mics in splits()[split]:
        parts.update(run(geometry, sources, mics, **OPTIONS))
    differences = {pair: float(np.abs(parts[pair][0] - joint[pair][0]).max() / np.abs(joint[pair][0]).max()) for pair in joint}
    assert all(np.array_equal(parts[pair][0], joint[pair][0]) for pair in joint), differences
    assert all(np.array_equal(parts[pair][1], joint[pair][1]) for pair in joint)


def test_a_seed_of_a_pair_depends_on_its_key_alone():
    """The same in every process and session (no ``hash``); positions rounded to 0.1 mm."""
    position = [1.5, 2.0, 1.5]
    sequence = raytracing._pair_seed(1, raytracing._PART_SEED, (position,), 0)
    assert int(sequence.generate_state(1, np.uint64)[0]) == PINNED
    nudged = raytracing._pair_seed(1, raytracing._PART_SEED, ([1.5 + 1e-6, 2.0, 1.5],), 0)
    assert np.array_equal(nudged.generate_state(4), sequence.generate_state(4))
    others = [
        raytracing._pair_seed(2, raytracing._PART_SEED, (position,), 0),
        raytracing._pair_seed(1, raytracing._PART_SEED, (position,), 1),
        raytracing._pair_seed(1, raytracing._PART_SEED, ([1.5, 2.0, 1.6],), 0),
        raytracing._pair_seed(1, raytracing._TAIL_SEED, (position, position)),
        raytracing._pair_seed(2**40, raytracing._PART_SEED, (position,), 0),
    ]
    states = {tuple(s.generate_state(4)) for s in [sequence] + others}
    assert len(states) == len(others) + 1
    with pytest.raises(ValueError):
        raytracing._pair_seed(-1, raytracing._PART_SEED, (position,), 0)


def test_a_run_with_per_pair_seeds_is_the_same_in_processes(tmp_path):
    """The pool forced on, with one process beside this one, in a subprocess that may take 5 minutes at most."""
    script = tmp_path / "pool.py"
    script.write_text(
        textwrap.dedent(
            """
            import re
            import warnings

            import numpy as np
            from compas_acoustics import AcousticMaterial, AcousticObjectsLibrary, Scene, Source
            from compas_acoustics.room import processes, raytracing
            from compas_acoustics.room.geometry import RoomGeometry
            from compas_acoustics.room.pra import source_to_pra

            scene = Scene("pool")
            scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=AcousticMaterial("wall", 0.2, 0.1)))
            geometry = RoomGeometry.from_scene(scene)
            sources = [Source("a", 1.5, 2.0, 1.5), Source("c", 2.0, 4.0, 1.6, directivity="cardioid", direction=[1, -0.3, 0])]
            mics = np.array([[3.0, 1.0, 1.4], [5.5, 2.4, 1.2]]).T
            directions = [np.vstack([np.eye(3), -np.eye(3)])] * 2

            def run():
                return raytracing.ray_traced_run(
                    geometry, [source_to_pra(s) for s in sources], mics, 48000, max_order=1, n_rays=2000, duration=0.3, seed=1,
                    directions=directions, per_pair_seeds=True,
                )

            raytracing._PROCESS_SECONDS = float("inf")
            alone = run()
            # a pool that failed and fell back to this process fails the test; no other warning does
            warnings.filterwarnings("error", message=re.escape(processes._FAILED.split("{}")[0]), category=UserWarning)
            raytracing._PROCESS_SECONDS = -1.0
            processes.os.cpu_count = lambda: 2
            given, work = [], processes.Pool.work
            processes.Pool.work = lambda pool, job, tasks: given.append(tasks) or work(pool, job, tasks)
            found = run()
            assert given, "no task went to a process"
            for m in range(2):
                for s in range(2):
                    assert np.array_equal(found.responses[m][s], alone.responses[m][s])
                    assert np.array_equal(found.histograms[m][s].energy, alone.histograms[m][s].energy)
            print("same")
            """
        )
    )
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "same", done.stderr[-2000:]


def test_directional_histograms_with_per_pair_seeds_are_the_same_split_by_source(geometry):
    def histograms(sources):
        found = directional_histograms(
            geometry, [source_to_pra(SOURCES[s]) for s in sources], np.array(MICS).T, FS, [DIRECTIONS] * len(MICS), max_order=2, duration=0.4, n_rays=4000, seed=1, **OPTIONS
        )
        return {(s, m): found[m][i].energy for i, s in enumerate(sources) for m in range(len(MICS))}

    joint = histograms([0, 1, 2])
    split = {}
    for s in [2, 0, 1]:
        split.update(histograms([s]))
    assert all(np.array_equal(split[pair], joint[pair]) for pair in joint)


def test_without_per_pair_seeds_a_run_is_the_default_run(geometry):
    default = run(geometry, range(len(SOURCES)), range(len(MICS)))
    off = run(geometry, range(len(SOURCES)), range(len(MICS)), per_pair_seeds=False)
    on = run(geometry, range(len(SOURCES)), range(len(MICS)), per_pair_seeds=True)
    assert all(np.array_equal(off[pair][0], default[pair][0]) and np.array_equal(off[pair][1], default[pair][1]) for pair in default)
    # on, the rays and tails are others
    assert not any(np.array_equal(on[pair][0], default[pair][0]) for pair in default)


def mono_scene(sources, receivers):
    scene = Scene("split")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    for s in sources:
        scene.add_source(SOURCES[s])
    for m in receivers:
        scene.add_receiver(Receiver(f"r{m}", *MICS[m]))
    return scene


@pytest.mark.parametrize("split", ["by source", "by receiver"])
def test_mono_with_per_pair_seeds_gives_a_pair_the_same_response_in_any_split(split):
    method = dict(image_source_order=2, n_rays=4000, duration=0.4, seed=1, normalize=False, per_pair_seeds=True)
    joint = {(ir.source.name, ir.receiver.name): ir.ir for ir in mono_scene([0, 1, 2], [0, 1]).simulate(Mono(**method)).values()}
    runs = [([s], [0, 1]) for s in [2, 0, 1]] if split == "by source" else [([0, 1, 2], [m]) for m in [1, 0]]
    parts = {}
    for sources, receivers in runs:
        parts.update({(ir.source.name, ir.receiver.name): ir.ir for ir in mono_scene(sources, receivers).simulate(Mono(**method)).values()})
    assert parts.keys() == joint.keys()
    assert all(np.array_equal(parts[pair], joint[pair]) for pair in joint)


def test_mono_records_per_pair_seeds_only_when_on():
    assert "per_pair_seeds" not in Mono().generation
    assert "per_pair_seeds" not in Mono(per_pair_seeds=False).generation
    assert Mono(per_pair_seeds=True).generation["per_pair_seeds"] is True
    assert "per_pair_seeds" not in Mono(ray_tracing=False).generation
    with pytest.raises(ValueError, match="per_pair_seeds"):
        Mono(ray_tracing=False, per_pair_seeds=True)


@pytest.mark.parametrize("on", [False, True])
def test_the_hybrid_methods_trace_their_reference_and_histograms_with_per_pair_seeds(monkeypatch, geometry, on):
    pytest.importorskip("pyFDN")
    pytest.importorskip("spharpy")
    from compas_acoustics.simulation_methods import Ambisonics
    from compas_acoustics.simulation_methods import Binaural

    class Traced(Exception):
        pass

    seen = []

    def traced(per_pair_seeds):
        seen.append(per_pair_seeds)
        raise Traced

    monkeypatch.setattr(Mono, "_run", lambda method, *args, **kwargs: traced(method.per_pair_seeds))
    monkeypatch.setattr(raytracing, "directional_histograms", lambda *args, **kwargs: traced(kwargs["per_pair_seeds"]))
    context = SimpleNamespace(geometry=geometry, sources=[SOURCES[0]], receivers=[Receiver("r", *MICS[0])], sampling_rate=FS)
    room = SimpleNamespace(get_volume=lambda: 105.0, c=343.0)
    for method_class in (Binaural, Ambisonics):
        with pytest.raises(Traced):
            method_class(per_pair_seeds=on, n_rays=1000)._references(context, geometry, None, None)
        with pytest.raises(Traced):
            method_class(reference={}, late_envelope="directional", per_pair_seeds=on, n_rays=1000)._histograms(context, geometry, room, None, None, [DIRECTIONS], True, None)
    assert seen == [on] * 4


def test_ambisonics_with_per_pair_seeds_gives_a_pair_the_same_response_split_by_source(monkeypatch):
    """The reference, the directional histograms, the network: the whole hybrid pair, with its pairs rendered one at a
    time (how pairs rendered at once on threads round is the rendering's, not the seeds')."""
    pytest.importorskip("pyFDN")
    pytest.importorskip("spharpy")
    from compas_acoustics.simulation_methods import Ambisonics
    from compas_acoustics.simulation_methods import hybrid
    from compas_acoustics.simulation_methods import pra as mono_module

    monkeypatch.setattr(hybrid, "_pair_threads", lambda *args: 1)
    traced, trace = [], mono_module.ray_traced_run
    monkeypatch.setattr(mono_module, "ray_traced_run", lambda *args, **kwargs: traced.append(trace(*args, **kwargs)) or traced[-1])

    def responses(sources):
        traced.clear()
        method = Ambisonics(image_source_order=1, n_rays=2000, duration=0.5, late_envelope="directional", seed=1, normalize=False, per_pair_seeds=True)
        found = mono_scene(sources, [0]).simulate(method)
        assert all(ir.generation["per_pair_seeds"] is True and ir.generation["reference"]["per_pair_seeds"] is True for ir in found.values())
        names = [SOURCES[s].name for s in sources]
        return (
            {ir.source.name: ir.ir for ir in found.values()},
            {ir.source.name: ir.ir for ir in method.reference_rirs.values()},
            {name: traced[-1].histograms[0][i].energy for i, name in enumerate(names)},
        )

    joint = responses([0, 1])
    split = [{**a, **b} for a, b in zip(responses([1]), responses([0]))]
    for layer, found, expected in zip(("response", "reference", "histogram"), split, joint):
        for name in expected:
            a, b = found[name], expected[name]
            difference = np.abs(a - b).max() / np.abs(b).max() if a.shape == b.shape else f"shape {a.shape} against {b.shape}"
            assert a.shape == b.shape and np.array_equal(a, b), f"{layer} of {name}: {difference}"
