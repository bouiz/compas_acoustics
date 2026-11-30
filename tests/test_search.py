"""The image source search in processes of its own beside the ray trace: bit for bit the run that searches itself, and
no process left behind."""

import subprocess
import sys
import textwrap
import time
import warnings

import numpy as np
import pyroomacoustics as pra
import pytest
from compas.datastructures import Mesh

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.room import raytracing
from compas_acoustics.room import search
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.pra import source_to_pra
from compas_acoustics.room.raytracing import ray_traced_run
from compas_acoustics.simulation_methods import Mono
from compas_acoustics.simulation_methods import base
from compas_acoustics.worker import jobs
from compas_acoustics.worker.service import process_is_alive

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
MICS = np.array([[5.5, 2.4, 1.2], [6.0, 2.8, 1.5]]).T
# a process that says which it is and stays until it is killed
STAYS = "import os, sys, time; open(os.path.join(sys.argv[1], '..', 'pid'), 'w').write(str(os.getpid())); time.sleep(60)"


def scene():
    """A panel hides the first source from both microphones; the second and third are seen, the third a cardioid."""
    s = Scene("search")
    s.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    panel = Mesh.from_vertices_and_faces([[3.5, 1.5, 0.3], [3.5, 3.5, 0.3], [3.5, 3.5, 2.4], [3.5, 1.5, 2.4]], [[0, 1, 2, 3]])
    s.add_acoustic_object(AcousticObject(panel, WALL, name="panel", role="obstacle"))
    s.add_source(Source("hidden", 1.5, 2.5, 1.5))
    s.add_source(Source("seen", 2.5, 4.6, 1.6))
    s.add_source(Source("cardioid", 2.0, 4.4, 1.2, directivity="cardioid", direction=[1, -0.3, 0]))
    return s


def run(order=2, **kwargs):
    s = scene()
    directions = [np.eye(3), -np.eye(3)]
    return ray_traced_run(
        RoomGeometry.from_scene(s), [source_to_pra(x) for x in s.sources], MICS, FS, max_order=order, duration=0.4, n_rays=2000, seed=3, directions=directions, **kwargs
    )


def assert_same(found, expected):
    for m in range(2):
        for s in range(3):
            assert np.array_equal(found.responses[m][s], expected.responses[m][s])
            assert np.array_equal(found.histograms[m][s].energy, expected.histograms[m][s].energy)
    for a, b in zip(found.room.sources, expected.room.sources):
        for name in ("images", "orders", "walls", "damping", "directions"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    for a, b in zip(found.room.visibility, expected.room.visibility):
        assert np.array_equal(a, b)


def gone(pid, seconds=5.0):
    end = time.monotonic() + seconds
    while process_is_alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not process_is_alive(pid)


def pid_in(file, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if file.exists() and file.read_text():
            return int(file.read_text())
        time.sleep(0.02)
    pytest.fail("the search process did not start")


@pytest.mark.parametrize("order, processes", [(0, 2), (2, 1), (2, 2), (2, 3)])
def test_a_run_that_searches_in_processes_is_the_run_that_searches_itself(monkeypatch, order, processes):
    alone = run(order)
    assert bool(alone.room.visibility[0].any()) == (order > 0)
    monkeypatch.setattr(pra.Room, "image_source_model", lambda room: pytest.fail("searched here"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(order, search_processes=processes), alone)


def test_a_run_whose_processes_fail_searches_itself_and_warns(monkeypatch):
    alone = run()
    monkeypatch.setattr(search, "_SEARCH", "raise SystemExit('no such module')")
    with pytest.warns(UserWarning, match="no such module"):
        assert_same(run(search_processes=2), alone)


def test_a_process_with_another_copy_of_the_package_is_not_used(monkeypatch, tmp_path):
    alone = run()
    monkeypatch.setattr(search, "__file__", str(tmp_path / "search.py"))
    with pytest.warns(UserWarning, match="another copy"):
        assert_same(run(search_processes=1), alone)


@pytest.mark.parametrize("executable", ["", None, "program", "missing/python"])
def test_a_program_that_embeds_python_searches_itself(monkeypatch, tmp_path, executable):
    """``sys.executable`` may then be the program, which must not be started again: here a script that leaves a mark."""
    alone = run()
    program, mark = tmp_path / "program", tmp_path / "mark"
    program.write_text(f"#!/bin/sh\ntouch '{mark}'\n")
    program.chmod(0o755)
    monkeypatch.setattr(search.sys, "executable", str(tmp_path / executable) if executable else executable)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(search_processes=2), alone)
    assert not mark.exists()


def test_a_cancelled_run_stops_its_processes_and_removes_their_files(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "_SEARCH", STAYS)
    monkeypatch.setattr(search.tempfile, "tempdir", str(tmp_path))
    pids = []
    trace = raytracing._ray_tracing

    def cancelled_beside_the_search(room, directions):
        pids.append(pid_in(tmp_path / "pid"))
        assert jobs.cancel("search")
        return trace(room, directions)

    monkeypatch.setattr(raytracing, "_ray_tracing", cancelled_beside_the_search)
    jobs.start("search")
    try:
        # a run that did not stop its search would warn when it ends, search again and be stopped there
        with pytest.raises(jobs.Cancelled), warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            run(search_processes=1)
    finally:
        jobs.finish("search")
    assert gone(pids[0])
    assert [p.name for p in tmp_path.iterdir()] == ["pid"]


def test_the_processes_stop_when_the_process_that_started_them_dies(tmp_path):
    """However it dies: here at once, with no clean-up of its own."""
    script = tmp_path / "parent.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, pathlib, tempfile, time
            from compas_acoustics.room import search
            tempfile.tempdir = {str(tmp_path / "temp")!r}
            os.mkdir(tempfile.tempdir)
            search._SEARCH = {STAYS!r}
            with search.searching(None, [[0.0, 0.0, 0.0]], None, 48000, 1, 1) as found:
                while not (pathlib.Path(tempfile.tempdir) / "pid").exists():
                    time.sleep(0.02)
                os._exit(7)
            """
        )
    )
    assert subprocess.run([sys.executable, str(script)], timeout=60).returncode == 7
    assert gone(pid_in(tmp_path / "temp" / "pid"))


def test_a_script_without_a_main_guard_runs_once(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        textwrap.dedent(
            """
            import warnings
            import numpy as np, pyroomacoustics as pra
            import compas_acoustics as ca
            from compas_acoustics.room.geometry import RoomGeometry
            from compas_acoustics.room.raytracing import ray_traced_run
            warnings.simplefilter("error", UserWarning)
            print("started")
            s = ca.Scene("s")
            s.add_acoustic_objects(ca.AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=ca.AcousticMaterial("w", 0.2, 0.1)))
            mic = np.array([[5.0], [3.0], [1.5]])
            ray_traced_run(RoomGeometry.from_scene(s), [pra.SoundSource([1.5, 1.5, 1.6])], mic, 48000, max_order=1, duration=0.2, n_rays=500, seed=1, search_processes=1)
            print("done")
            """
        )
    )
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["started", "done"]


def test_only_a_long_search_gets_processes_and_a_core_is_left_to_the_trace(monkeypatch):
    monkeypatch.setattr(base.os, "cpu_count", lambda: 8)
    assert base._search_processes(6, 3, 20) == 0
    assert base._search_processes(246, 3, 1) == 0
    assert base._search_processes(408, 3, 1) == 1
    assert base._search_processes(408, 3, 2) == 2
    assert base._search_processes(408, 3, 20) == 7
    monkeypatch.setattr(base.os, "cpu_count", lambda: 1)
    assert base._search_processes(408, 3, 20) == 0


def test_mono_searches_in_the_processes_of_the_rule(monkeypatch):
    import compas_acoustics.simulation_methods.pra as module

    s = scene()
    s.add_receiver(Receiver("rec", 5.5, 2.4, 1.2))
    method = dict(image_source_order=2, n_rays=2000, duration=0.4)
    alone = s.simulate(Mono(**method))
    monkeypatch.setattr(module, "_search_processes", lambda faces, order, sources: sources)
    monkeypatch.setattr(pra.Room, "image_source_model", lambda room: pytest.fail("searched here"))
    for key, ir in s.simulate(Mono(**method)).items():
        assert np.array_equal(ir.ir, alone[key].ir)
