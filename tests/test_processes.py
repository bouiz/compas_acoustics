"""The image source searches and the parts of the ray trace in processes of their own: bit for bit the run that does it
all itself, on any number of cores, and no process left behind."""

import io
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from compas.datastructures import Mesh

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.room import processes
from compas_acoustics.room import raytracing
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.pra import source_to_pra
from compas_acoustics.room.raytracing import directional_histograms
from compas_acoustics.room.raytracing import ray_traced_run
from compas_acoustics.simulation_methods import Mono
from compas_acoustics.worker import jobs
from compas_acoustics.worker.service import process_is_alive

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
MICS = np.array([[5.5, 2.4, 1.2], [6.0, 2.8, 1.5]]).T
DIRECTIONS = [np.eye(3), -np.eye(3)]
# A process that says which it is, in a file of its own written whole, pid<i>, and stays until it is killed. One file
# each: on Windows a file cannot be replaced while another process reads it.
STAYS = (
    "import os, sys, time; pid = os.path.join(sys.argv[1], '..', 'pid' + sys.argv[2]); "
    "open(pid + '.part', 'w').write(str(os.getpid())); os.replace(pid + '.part', pid); time.sleep(60)"
)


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


def run(order=2, duration=0.4, **kwargs):
    s = scene()
    return ray_traced_run(
        RoomGeometry.from_scene(s), [source_to_pra(x) for x in s.sources], MICS, FS, max_order=order, duration=duration, n_rays=2000, seed=3, directions=DIRECTIONS, **kwargs
    )


def histograms(**kwargs):
    s = scene()
    return directional_histograms(
        RoomGeometry.from_scene(s), [source_to_pra(x) for x in s.sources], MICS, FS, DIRECTIONS, max_order=2, duration=0.4, n_rays=2000, seed=3, **kwargs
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


@pytest.fixture(autouse=True)
def memory_free(monkeypatch):
    """A machine whose memory is free, whatever else runs on the one that tests: the processes are counted for half of
    it, unless a test says what is available."""
    monkeypatch.setattr(processes, "_available_memory", lambda: processes._physical_memory())


@pytest.fixture
def in_processes(monkeypatch):
    """What is left after the first part goes to processes however short it is."""
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)


@pytest.fixture
def alone_then_in_processes(monkeypatch):
    """The run that does it all itself; after it, what is left after the first part goes to processes."""
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9)
    alone = run()
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    return alone


@pytest.fixture
def given(monkeypatch):
    """The tasks of every job given to processes."""
    tasks, work = [], processes.Pool.work
    monkeypatch.setattr(processes.Pool, "work", lambda pool, job, some: tasks.append(list(some)) or work(pool, job, some))
    return tasks


@pytest.fixture
def started(monkeypatch):
    """How many processes every pool that started was told to start."""
    counts, start = [], processes.Pool._start
    monkeypatch.setattr(processes.Pool, "_start", lambda pool, n: counts.append(n) or start(pool, n))
    return counts


@pytest.fixture
def limits(monkeypatch):
    """The ``max_processes`` of every pool made."""
    made, init = [], processes.Pool.__init__
    monkeypatch.setattr(processes.Pool, "__init__", lambda pool, max_processes=None: made.append(max_processes) or init(pool, max_processes))
    return made


def mono_scene():
    s = scene()
    s.add_receiver(Receiver("rec", 5.5, 2.4, 1.2))
    return s


def gone(pid, seconds=5.0):
    end = time.monotonic() + seconds
    while process_is_alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not process_is_alive(pid)


def pids_in(folder, seconds=10.0):
    """The processes of STAYS that said which they are in ``folder``, once one has."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pids = [int(file.read_text()) for file in folder.glob("pid*") if not file.suffix]
        if pids:
            return pids
        time.sleep(0.02)
    pytest.fail("the process did not start")


def test_a_short_run_starts_no_process(monkeypatch, given):
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process started"))
    run()
    histograms()
    assert given == []


@pytest.mark.parametrize("cores", [2, 3, 8, 64])
def test_a_run_in_processes_is_the_run_that_does_it_all_itself(monkeypatch, given, cores):
    """So a seed gives the same responses on every machine."""
    alone, alone_histograms = run(), histograms()
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    monkeypatch.setattr(processes.os, "cpu_count", lambda: cores)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(), alone)
        for found, expected in zip(histograms(), alone_histograms):
            for a, b in zip(found, expected):
                assert np.array_equal(a.energy, b.energy)
    parts = [("part", s, k) for s in range(3) for k in range(raytracing.PARTS)][1:]
    assert given == [parts + [("search", 2), ("search", 1), ("search", 0)], parts]


def test_a_part_draws_from_its_own_seed_alone(monkeypatch):
    """Parts traced in another order, as processes trace them, sum to the same histograms."""
    alone = run()
    real = raytracing._traced_part

    def after_another(engine, trace, source, part):
        # another source's last part traced before, its result dropped: the generator is then left elsewhere
        real(engine, trace, 2, raytracing.PARTS - 1)
        return real(engine, trace, source, part)

    monkeypatch.setattr(raytracing, "_traced_part", after_another)
    assert_same(run(), alone)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("here", [False, True])
def test_a_source_is_searched_here_or_in_a_process_alike(monkeypatch, in_processes, order, here):
    """The search here takes the sources from the first on until a process has taken the rest."""
    alone = run(order)
    assert bool(alone.room.visibility[0].any()) == (order > 0)
    searched, search = [], raytracing.search_source
    monkeypatch.setattr(raytracing, "search_source", lambda room, index: searched.append(index) or search(room, index))
    if not here:
        monkeypatch.setattr(processes._Work, "claim", lambda work, index: False)
    else:
        # one process, which has the parts to trace first
        monkeypatch.setattr(processes.os, "cpu_count", lambda: 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(order), alone)
    assert searched == ([0, 1, 2] if here else [])


def test_a_short_trace_with_a_long_search_searches_the_first_source_here_and_the_rest_in_processes(monkeypatch, given):
    alone = run()
    # the first part takes no time and the first search 100 s
    clock = iter([0.0, 0.0, 0.0, 100.0])
    monkeypatch.setattr(raytracing, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(), alone)
    (tasks,) = given
    assert tasks[-2:] == [("search", 2), ("search", 1)] and len(tasks) == 3 * raytracing.PARTS - 1 + 2


def test_the_processes_of_a_run_trace_the_longer_run_after_it(monkeypatch, given):
    """As Mono's do when it lengthens a response: they start once, and the second run gives them every part."""
    alone = run(duration=0.6)
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    started, start = [], processes.Pool._start
    monkeypatch.setattr(processes.Pool, "_start", lambda pool, n: started.append(n) or start(pool, n))
    with warnings.catch_warnings(), processes.Pool() as pool:
        warnings.simplefilter("error", UserWarning)
        shorter = run(pool=pool)
        assert pool.started
        assert_same(run(duration=0.6, searched=shorter.room, pool=pool), alone)
    assert len(started) == 1
    assert [len(tasks) for tasks in given] == [3 * raytracing.PARTS - 1 + 3, 3 * raytracing.PARTS]


def test_a_closed_pool_stops_its_processes_and_removes_their_files(monkeypatch, tmp_path, in_processes):
    monkeypatch.setattr(processes.tempfile, "tempdir", str(tmp_path))
    with processes.Pool() as pool:
        run(pool=pool)
        (folder,) = tmp_path.iterdir()
        supervisor = pool._supervisor
    assert supervisor.poll() is not None
    assert list(tmp_path.iterdir()) == [] and not pool.started
    assert pool.work({}, [("part", 0, 0)]) is None


def test_mono_gives_its_runs_one_pool(monkeypatch):
    import compas_acoustics.simulation_methods.pra as module

    s = scene()
    s.add_receiver(Receiver("rec", 5.5, 2.4, 1.2))
    method = dict(image_source_order=2, n_rays=2000, duration=0.4)
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9)
    alone = s.simulate(Mono(**method))
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    pools, traced = [], module.ray_traced_run
    monkeypatch.setattr(module, "ray_traced_run", lambda *args, **kwargs: pools.append(kwargs["pool"]) or traced(*args, **kwargs))
    for key, ir in s.simulate(Mono(**method)).items():
        assert np.array_equal(ir.ir, alone[key].ir)
    (pool,) = pools
    assert isinstance(pool, processes.Pool) and pool._supervisor is None and not pool.started


def test_a_run_whose_processes_fail_runs_here_and_warns(monkeypatch, in_processes):
    alone = run()
    monkeypatch.setattr(processes, "_WORK", "raise SystemExit('no such module')")
    with pytest.warns(UserWarning, match="no such module"), processes.Pool() as pool:
        assert_same(run(pool=pool), alone)
        # and gives no work after
        assert not pool.started
        assert_same(run(pool=pool), alone)


def test_a_process_with_another_copy_of_the_package_is_not_used(monkeypatch, in_processes):
    alone = run()
    monkeypatch.setattr(processes, "__file__", processes.__file__ + ".other")
    with pytest.warns(UserWarning, match="another copy"):
        assert_same(run(), alone)


@pytest.mark.parametrize("executable", ["", None, "program", "missing/python"])
def test_a_program_that_embeds_python_runs_it_all_itself(monkeypatch, tmp_path, in_processes, executable):
    """``sys.executable`` may then be the program, which must not be started again: here a script that leaves a mark."""
    alone = run()
    program, mark = tmp_path / "program", tmp_path / "mark"
    program.write_text(f"#!/bin/sh\ntouch '{mark}'\n")
    program.chmod(0o755)
    monkeypatch.setattr(processes.sys, "executable", str(tmp_path / executable) if executable else executable)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(), alone)
    assert not mark.exists()


def test_one_core_runs_it_all_itself(monkeypatch, in_processes):
    alone = run()
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 1)
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process started"))
    assert_same(run(), alone)


@pytest.mark.parametrize("memory, started", [(64 * 2**30, [15]), (2 * 2**30, [5]), (2**28, [])])
def test_the_processes_fit_in_half_the_machines_memory(monkeypatch, in_processes, memory, started):
    """With 16 cores and 200 MB each; where not one fits, the run does it all itself."""
    alone = run()
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(processes, "_physical_memory", lambda: memory)
    counts, start = [], processes.Pool._start
    monkeypatch.setattr(processes.Pool, "_start", lambda pool, n: counts.append(n) or start(pool, n))
    assert_same(run(), alone)
    assert counts == started


def test_the_machines_memory_is_read():
    assert processes._physical_memory() >= 2**30


@pytest.mark.parametrize("cancelled_in, searches", [(1, 0), (2, 3)])
def test_a_cancelled_run_starts_no_part_and_no_search_here(monkeypatch, cancelled_in, searches):
    """Without processes: cancelled in the first part, it does not search; in the second, it does not trace a third."""
    import pyroomacoustics as pra

    def traced(*part):
        traces.append(part)
        if len(traces) == cancelled_in:
            jobs.cancel("cancelled")
        return trace(*part)

    searched, traces = [], []
    search, trace = pra.Room.image_source_model, raytracing._traced_part
    monkeypatch.setattr(pra.Room, "image_source_model", lambda room: searched.append(room) or search(room))
    monkeypatch.setattr(raytracing, "_traced_part", traced)
    jobs.start("cancelled")
    try:
        with pytest.raises(jobs.Cancelled):
            run()
    finally:
        jobs.finish("cancelled")
    assert (len(traces), len(searched)) == (cancelled_in, searches)


@pytest.mark.parametrize("order", [0, 2])
def test_a_cancelled_run_stops_its_processes_and_removes_their_files(monkeypatch, tmp_path, in_processes, order):
    monkeypatch.setattr(processes, "_WORK", STAYS)
    monkeypatch.setattr(processes.tempfile, "tempdir", str(tmp_path))

    def cancel_once_started():
        pids_in(tmp_path)
        jobs.cancel("trace")

    canceller = threading.Thread(target=cancel_once_started)
    jobs.start("trace")
    try:
        canceller.start()
        # a run that did not stop its processes would warn when it ends and run here, to its end
        with pytest.raises(jobs.Cancelled), warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            run(order)
    finally:
        canceller.join()
        jobs.finish("trace")
    assert all(gone(pid) for pid in pids_in(tmp_path))
    # the processes' folder is removed: only the files STAYS wrote beside it are left
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith("pid")] == []


def test_the_processes_stop_when_the_process_that_started_them_dies(tmp_path):
    """However it dies: here at once, with no clean-up of its own."""
    script = tmp_path / "parent.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, pathlib, tempfile, time
            from compas_acoustics.room import processes
            tempfile.tempdir = {str(tmp_path / "temp")!r}
            os.mkdir(tempfile.tempdir)
            processes._WORK = {STAYS!r}
            pool = processes.Pool()
            assert pool.work({{}}, [("part", 0, 0)]) is not None
            while not [file for file in pathlib.Path(tempfile.tempdir).glob("pid*") if not file.suffix]:
                time.sleep(0.02)
            os._exit(7)
            """
        )
    )
    assert subprocess.run([sys.executable, str(script)], timeout=60).returncode == 7
    assert all(gone(pid) for pid in pids_in(tmp_path / "temp"))


def test_a_script_without_a_main_guard_runs_once(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        textwrap.dedent(
            """
            import warnings
            import numpy as np, pyroomacoustics as pra
            import compas_acoustics as ca
            from compas_acoustics.room import raytracing
            from compas_acoustics.room.geometry import RoomGeometry
            warnings.simplefilter("error", UserWarning)
            raytracing._PROCESS_SECONDS = -1.0
            print("started")
            s = ca.Scene("s")
            s.add_acoustic_objects(ca.AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=ca.AcousticMaterial("w", 0.2, 0.1)))
            mic = np.array([[5.0], [3.0], [1.5]])
            source = [pra.SoundSource([1.5, 1.5, 1.6])]
            raytracing.ray_traced_run(RoomGeometry.from_scene(s), source, mic, 48000, max_order=1, duration=0.2, n_rays=500, seed=1)
            print("done")
            """
        )
    )
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["started", "done"]


@pytest.mark.parametrize("n_jobs, processes_started", [(None, 4), (1, 0), (2, 1), (4, 3), (9, 4)])
def test_n_jobs_is_the_most_processes_of_a_run_this_one_counted(monkeypatch, in_processes, started, n_jobs, processes_started):
    """On five cores, where the pool starts four by itself: the same run, bit for bit, at every value."""
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9)
    alone, alone_histograms = run(), histograms()
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(n_jobs=n_jobs), alone)
        for found, expected in zip(histograms(n_jobs=n_jobs), alone_histograms):
            for a, b in zip(found, expected):
                assert np.array_equal(a.energy, b.energy)
    assert started == ([processes_started] * 2 if processes_started else [])


def test_one_job_starts_no_process(monkeypatch, in_processes):
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process started"))
    run(n_jobs=1)
    histograms(n_jobs=1)
    with processes.Pool(max_processes=0) as pool:
        assert pool.work({}, [("part", 0, 0)]) is None and not pool.started


def test_a_pool_given_to_a_run_keeps_its_own_limit(monkeypatch, in_processes, started):
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 5)
    with processes.Pool(max_processes=1) as pool:
        run(pool=pool, n_jobs=4)
    assert started == [1]


@pytest.mark.parametrize("n_jobs", [0, -1, 1.5, True, "2"])
def test_n_jobs_is_none_or_a_positive_int(n_jobs):
    for made in (Mono, run, histograms):
        with pytest.raises(ValueError, match="n_jobs must be None or an int of 1 or more"):
            made(n_jobs=n_jobs)


@pytest.mark.parametrize("n_jobs", [0, -1, 1.5, True, "2"])
def test_the_hybrid_methods_refuse_an_n_jobs_that_is_not_none_or_a_positive_int(n_jobs):
    pytest.importorskip("pyFDN")
    from compas_acoustics.simulation_methods import Ambisonics
    from compas_acoustics.simulation_methods import Binaural

    for made in (Binaural, Ambisonics):
        with pytest.raises(ValueError, match="n_jobs must be None or an int of 1 or more"):
            made(n_jobs=n_jobs)


@pytest.mark.parametrize("max_processes", [-1, 1.5, True])
def test_max_processes_is_none_or_a_non_negative_int(max_processes):
    with pytest.raises(ValueError, match="max_processes must be None or a non-negative int"):
        processes.Pool(max_processes=max_processes)


@pytest.mark.parametrize("n_jobs", [None, 1, 3])
def test_mono_gives_its_pool_n_jobs_and_its_responses_do_not_depend_on_it(monkeypatch, limits, n_jobs):
    s = mono_scene()
    method = dict(image_source_order=2, n_rays=2000, duration=0.4)
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9)
    alone = s.simulate(Mono(**method))
    del limits[:]
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 5)
    found = s.simulate(Mono(**method, n_jobs=n_jobs))
    assert limits == [None if n_jobs is None else n_jobs - 1]
    for key, ir in found.items():
        assert np.array_equal(ir.ir, alone[key].ir)
        # not a setting of the response, which is the same at every value
        assert ir.generation == alone[key].generation and "n_jobs" not in ir.generation


def test_the_worker_takes_n_jobs_as_a_setting(limits):
    from compas_acoustics.worker import api

    settings = dict(image_source_order=1, n_rays=500, duration=0.2)
    api.simulate(mono_scene(), "mono", dict(settings, n_jobs=1))
    api.simulate(mono_scene(), "mono", settings)
    assert limits == [0, None]


def test_the_hybrid_methods_give_n_jobs_to_every_trace_they_make(limits):
    """The reference they run, and the directional histograms of a reference they are given."""
    pytest.importorskip("pyFDN")
    from compas_acoustics.simulation_methods import Ambisonics

    s = mono_scene()
    settings = dict(image_source_order=1, n_rays=500, seed=3)
    s.simulate(Ambisonics(duration=0.3, n_jobs=3, **settings))
    assert limits and set(limits) == {2}
    del limits[:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = s.simulate(Mono(image_source_order=1, n_rays=500, duration=0.4, seed=3))
        del limits[:]
        found = s.simulate(Ambisonics(reference, late_envelope="directional", duration=0.3, n_jobs=3, **settings))
        assert limits == [2]
        del limits[:]
        default = s.simulate(Ambisonics(reference, late_envelope="directional", duration=0.3, **settings))
    assert limits == [None]
    for key, ir in found.items():
        assert np.array_equal(ir.ir, default[key].ir)
        assert ir.generation == default[key].generation


def test_a_small_job_counts_its_processes_as_before(monkeypatch, in_processes):
    """Its estimate is the 200 MB of a process: with half the memory free, as many as fit in that half."""
    sizes, fitting = [], processes._fitting
    monkeypatch.setattr(processes, "_fitting", lambda *given: sizes.append(given) or fitting(*given))
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 2)
    run()
    histograms()
    monkeypatch.setattr(processes, "_fitting", fitting)
    assert len(sizes) == 2
    for job_bytes, result_bytes, held_bytes in sizes:
        assert 0 < result_bytes < held_bytes < processes._PROCESS_SPARE and 0 < job_bytes
        assert processes._process_memory(job_bytes, result_bytes) == processes._PROCESS_MEMORY
        # every quarter of a GiB up to 128 GiB, with those where the half is a whole number of processes
        for memory in range(2**28, 2**37 + 1, 2**28):
            monkeypatch.setattr(processes, "_physical_memory", lambda: memory)
            assert processes._fitting(job_bytes, result_bytes, held_bytes) == memory // 2 // processes._PROCESS_MEMORY


def test_a_process_counts_for_its_job_and_the_histograms_of_a_part():
    """Over the 32 MB the 200 MB have for them: the job twice, the histograms four times."""
    mb = 2**20
    assert processes._process_memory(mb, 7 * mb) == 200 * mb
    assert processes._process_memory(15 * mb, 0) == 200 * mb
    assert processes._process_memory(59 * mb, 0) == (200 + 2 * 59 - 32) * mb
    # 16 receivers that sort 12 s by 96 directions, measured at 808 MB a process
    assert processes._process_memory(mb, 160 * mb) == (200 + 2 + 4 * 160 - 32) * mb


@pytest.mark.parametrize(
    "memory, available, held, fit",
    [
        (16 * 2**30, 16 * 2**30, 0, 10),
        (16 * 2**30, 16 * 2**30, 672 * 2**20, 9),
        (16 * 2**30, 3 * 2**30, 672 * 2**20, 3),
        (16 * 2**30, 2**29, 0, 0),
        (2**30, 2**30, 672 * 2**20, 0),
    ],
)
def test_as_many_processes_as_fit_beside_what_is_held_in_half_the_memory_or_in_what_is_available(monkeypatch, memory, available, held, fit):
    """810 MB a process: in 8 GiB ten, nine beside 640 MB of sums held over the 32 MB, three in 3 GiB available."""
    monkeypatch.setattr(processes, "_physical_memory", lambda: memory)
    monkeypatch.setattr(processes, "_available_memory", lambda: available)
    assert processes._fitting(2**20, 160 * 2**20, held) == fit


@pytest.mark.parametrize("available, processes_started", [(2**30, [5]), (2**28, [1]), (100 * 2**20, [])])
def test_the_processes_fit_in_the_memory_that_is_available(monkeypatch, alone_then_in_processes, started, available, processes_started):
    """With 16 cores and 64 GiB, of which little is free; where not one fits, the run does it all itself."""
    alone = alone_then_in_processes
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(processes, "_physical_memory", lambda: 64 * 2**30)
    monkeypatch.setattr(processes, "_available_memory", lambda: available)
    assert_same(run(), alone)
    assert started == processes_started


def test_a_run_with_large_histograms_starts_fewer_processes_and_is_the_same(monkeypatch, alone_then_in_processes, started):
    """As if a part's histograms were 150 MB: with 16 cores and 8 GiB, 15 processes of 200 MB would start; of the
    estimate, about 770 MB each beside the three sources' sums, four."""
    alone = alone_then_in_processes
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(processes, "_physical_memory", lambda: 8 * 2**30)
    monkeypatch.setattr(raytracing, "_histogram_bytes", lambda part, bins=0: 150 * 2**20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert_same(run(), alone)
    assert started == [4]


def test_the_histograms_of_a_part_are_counted_at_the_length_of_the_longest_trace():
    part = [[np.zeros((9, 2500), dtype=np.float32)], [np.zeros((9, 76), dtype=np.float32), np.zeros((9, 152), dtype=np.float32)]]
    assert raytracing._histogram_bytes(part) == 9 * (2500 + 76 + 152) * 4
    # 12 s in bins of 4 ms
    assert raytracing._histogram_bytes(part, 3000) == 9 * 3000 * 3 * 4


@pytest.mark.parametrize("duration, longest", [(None, raytracing.MAX_DURATION), (0.4, None)])
def test_mono_counts_its_processes_for_the_run_it_may_lengthen_to(monkeypatch, duration, longest):
    import compas_acoustics.simulation_methods.pra as module

    asked, traced = [], module.ray_traced_run
    monkeypatch.setattr(module, "ray_traced_run", lambda *args, **kwargs: asked.append(kwargs["longest"]) or traced(*args, **kwargs))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mono_scene().simulate(Mono(image_source_order=1, n_rays=500, duration=duration))
    assert asked and set(asked) == {longest}


def test_a_run_tells_its_pool_the_histograms_of_the_longest_trace(monkeypatch, alone_then_in_processes):
    """Its directional lines, 0.4 s long, counted at 12 s; the run is the same."""
    alone = alone_then_in_processes
    told, expect = [], processes.Pool.expect
    monkeypatch.setattr(processes.Pool, "expect", lambda pool, *sizes: told.append(sizes) or expect(pool, *sizes))
    monkeypatch.setattr(processes.os, "cpu_count", lambda: 2)
    assert_same(run(), alone)
    assert_same(run(longest=12.0), alone)
    (result_bytes, held_bytes), (longest_result_bytes, longest_held_bytes) = told
    # two omnidirectional lines of 2500 bins and six shorter directional ones, of nine bands of 4-byte floats; the
    # sums of the three sources are of 8-byte floats
    assert 9 * 2 * 2500 * 4 < result_bytes < 9 * 8 * 2500 * 4 and held_bytes == 3 * 2 * result_bytes
    assert longest_result_bytes == 9 * 8 * 3000 * 4 and longest_held_bytes == 3 * 2 * longest_result_bytes


def test_the_available_memory_is_read(monkeypatch):
    monkeypatch.undo()
    assert 0 < processes._available_memory() <= processes._physical_memory()


def test_on_linux_the_available_memory_is_that_of_proc_meminfo_and_the_machines_where_it_is_not_read(monkeypatch):
    monkeypatch.undo()
    read = processes._available_memory
    monkeypatch.setattr(processes.os, "name", "posix")
    monkeypatch.setattr(processes, "_physical_memory", lambda: 2**33)
    monkeypatch.setattr(processes, "open", lambda path: io.StringIO("MemTotal:       16000000 kB\nMemFree:          100000 kB\nMemAvailable:    2048000 kB\n"), raising=False)
    assert read() == 2048000 * 1024
    # as on macOS, which has no such file
    monkeypatch.setattr(processes, "open", lambda path: open("/no/such/file"), raising=False)
    assert read() == 2**33
    monkeypatch.setattr(processes, "open", lambda path: io.StringIO("MemTotal:       16000000 kB\n"), raising=False)
    assert read() == 2**33
