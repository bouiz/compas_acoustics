"""The finer counts of :func:`compas_acoustics.worker.jobs.detail`: only for ``reporting(callback, detail=True)``, never
recorded by the worker's job, counted in items that only grow to their total wherever the work runs, and with the
responses and the coarse stages unchanged."""

import time
import warnings

import numpy as np
import pytest

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.progress import Cancelled
from compas_acoustics.progress import reporting
from compas_acoustics.room import processes
from compas_acoustics.room import raytracing
from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.pra import source_to_pra
from compas_acoustics.room.raytracing import PARTS
from compas_acoustics.room.raytracing import ray_traced_run
from compas_acoustics.simulation_methods import Mono
from compas_acoustics.worker import jobs
from compas_acoustics.worker.service import process_is_alive

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
MICS = np.array([[5.5, 2.4, 1.2], [6.0, 2.8, 1.5]]).T
DIRECTIONS = [np.eye(3), -np.eye(3)]
N_SOURCES = 3


def scene():
    s = Scene("detail")
    s.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    s.add_source(Source("a", 1.5, 2.5, 1.5))
    s.add_source(Source("b", 2.5, 4.6, 1.6))
    s.add_source(Source("cardioid", 2.0, 4.4, 1.2, directivity="cardioid", direction=[1, -0.3, 0]))
    s.add_receiver(Receiver("listener", 5.5, 2.4, 1.2))
    s.add_receiver(Receiver("other", 6.0, 2.8, 1.5))
    return s


def run(**kwargs):
    s = scene()
    return ray_traced_run(
        RoomGeometry.from_scene(s), [source_to_pra(x) for x in s.sources], MICS, FS, max_order=2, duration=0.3, n_rays=2000, seed=3, directions=DIRECTIONS, **kwargs
    )


def assert_same(found, expected):
    for m in range(2):
        for s in range(N_SOURCES):
            assert np.array_equal(found.responses[m][s], expected.responses[m][s])
            assert np.array_equal(found.histograms[m][s].energy, expected.histograms[m][s].energy)


def assert_counted(reports, stage, of):
    """The counts of ``stage`` grow by items, stay below ``of`` while work remains and end at ``of``."""
    counts = [(done, total) for name, done, total in reports if name == stage]
    assert counts, f"no {stage!r} report"
    assert all(total == of for _, total in counts)
    done = [d for d, _ in counts]
    assert all(0 < a < b for a, b in zip(done, done[1:])), done
    assert done[-1] == of and all(d < of for d in done[:-1])


def spied(monkeypatch):
    """Every report of :func:`jobs.progress` and of :func:`jobs.detail`, ``(kind, report)`` in the order they are made,
    whoever listens."""
    made = []
    progress, detail = jobs.progress, jobs.detail
    monkeypatch.setattr(jobs, "progress", lambda stage, done=None, of=None: made.append(("coarse", (stage, done, of))) or progress(stage, done, of))
    monkeypatch.setattr(jobs, "detail", lambda stage, done, of: made.append(("fine", (stage, done, of))) or detail(stage, done, of))
    return made


def coarse_with_and_without_detail(monkeypatch, simulate):
    """The coarse reports of ``simulate()`` without a callback and with a detail callback, which gets every report as
    it is made; the job records the coarse ones alone."""
    made = spied(monkeypatch)
    simulate()
    without = [report for kind, report in made if kind == "coarse"]
    made.clear()
    got = []
    jobs.start("detailed")
    try:
        with reporting(lambda *report: got.append((report, jobs.status("detailed"))), detail=True):
            simulate()
    finally:
        jobs.finish("detailed")
    assert [report for report, _ in got] == [report for _, report in made]
    last = None
    for (kind, report), (_, status) in zip(made, got):
        last = report if kind == "coarse" else last
        assert (status["stage"], status["done"], status["of"]) == last
    assert any(kind == "fine" for kind, _ in made)
    return without, [report for kind, report in made if kind == "coarse"], [report for kind, report in made if kind == "fine"]


@pytest.fixture
def here(monkeypatch):
    """Everything traced and searched in this process."""
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9)


@pytest.fixture
def in_processes(monkeypatch):
    """What is left after the first part goes to processes however short it is."""
    if not processes.can_start():
        pytest.skip("no processes can start here")
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)


def test_detail_reaches_only_a_callback_that_asks_for_it():
    plain, detailed = [], []
    with reporting(lambda *report: plain.append(report)):
        jobs.detail("ray tracing", 1, 8)
        with reporting(lambda *report: detailed.append(report), detail=True):
            jobs.detail("ray tracing", 2, 8)
            jobs.progress("simulating")
            with reporting(lambda *report: plain.append(report)):
                jobs.detail("ray tracing", 3, 8)
            jobs.detail("ray tracing", 4, 8)
    jobs.detail("ray tracing", 5, 8)
    assert plain == []
    assert detailed == [("ray tracing", 2, 8), ("simulating", None, None), ("ray tracing", 4, 8)]


def test_a_block_with_no_callback_silences_the_outer_one():
    reports = []
    with reporting(lambda *report: reports.append(report), detail=True):
        with reporting(None, detail=True):
            jobs.progress("simulating")
            jobs.detail("ray tracing", 1, 8)
        jobs.detail("ray tracing", 2, 8)
    assert reports == [("ray tracing", 2, 8)]


def test_detail_is_not_recorded_by_the_job_nor_checks_for_a_cancel():
    reports = []
    jobs.start("detailed")
    try:
        with reporting(lambda *report: reports.append(report), detail=True):
            jobs.progress("simulating", 0, 2)
            jobs.cancel("detailed")
            jobs.detail("ray tracing", 1, 8)
            assert jobs.status("detailed") == {"stage": "simulating", "done": 0, "of": 2, "cancelled": True}
            with pytest.raises(Cancelled):
                jobs.progress("simulating", 1, 2)
    finally:
        jobs.finish("detailed")
    assert reports == [("simulating", 0, 2), ("ray tracing", 1, 8), ("simulating", 1, 2)]


def test_the_rays_and_searches_are_counted_here(here):
    reports = []
    with reporting(lambda *report: reports.append(report), detail=True):
        run()
    assert_counted(reports, "ray tracing", N_SOURCES * PARTS)
    assert_counted(reports, "image sources", N_SOURCES)


def test_the_rays_and_searches_are_counted_in_processes(in_processes):
    reports = []
    with reporting(lambda *report: reports.append(report), detail=True):
        run()
    assert_counted(reports, "ray tracing", N_SOURCES * PARTS)
    assert_counted(reports, "image sources", N_SOURCES)


def test_a_pool_that_runs_counts_every_part_from_0(in_processes):
    """The second run of a pool traces no part here first; it searches nothing, as a longer run of Mono."""
    with processes.Pool() as pool:
        first = run(pool=pool)
        assert pool.started
        reports = []
        with reporting(lambda *report: reports.append(report), detail=True):
            run(pool=pool, searched=first.room)
    assert_counted(reports, "ray tracing", N_SOURCES * PARTS)
    assert [r for r in reports if r[0] == "image sources"] == []


def test_where_the_processes_fail_the_counts_go_on_from_where_they_stood(monkeypatch, in_processes):
    monkeypatch.setattr(processes, "_WORK", "raise SystemExit('no such module')")
    reports = []
    with pytest.warns(UserWarning, match="no such module"), reporting(lambda *report: reports.append(report), detail=True):
        run()
    assert_counted(reports, "ray tracing", N_SOURCES * PARTS)
    assert_counted(reports, "image sources", N_SOURCES)


@pytest.mark.parametrize("where", ["here", "in processes"])
def test_the_responses_do_not_depend_on_the_callback(monkeypatch, where):
    if where == "in processes" and not processes.can_start():
        pytest.skip("no processes can start here")
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", 1e9 if where == "here" else -1.0)
    alone = run()
    with reporting(lambda *report: None, detail=True):
        assert_same(run(), alone)


def test_the_coarse_stages_do_not_depend_on_the_callback(monkeypatch, in_processes):
    without, coarse, fine = coarse_with_and_without_detail(monkeypatch, lambda: scene().simulate(Mono(image_source_order=2, n_rays=2000, duration=0.3, seed=3)))
    assert coarse == without
    assert_counted(fine, "ray tracing", N_SOURCES * PARTS)


# Each process of the pool says which it is, in a file of its own beside the pool's folder, and then works as usual
SAYS_WHICH = (
    "import os, sys; pid = os.path.join(sys.argv[1], '..', 'pid' + sys.argv[2]); open(pid + '.part', 'w').write(str(os.getpid())); os.replace(pid + '.part', pid)\n"
) + processes._WORK


def gone(pid, seconds=5.0):
    end = time.monotonic() + seconds
    while process_is_alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not process_is_alive(pid)


def test_a_detail_callback_that_raises_stops_the_processes(monkeypatch, tmp_path, in_processes):
    monkeypatch.setattr(processes, "_WORK", SAYS_WHICH)
    monkeypatch.setattr(processes.tempfile, "tempdir", str(tmp_path))
    supervisors, start = [], processes.Pool._start
    monkeypatch.setattr(processes.Pool, "_start", lambda pool, n: start(pool, n) or supervisors.append(pool._supervisor))
    results, stopped = processes._Work.results, []
    monkeypatch.setattr(processes._Work, "results", lambda work, on_done=None: stopped.append(work) or results(work, on_done=on_done))

    def stop_once_a_process_traced(stage, done, of):
        # the first part is traced here: a count above 1 comes from a process
        if stage == "ray tracing" and done > 1:
            raise Cancelled()

    # a wait that did not stop would warn as its processes are killed and run it all here
    with pytest.raises(Cancelled), warnings.catch_warnings(), reporting(stop_once_a_process_traced, detail=True):
        warnings.simplefilter("error", UserWarning)
        run()
    assert stopped
    (supervisor,) = supervisors
    assert supervisor.poll() is not None
    pids = [int(file.read_text()) for file in tmp_path.glob("pid*") if not file.suffix]
    assert pids and all(gone(pid) for pid in pids)
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith("pid")] == []


def test_a_retrace_counts_the_rays_again_from_0(monkeypatch, here):
    """Mono traces again, longer, where its response ends before 2/3 of its decay: a second count of the rays."""
    from compas_acoustics.simulation_methods import pra

    monkeypatch.setattr(pra.Mono, "_length_and_rt", lambda self, rirs, fs: (0.1, 1.0) if len(runs) < 2 else (1.0, 1.0))
    runs, traced = [], pra.ray_traced_run
    monkeypatch.setattr(pra, "ray_traced_run", lambda *args, **kwargs: runs.append(kwargs["duration"]) or traced(*args, **kwargs))
    s = scene()
    reports = []
    with reporting(lambda *report: reports.append(report), detail=True):
        s.simulate(Mono(image_source_order=1, n_rays=500, seed=3))
    assert len(runs) == 2
    rays = [done for stage, done, _ in reports if stage == "ray tracing"]
    total = len(s.sources) * PARTS
    assert rays == list(range(1, total + 1)) * 2
    # the longer run takes the search of the first
    assert [done for stage, done, _ in reports if stage == "image sources"] == list(range(1, len(s.sources) + 1))


def test_the_steps_of_the_pairs_are_counted_for_the_pair_furthest_behind(monkeypatch):
    from compas_acoustics.simulation_methods.hybrid import _Steps

    reports = []
    steps = _Steps(("a", "b", "c"), 2)
    with reporting(lambda *report: reports.append(report), detail=True):
        for posted in [[(0, "a"), (1, "a")], [(0, "b")], [(0, "c"), (0, None)], [(1, "b")], [(1, None)]]:
            for pair, name in posted:
                steps.post(pair, name)
            steps.report()
    assert reports == [("simulating: a", 1, 2), ("simulating: a", 2, 2), ("simulating: b", 1, 2), ("simulating: b", 2, 2), ("simulating: c", 2, 2)]


def hybrid_scene():
    s = Scene("hybrid")
    s.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    s.add_source(Source("src", 1.5, 1.5, 1.6))
    s.add_receiver(Receiver("rec", 5, 3, 1.5))
    s.add_receiver(Receiver("other", 4, 2, 1.2))
    s.add_receiver(Receiver("third", 3, 3.5, 1.4))
    return s


def ambisonics():
    from compas_acoustics.simulation_methods import Ambisonics

    return Ambisonics(tail="eyring", late_envelope=False, image_source_order=2, seed=1)


def test_prepare_announces_its_steps_and_returns_the_same_lines():
    pytest.importorskip("pyFDN")
    from compas_acoustics.hybrid import synthesis

    method, s = ambisonics(), hybrid_scene()
    cores, prepare = [], synthesis.prepare
    import compas_acoustics.simulation_methods.hybrid as module

    def recorded(*args, **kwargs):
        steps = []
        kwargs["on_step"] = steps.append
        with_steps = prepare(*args, **kwargs)
        del kwargs["on_step"]
        cores.append((steps, with_steps, prepare(*args, **kwargs)))
        return with_steps

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "prepare", recorded)
        s.simulate(method)
    assert len(cores) == 3
    for steps, with_steps, without in cores:
        assert steps == ["early reflections", "late reverberation"]
        assert np.array_equal(with_steps.lines, without.lines)


def test_the_hybrid_reports_the_steps_of_its_pairs_and_its_stages_and_responses_stay(monkeypatch):
    pytest.importorskip("pyFDN")
    alone = hybrid_scene().simulate(ambisonics())
    responses = []
    without, coarse, fine = coarse_with_and_without_detail(monkeypatch, lambda: responses.append(hybrid_scene().simulate(ambisonics())))
    assert coarse == without
    assert [stage for stage in dict.fromkeys(stage for stage, _, _ in coarse)] == ["references", "image sources", "simulating"]
    for step in ("early reflections", "late reverberation", "ambisonic rendering"):
        assert_counted(fine, f"simulating: {step}", 3)
    steps = [stage for stage, _, _ in fine if stage.startswith("simulating: ")]
    assert list(dict.fromkeys(steps)) == ["simulating: early reflections", "simulating: late reverberation", "simulating: ambisonic rendering"]
    # each scene names its pairs anew: the responses are compared in the pairs' order
    for found in responses:
        assert len(found) == len(alone)
        for ir, expected in zip(found.values(), alone.values()):
            assert np.array_equal(ir.ir, expected.ir)


def test_a_detail_callback_that_raises_stops_the_hybrid():
    pytest.importorskip("pyFDN")

    def stop_at_a_step(stage, done, of):
        if stage.startswith("simulating: "):
            raise Cancelled()

    with pytest.raises(Cancelled), reporting(stop_at_a_step, detail=True):
        hybrid_scene().simulate(ambisonics())
