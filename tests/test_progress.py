"""A caller's own progress callback (:func:`compas_acoustics.progress.reporting`): the reports the worker's job records,
per thread, nested, and a way to stop a run, in processes too, with none left behind."""

import threading
import time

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
from compas_acoustics.simulation_methods import Mono
from compas_acoustics.worker import jobs
from compas_acoustics.worker.service import process_is_alive

WALL = AcousticMaterial("wall", 0.2, 0.1)


def scene(receivers=2):
    s = Scene("progress")
    s.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    s.add_source(Source("talker", 1.5, 2.5, 1.5))
    for i in range(receivers):
        s.add_receiver(Receiver(f"listener{i}", 5.5, 1.5 + i, 1.2))
    return s


def image_sources():
    return Mono(image_source_order=1, ray_tracing=False)


def test_the_callback_gets_every_report_the_job_records():
    reports, recorded = [], []

    def callback(stage, done, of):
        reports.append((stage, done, of))
        status = jobs.status("followed")
        recorded.append((status["stage"], status["done"], status["of"]))

    jobs.start("followed")
    try:
        with reporting(callback):
            scene().simulate(image_sources())
    finally:
        jobs.finish("followed")
    assert reports == recorded == [("simulating", None, None), ("simulating", 0, 2), ("simulating", 1, 2)]


def test_without_a_job_the_callback_gets_the_same_reports():
    reports = []
    with reporting(lambda *report: reports.append(report)):
        scene().simulate(image_sources())
    assert reports == [("simulating", None, None), ("simulating", 0, 2), ("simulating", 1, 2)]


def test_outside_the_block_nothing_is_called():
    reports = []
    with reporting(lambda *report: reports.append(report)):
        pass
    jobs.progress("simulating", 0, 1)
    scene().simulate(image_sources())
    assert reports == []


def test_blocks_nest_and_restore_the_outer_callback():
    outer, inner = [], []
    with reporting(lambda *report: outer.append(report)):
        jobs.progress("a")
        with reporting(lambda *report: inner.append(report)):
            jobs.progress("b", 1, 2)
        jobs.progress("c")
        with pytest.raises(RuntimeError), reporting(lambda *report: inner.append(report)):
            raise RuntimeError("left by an error")
        jobs.progress("d")
    jobs.progress("e")
    assert outer == [("a", None, None), ("c", None, None), ("d", None, None)]
    assert inner == [("b", 1, 2)]


def test_reports_of_another_thread_do_not_reach_the_callback():
    reports = []
    with reporting(lambda *report: reports.append(report)):
        other = threading.Thread(target=jobs.progress, args=("elsewhere",))
        other.start()
        other.join()
        jobs.progress("here")
    assert reports == [("here", None, None)]


def test_a_cancelled_job_still_stops_after_the_callback():
    reports = []
    jobs.start("cancelled")
    try:
        jobs.cancel("cancelled")
        with pytest.raises(Cancelled), reporting(lambda *report: reports.append(report)):
            jobs.progress("simulating")
    finally:
        jobs.finish("cancelled")
    assert reports == [("simulating", None, None)]


def test_a_callback_that_raises_cancelled_stops_the_run():
    reports = []

    def stop_at_the_first_pair(stage, done, of):
        reports.append((stage, done, of))
        if done is not None:
            raise Cancelled()

    with pytest.raises(Cancelled), reporting(stop_at_the_first_pair):
        scene().simulate(image_sources())
    assert reports == [("simulating", None, None), ("simulating", 0, 2)]


# Each process of the pool says which it is, in a file of its own beside the pool's folder, and then works as usual
SAYS_WHICH = (
    "import os, sys; pid = os.path.join(sys.argv[1], '..', 'pid' + sys.argv[2]); open(pid + '.part', 'w').write(str(os.getpid())); os.replace(pid + '.part', pid)\n"
) + processes._WORK


def gone(pid, seconds=5.0):
    end = time.monotonic() + seconds
    while process_is_alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not process_is_alive(pid)


def test_a_callback_that_raises_stops_a_run_in_processes_and_leaves_none(monkeypatch, tmp_path):
    """The responses are reported inside the pool's block: the processes are running when the callback raises."""
    if not processes.can_start():
        pytest.skip("no processes can start here")
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    monkeypatch.setattr(processes, "_WORK", SAYS_WHICH)
    monkeypatch.setattr(processes.tempfile, "tempdir", str(tmp_path))
    supervisors, start = [], processes.Pool._start
    monkeypatch.setattr(processes.Pool, "_start", lambda pool, n: start(pool, n) or supervisors.append(pool._supervisor))

    def stop_at_the_first_pair(stage, done, of):
        if done is not None:
            raise Cancelled()

    with pytest.raises(Cancelled), reporting(stop_at_the_first_pair):
        scene().simulate(Mono(image_source_order=1, n_rays=2000, duration=0.3, seed=1))
    (supervisor,) = supervisors
    assert supervisor.poll() is not None
    pids = [int(file.read_text()) for file in tmp_path.glob("pid*") if not file.suffix]
    assert pids and all(gone(pid) for pid in pids)
    # the pool's folder is removed: only the files the processes wrote beside it are left
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith("pid")] == []
