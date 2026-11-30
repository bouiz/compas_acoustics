"""The image source search of a room taken over by another, and run in processes of its own beside the ray trace.

pyroomacoustics' search and ray tracer run on one core each and hold the interpreter's lock, so only processes run them
at once. The search of one source depends on no other source and on no random number.
"""

from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyroomacoustics as pra

__all__ = ["searched_sources", "searching", "take_search"]

_SUPERVISOR = str(Path(__file__).with_name("_search_supervisor.py"))
# What each process runs: not the caller's script, which may have no main guard. It imports from where this one does.
_SEARCH = (
    "import os, pickle, sys\n"
    "with open(os.path.join(sys.argv[1], 'path'), 'rb') as file: sys.path[:] = pickle.load(file)\n"
    "from compas_acoustics.room.search import _search\n"
    "_search(sys.argv[1], int(sys.argv[2]))"
)
_FAILED = "The image source search in processes of its own failed ({}): it runs in this one, which is slower."


def searched_sources(room) -> list:
    """What pyroomacoustics' ``Room.image_source_model`` found, per source: ``(its attributes, its visibility)``."""
    names = ("images", "orders", "orders_xyz", "directions", "walls", "damping", "generators")
    return [({name: getattr(source, name) for name in names if hasattr(source, name)}, visible) for source, visible in zip(room.sources, room.visibility)]


def take_search(room, found) -> None:
    """Gives ``room`` the search ``found`` (:func:`searched_sources`) of the same room with the same sources and
    microphones, as ``Room.image_source_model`` leaves it: its results and the state of the random generator.

    The search asks, for every source it finds an image of, whether each microphone is inside the room, a test
    that draws from the generator the tail's noise is drawn from later. The same questions are asked here, so that the
    noise is the one of a run that searches.
    """
    for source, (attributes, _) in zip(room.sources, found):
        for name, value in attributes.items():
            setattr(source, name, value)
        # the search gives the orders per axis only to a source it finds an image of
        if "orders_xyz" in attributes:
            for mic in room.mic_array.R.T:
                room.is_inside(mic)
    room.visibility = [visible for _, visible in found]
    room.simulator_state["ism_done"] = True


@contextmanager
def searching(geometry, positions, mic_positions, fs, max_order, processes, **options):
    """Searches the image sources of ``positions`` in ``processes`` processes while the block runs.

    Yields a function that waits for them and returns the search (:func:`searched_sources`), or None, with a warning,
    if they failed. Yields None where they cannot be started. ``options`` are those of ``RoomGeometry.to_pra``. The
    processes do not outlive the block, nor this process, however it ends; a cancelled job stops them.
    """
    # in a program that embeds Python this can be the program itself, which must not be started again
    python = Path(sys.executable or "")
    if not python.name.lower().startswith("python") or not python.is_file():
        yield None
        return
    folder, supervisor = None, None
    try:
        try:
            folder = tempfile.mkdtemp(prefix="compas_acoustics_search_")
            job = dict(module=__file__, geometry=geometry, positions=positions, mics=mic_positions, fs=fs, max_order=max_order, processes=processes, options=options)
            for name, value in (("path", sys.path), ("job", job)):
                with open(os.path.join(folder, name), "wb") as file:
                    pickle.dump(value, file)
            with open(os.path.join(folder, "log"), "wb") as log:
                supervisor = subprocess.Popen(
                    [str(python), "-I", "-S", _SUPERVISOR, folder, str(processes), str(python), "-c", _SEARCH],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **({"creationflags": 0x08000000} if os.name == "nt" else {}),  # CREATE_NO_WINDOW
                )
        except Exception as error:
            warnings.warn(_FAILED.format(error), UserWarning, stacklevel=4)
        yield None if supervisor is None else lambda: _found(supervisor, folder, len(positions), processes)
    finally:
        if supervisor is not None:
            # closing its input makes it kill the processes
            supervisor.stdin.close()
            supervisor.wait()
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def _found(supervisor, folder, n_sources, processes):
    from compas_acoustics.worker import jobs

    while True:
        jobs.check()
        try:
            supervisor.wait(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            pass
    try:
        if supervisor.returncode != 0:
            log = Path(folder, "log").read_text(errors="replace").strip().splitlines()
            raise RuntimeError(log[-1] if log else f"exit code {supervisor.returncode}")
        found = [None] * n_sources
        for i in range(processes):
            with open(os.path.join(folder, f"found{i}"), "rb") as file:
                found[i::processes] = pickle.load(file)
        return found
    except Exception as error:
        warnings.warn(_FAILED.format(error), UserWarning, stacklevel=4)
        return None


def _search(folder, index):
    """One process: searches every ``processes``-th source of the job in ``folder``, from the ``index``-th on."""
    with open(os.path.join(folder, "job"), "rb") as file:
        job = pickle.load(file)
    if job["module"] != __file__:
        raise RuntimeError(f"it would use another copy of compas_acoustics, {__file__}")
    room = job["geometry"].to_pra(job["fs"], job["max_order"], ray_tracing=True, **job["options"])
    for position in job["positions"][index :: job["processes"]]:
        room.add_soundsource(pra.SoundSource(np.asarray(position, dtype=float)))
    room.add_microphone_array(pra.MicrophoneArray(job["mics"], job["fs"]))
    room.image_source_model()
    with open(os.path.join(folder, f"found{index}"), "wb") as file:
        pickle.dump(searched_sources(room), file)
