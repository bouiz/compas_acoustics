"""Progress and cancellation of the worker's calls.

A call that comes with a call id runs as a job of its request thread. Long computations report their stages with
:func:`progress`, which also stops them, with :class:`Cancelled`, once a client cancelled the call. Outside a job
(a script, a test, the Python client's own process) both are no-ops, so the methods report unconditionally.
A stage that is running when the call is cancelled finishes, unless it asks in between (:func:`check`); the next
report raises.

Any caller, with or without a job, can also follow its own thread's reports and stop its work in between with
:func:`reporting` (public as :func:`compas_acoustics.progress.reporting`). Such a caller may also ask for the finer
counts of :func:`detail`, which the job never records.
"""

import threading
from contextlib import contextmanager

__all__ = ["Cancelled", "start", "finish", "cancel", "progress", "detail", "check", "status", "reporting"]


class Cancelled(Exception):
    """The client cancelled the call."""


class _Job:
    def __init__(self, call_id):
        self.id = call_id
        self.stage = None
        self.done = None
        self.of = None
        self.cancelled = False


_LOCK = threading.Lock()
_JOBS = {}
_LOCAL = threading.local()


def start(call_id):
    """Run the rest of this thread's work as the job ``call_id``."""
    job = _Job(call_id)
    with _LOCK:
        _JOBS[call_id] = job
    _LOCAL.job = job
    return job


def finish(call_id):
    """Forget the job: its answer is sent."""
    with _LOCK:
        _JOBS.pop(call_id, None)
    if getattr(_LOCAL, "job", None) is not None and _LOCAL.job.id == call_id:
        _LOCAL.job = None


def cancel(call_id):
    """Ask the job ``call_id`` to stop at its next report; False if there is no such job."""
    with _LOCK:
        job = _JOBS.get(call_id)
        if job is None:
            return False
        job.cancelled = True
        return True


def check():
    """Raise :class:`Cancelled` if this thread's job was cancelled."""
    job = getattr(_LOCAL, "job", None)
    if job is not None and job.cancelled:
        raise Cancelled()


@contextmanager
def reporting(callback, detail=False):
    """Call ``callback(stage, done, of)`` on every :func:`progress` report of this thread while in the block.

    ``done`` and ``of`` are None for a stage without counts. The callback runs on the reporting thread, between two
    steps of the computation; what it raises, typically :class:`Cancelled`, propagates out of the computation, which
    is how a caller stops it. Blocks nest: an inner callback replaces the outer one until its block ends. Reports
    of other threads, and those of the processes a computation starts, do not reach it.

    With ``detail`` the callback also gets the finer reports of :func:`detail`, which always have counts: the parts
    of the rays traced and the sources searched (``"ray tracing"``, ``"image sources"``) and the steps of the
    hybrid's pairs (``"simulating: <step>"``).
    """
    previous = getattr(_LOCAL, "callback", None)
    _LOCAL.callback = None if callback is None else (callback, detail)
    try:
        yield
    finally:
        _LOCAL.callback = previous


def progress(stage, done=None, of=None):
    """Report that this thread's job is at ``stage`` (``done`` of ``of``), and stop it if it was cancelled.

    The report also goes to the callback of :func:`reporting`, after the job records it.
    """
    job = getattr(_LOCAL, "job", None)
    if job is not None:
        job.stage, job.done, job.of = stage, done, of
    callback = getattr(_LOCAL, "callback", None)
    if callback is not None:
        callback[0](stage, done, of)
    if job is not None:
        check()


def detail(stage, done, of):
    """Report that this thread's work is at ``done`` of the ``of`` items of ``stage``, a finer count within the stage
    of :func:`progress`.

    Only a callback of :func:`reporting` with ``detail`` gets it: the job does not record it, so a client of the
    worker sees the stages of :func:`progress` alone, and it does not check for a cancel. The counts of a stage only
    grow, and reach ``of`` once its work is done; a stage that starts again, as a ray trace run again longer does,
    counts again from 0.
    """
    callback = getattr(_LOCAL, "callback", None)
    if callback is not None and callback[1]:
        callback[0](stage, done, of)


def status(call_id):
    """The job's last report, ``{"stage", "done", "of", "cancelled"}``; None if there is no such job."""
    with _LOCK:
        job = _JOBS.get(call_id)
        if job is None:
            return None
        return {"stage": job.stage, "done": job.done, "of": job.of, "cancelled": job.cancelled}
