"""Processes that take tasks of a simulation: image source searches and parts of the ray trace.

pyroomacoustics' search and ray tracer run on one core each and hold the interpreter's lock, so only processes run them
at once. What a task is, and what its result, is :func:`compas_acoustics.room.raytracing._task`'s to say: here the
tasks of a job are a list, and each process takes those no other took yet, as the process that gave them may too.
"""

from __future__ import annotations

import numbers
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Optional

__all__ = ["Pool", "can_start"]

_SUPERVISOR = str(Path(__file__).with_name("_supervisor.py"))
# What each process runs: not the caller's script, which may have no main guard. It imports from where this one does.
_WORK = (
    "import os, pickle, sys\n"
    "with open(os.path.join(sys.argv[1], 'path'), 'rb') as file: sys.path[:] = pickle.load(file)\n"
    "from compas_acoustics.room.processes import _work\n"
    "_work(sys.argv[1])"
)
_FAILED = "The image source search or ray trace in processes of its own failed ({}): it runs in this one, which is slower."
# about what a process holds, mostly Python and the libraries it imports: the package's choice
_PROCESS_MEMORY = 200 * 2**20
# What of _PROCESS_MEMORY is for the job and the histograms of a part: a process whose job and histograms are small
# was measured at 166 to 170 MB, so below this they add nothing to the estimate (:func:`_process_memory`)
_PROCESS_SPARE = 32 * 2**20
# A process holds its job about twice, as it is read and as it is used, and the histograms of the part it traces
# about four times: the tracer's own, their copy, and the copy written for this process. Fitted to measured peaks.
_JOB_COPIES = 2
_RESULT_COPIES = 4


def can_start() -> bool:
    """Whether processes can be started and run beside this one: not on one core, nor where ``sys.executable`` is a
    program that embeds Python, which must not be started again."""
    python = Path(sys.executable or "")
    return (os.cpu_count() or 1) > 1 and python.name.lower().startswith("python") and python.is_file()


def _windows_memory():
    """The machine's memory status, with ``total`` and ``available`` in bytes."""
    import ctypes

    # MEMORYSTATUSEX of the Windows API
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")
        ]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status


def _physical_memory() -> int:
    """The machine's memory in bytes."""
    if os.name != "nt":
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return _windows_memory().total


def _available_memory() -> int:
    """The memory new processes can take without swapping, in bytes: ``ullAvailPhys`` on Windows, ``MemAvailable`` of
    ``/proc/meminfo`` on Linux. Where neither is read, as on macOS, the machine's memory: the processes are then
    counted for half of it alone, as they were before."""
    if os.name == "nt":
        return _windows_memory().available
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return _physical_memory()


def _process_memory(job_bytes: int, result_bytes: int) -> int:
    """About what a process of a pool holds at its peak, in bytes, for a pickled job of ``job_bytes`` whose largest
    result, the histograms of one part of the ray trace, is ``result_bytes``: ``_PROCESS_MEMORY``, and what the job and
    the histograms take over the ``_PROCESS_SPARE`` it has for them. A job of few rays and microphones is
    ``_PROCESS_MEMORY``; many microphones that sort a long trace by direction are several times that."""
    return _PROCESS_MEMORY + max(0, _JOB_COPIES * job_bytes + _RESULT_COPIES * result_bytes - _PROCESS_SPARE)


def _fitting(job_bytes: int, result_bytes: int, held_bytes: int) -> int:
    """How many processes of :func:`_process_memory` each fit in half the machine's memory, or in what is available
    of it if that is less, once this process has ``held_bytes`` more to hold, which count over ``_PROCESS_SPARE``."""
    memory = min(_physical_memory() // 2, _available_memory()) - max(0, held_bytes - _PROCESS_SPARE)
    return max(0, int(memory // _process_memory(job_bytes, result_bytes)))


def _max_processes(n_jobs: Optional[int]) -> Optional[int]:
    """The processes a run of ``n_jobs`` may start beside the one that runs it, for :class:`Pool`: one fewer, the
    process that runs it being one of them, as it is one of the cores in the pool's own count. None, no limit of the
    caller's, is None."""
    if n_jobs is None:
        return None
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, numbers.Integral) or n_jobs < 1:
        raise ValueError(f"n_jobs must be None or an int of 1 or more, not {n_jobs!r}")
    return int(n_jobs) - 1


class Pool:
    """The processes of one simulation, to be closed after it, as a ``with`` block does.

    They start with the first tasks they are given, a process per task up to one fewer than the cores and to as many
    as fit in half the machine's memory or in what is available of it (:func:`_process_memory` each: 200 MB, more
    for a large job), which takes seconds, and then take the tasks of every later job. They do not
    outlive the pool, nor this process, however it ends; a cancelled job stops them. Once they failed, with a warning,
    or where they cannot start, the pool gives no work.

    ``max_processes`` is the most it starts, whatever the cores and the memory allow: None for no limit of the
    caller's, 0 for a pool that starts none and gives no work.
    """

    def __init__(self, max_processes: Optional[int] = None):
        if max_processes is not None and (isinstance(max_processes, bool) or not isinstance(max_processes, numbers.Integral) or max_processes < 0):
            raise ValueError(f"max_processes must be None or a non-negative int, not {max_processes!r}")
        self._max_processes = max_processes
        self._supervisor = None
        self._folder = None
        self._jobs = 0
        self._result_bytes = self._held_bytes = 0
        self._usable = True

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    @property
    def started(self) -> bool:
        """Whether the processes run: tasks then cost no start."""
        return self._usable and self._supervisor is not None

    def expect(self, result_bytes: int, held_bytes: int) -> None:
        """Tells a pool that has not started what its processes are counted for (:func:`_fitting`): ``result_bytes``,
        the size of the largest result a task gives, and ``held_bytes``, what this process holds of the results
        while they run. Without it both are 0, and a process counts for ``_PROCESS_MEMORY`` and its job."""
        self._result_bytes, self._held_bytes = int(result_bytes), int(held_bytes)

    def work(self, job: dict, tasks: list):
        """Gives the processes ``tasks`` of ``job``, which they take in that order, and returns the work
        (:meth:`_Work.claim`, :meth:`_Work.results`), or None where they do not run."""
        if not self._usable or not tasks or self._max_processes == 0 or not can_start():
            return None
        try:
            data = pickle.dumps(dict(job, module=__file__, tasks=tasks))
            if self._supervisor is None:
                processes = min(len(tasks), (os.cpu_count() or 1) - 1, _fitting(len(data), self._result_bytes, self._held_bytes))
                if self._max_processes is not None:
                    processes = min(processes, self._max_processes)
                if processes < 1:
                    return None
                self._start(processes)
            folder = os.path.join(self._folder, f"job{self._jobs}")
            # the job is there whole once its folder is
            os.mkdir(folder + ".part")
            with open(os.path.join(folder + ".part", "job"), "wb") as file:
                file.write(data)
            os.rename(folder + ".part", folder)
            self._jobs += 1
        except Exception as error:
            self._fail(error)
            return None
        return _Work(self, folder, len(tasks))

    def close(self) -> None:
        self._usable = False
        if self._supervisor is not None:
            # closing its input makes it kill the processes
            self._supervisor.stdin.close()
            self._supervisor.wait()
            self._supervisor = None
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None

    def _start(self, processes: int) -> None:
        self._folder = tempfile.mkdtemp(prefix="compas_acoustics_processes_")
        with open(os.path.join(self._folder, "path"), "wb") as file:
            pickle.dump(sys.path, file)
        with open(os.path.join(self._folder, "log"), "wb") as log:
            self._supervisor = subprocess.Popen(
                [sys.executable, "-I", "-S", _SUPERVISOR, self._folder, str(processes), sys.executable, "-c", _WORK],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                **({"creationflags": 0x08000000} if os.name == "nt" else {}),  # CREATE_NO_WINDOW
            )

    def _fail(self, error) -> None:
        self.close()
        warnings.warn(_FAILED.format(error), UserWarning, stacklevel=6)


class _Work:
    """The tasks of one job in a :class:`Pool`."""

    def __init__(self, pool: Pool, folder: str, n_tasks: int):
        self._pool = pool
        self._folder = folder
        self._n_tasks = n_tasks
        self._here = set()

    def claim(self, index: int) -> bool:
        """Whether task ``index`` is this process's to do: no other process took it, and none will."""
        if _claimed(self._folder, index):
            self._here.add(index)
            return True
        return False

    def results(self):
        """Waits for the processes and returns an iterator of the results in the order of the tasks, None for those
        claimed here; or None, with a warning, if the processes failed. A cancelled job stops the wait."""
        from compas_acoustics.worker import jobs

        supervisor, top = self._pool._supervisor, self._pool._folder
        waited = [os.path.join(self._folder, f"result{i}") for i in range(self._n_tasks) if i not in self._here]
        while True:
            jobs.check()
            waited = [path for path in waited if not os.path.exists(path)]
            if not waited:
                return self._loaded()
            if supervisor.poll() is not None:
                log = [line for line in Path(top, "log").read_text(errors="replace").splitlines() if line.strip()]
                # the error's own line: a process killed as it failed too may leave half a traceback after it
                errors = [line for line in log if not line[0].isspace() and not line.startswith("Traceback")]
                self._pool._fail((errors or log or [f"exit code {supervisor.returncode}"])[-1])
                return None
            time.sleep(0.02)

    def _loaded(self):
        # one at a time: the parts of a long trace in many directions are large
        for i in range(self._n_tasks):
            if i in self._here:
                yield None
                continue
            path = os.path.join(self._folder, f"result{i}")
            with open(path, "rb") as file:
                result = pickle.load(file)
            os.remove(path)
            yield result


def _claimed(folder: str, index: int) -> bool:
    try:
        os.close(os.open(os.path.join(folder, f"claim{index}"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True


def _work(folder: str) -> None:
    """One process: for every job of the pool in ``folder``, as it comes, does the tasks no other process took first.
    It ends when it is killed."""
    from compas_acoustics.room.raytracing import _task

    number = 0
    while True:
        job_folder = os.path.join(folder, f"job{number}")
        while not os.path.isdir(job_folder):
            time.sleep(0.01)
        with open(os.path.join(job_folder, "job"), "rb") as file:
            job = pickle.load(file)
        if job["module"] != __file__:
            raise RuntimeError(f"it would use another copy of compas_acoustics, {__file__}")
        kept = {}
        for i, task in enumerate(job["tasks"]):
            if not _claimed(job_folder, i):
                continue
            result = _task(job, task, kept)
            # written whole before it is seen
            with open(os.path.join(job_folder, f"result{i}.part"), "wb") as file:
                pickle.dump(result, file)
            os.replace(os.path.join(job_folder, f"result{i}.part"), os.path.join(job_folder, f"result{i}"))
        number += 1
