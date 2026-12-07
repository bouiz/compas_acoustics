"""Runs the processes of a :class:`compas_acoustics.room.processes.Pool`: ``python _supervisor.py <folder> <n>
<command>`` starts ``<command> <folder> <i>`` for every ``i < n``.

Exits with 0 once all of them did, and with 1, the others killed, once one failed. When its standard input closes, as
it does however the process that started it ends, it kills them and removes the folder. A process that searches or
traces cannot watch for that itself: pyroomacoustics holds the interpreter's lock. Only the standard library, so that it
starts at once.
"""

import os
import shutil
import subprocess
import sys
import threading


def main(folder, n, *command):
    closed = threading.Event()

    def wait_for_the_end():
        # not sys.stdin: a thread waiting in it at exit is a fatal error
        os.read(0, 1)
        closed.set()

    threading.Thread(target=wait_for_the_end, daemon=True).start()
    options = {"creationflags": 0x08000000} if os.name == "nt" else {}  # CREATE_NO_WINDOW
    processes = []
    try:
        for i in range(int(n)):
            processes.append(subprocess.Popen([*command, folder, str(i)], stdin=subprocess.DEVNULL, **options))
        while not closed.wait(0.02):
            codes = [process.poll() for process in processes]
            if any(codes):
                return 1
            if None not in codes:
                return 0
        return 1
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
        if closed.is_set():
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
