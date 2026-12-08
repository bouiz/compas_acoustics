"""The memory of a process and of every process it started, without a dependency.

The resident set (Windows: working set) of each process, added up: pages that processes share count once per process.
"""

import os
import subprocess

__all__ = ["tree_memory"]


def tree_memory(pid):
    """``(bytes, processes)`` of ``pid`` and its descendants now; ``(0, 0)`` once it is gone."""
    table = _windows_processes() if os.name == "nt" else _posix_processes()
    children = {}
    for process, (parent, _) in table.items():
        children.setdefault(parent, []).append(process)
    found, todo = set(), [pid]
    while todo:
        process = todo.pop()
        if process in table and process not in found:
            found.add(process)
            todo += children.get(process, [])
    sizes = [table[process][1] for process in found]
    return sum(size() if callable(size) else size for size in sizes), len(found)


def _posix_processes():
    """``{pid: (parent, bytes)}`` from ps, whose resident set size is in KiB on Linux and macOS."""
    output = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in output.splitlines()]
    return {int(pid): (int(parent), int(rss) * 1024) for pid, parent, rss in rows}


def _windows_processes():
    """``{pid: (parent, function giving bytes)}`` from a snapshot of the process list (Windows API)."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        # PROCESSENTRY32W
        _fields_ = [
            ("size", wintypes.DWORD),
            ("usage", wintypes.DWORD),
            ("pid", wintypes.DWORD),
            ("heap", ctypes.c_void_p),
            ("module", wintypes.DWORD),
            ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD),
            ("priority", wintypes.LONG),
            ("flags", wintypes.DWORD),
            ("name", wintypes.WCHAR * 260),
        ]

    class Counters(ctypes.Structure):
        # PROCESS_MEMORY_COUNTERS
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]

    def working_set(pid):
        def size():
            # PROCESS_QUERY_LIMITED_INFORMATION
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return 0
            counters = Counters(size=ctypes.sizeof(Counters))
            found = kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size)
            kernel.CloseHandle(handle)
            return counters.working if found else 0

        return size

    # TH32CS_SNAPPROCESS
    snapshot = kernel.CreateToolhelp32Snapshot(0x2, 0)
    entry = Entry(size=ctypes.sizeof(Entry))
    table = {}
    more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
    while more:
        table[entry.pid] = (entry.parent, working_set(entry.pid))
        more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    kernel.CloseHandle(snapshot)
    return table
