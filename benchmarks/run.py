"""Run the benchmark cases, or compare two runs of them. See README.md.

    python benchmarks/run.py --set quick
    python benchmarks/run.py --case hil --repeats 3
    python benchmarks/run.py --compare before.json after.json

Every run of a case is a process of its own. Its time is that of the simulation call alone (not of imports or of
building the scene), its memory the highest sample of the process and of those it starts.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from importlib import metadata

import numpy as np
from memory import tree_memory
from rooms import ROOMS

import compas_acoustics as ca

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SEED = 42
SAMPLING_INTERVAL = 0.1
# of the height of the energy map's points, in metres
MAP_HEIGHT = 1.2


@dataclass(frozen=True)
class Case:
    """One room, method and size. ``settings`` are the method's keywords; all are given, so that a change of a default
    does not change the work."""

    name: str
    room: str
    method: str
    sources: int
    receivers: int
    settings: dict
    quick: bool = True


def _mono(name, room, sources, receivers, duration, n_rays=20_000, order=3, quick=True):
    settings = dict(image_source_order=order, ray_tracing=True, n_rays=n_rays, duration=duration, air_absorption=True)
    return Case(name, room, "mono", sources, receivers, settings, quick)


def _ambisonics(name, room, sources, receivers, duration, diffraction, order=2, n_rays=20_000, quick=True):
    settings = dict(image_source_order=order, sh_order=1, n_rays=n_rays, duration=duration, diffraction=diffraction, scattering=True)
    return Case(name, room, "ambisonics", sources, receivers, settings, quick)


def _energy_map(name, room, sources, spacing, duration, n_rays=20_000, quick=True):
    settings = dict(spacing=spacing, image_source_order=1, n_rays=n_rays, duration=duration, air_absorption=True)
    # receivers: the points of the map, counted when it runs
    return Case(name, room, "energy_map", sources, 0, settings, quick)


CASES = [
    _mono("shoebox-mono", "shoebox", 4, 4, duration=2.0),
    _mono("office-mono", "small_office", 4, 2, duration=0.6),
    _mono("corridor-mono", "l_corridor", 4, 2, duration=1.5),
    _mono("hall-mono", "large_hall", 2, 2, duration=7.0),
    _mono("hil-mono", "hil_d24_1", 2, 3, duration=1.5, order=2),
    _ambisonics("office-ambisonics", "small_office", 2, 2, duration=0.6, diffraction=False),
    _ambisonics("corridor-ambisonics", "l_corridor", 2, 2, duration=1.5, diffraction=True),
    _ambisonics("hil-ambisonics", "hil_d24_1", 1, 1, duration=1.0, diffraction=True),
    _energy_map("office-map", "small_office", 2, spacing=0.5, duration=0.6),
    _energy_map("hall-map", "large_hall", 1, spacing=2.0, duration=4.0),
    _mono("office-mono-large", "small_office", 16, 2, duration=0.6, n_rays=100_000, quick=False),
    _mono("corridor-mono-large", "l_corridor", 16, 2, duration=1.5, n_rays=100_000, quick=False),
    _mono("hall-mono-large", "large_hall", 8, 2, duration=8.0, n_rays=50_000, quick=False),
    _mono("hil-mono-large", "hil_d24_1", 2, 3, duration=1.5, n_rays=100_000, order=3, quick=False),
    _ambisonics("corridor-ambisonics-large", "l_corridor", 8, 2, duration=1.5, diffraction=True, quick=False),
    _ambisonics("hall-ambisonics-large", "large_hall", 2, 2, duration=4.0, diffraction=False, quick=False),
    _ambisonics("hil-ambisonics-large", "hil_d24_1", 2, 3, duration=1.0, diffraction=True, quick=False),
    _energy_map("corridor-map-large", "l_corridor", 4, spacing=0.5, duration=1.5, n_rays=100_000, quick=False),
]


def selected(name_set, filters=None):
    """The cases of ``name_set`` (``quick`` or ``full``, which holds the quick ones too) whose name holds a filter."""
    cases = [case for case in CASES if name_set == "full" or case.quick]
    return [case for case in cases if not filters or any(text in case.name for text in filters)]


def missing_for(method):
    """Why ``method`` cannot run here, or None."""
    if method != "ambisonics":
        return None
    if sys.version_info < (3, 11):
        return "needs Python >= 3.11"
    missing = [name for name in ("pyFDN", "spharpy") if importlib.util.find_spec(name) is None]
    return f"needs {', '.join(missing)}" if missing else None


def method_class(method):
    """The class of ``method``, looked up by itself: below Python 3.11, merely reading ``ca.Ambisonics`` raises."""
    return getattr(ca, {"mono": "Mono", "ambisonics": "Ambisonics"}[method])


def digest(arrays):
    """SHA-256 of the shapes and the float64 values of the arrays, in the order given."""
    sha = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array, dtype="<f8")
        sha.update(repr(values.shape).encode())
        sha.update(values.tobytes())
    return sha.hexdigest()


def map_points(scene, spacing):
    """The points of a grid of ``spacing`` at ``MAP_HEIGHT`` that are in the air of the room."""
    from compas_acoustics.room.geometry import RoomGeometry

    geometry = RoomGeometry.from_scene(scene)
    low, high = geometry.vertices.min(axis=0), geometry.vertices.max(axis=0)
    xs, ys = (np.arange(low[i] + 0.5 * spacing, high[i], spacing) for i in (0, 1))
    return [[x, y, MAP_HEIGHT] for y in ys for x in xs if geometry.is_inside([x, y, MAP_HEIGHT])]


def simulate(case):
    """Run ``case`` here: its time, the hash of its results and how many receivers or map points it had."""
    scene = ROOMS[case.room](n_sources=case.sources, n_receivers=case.receivers or None)
    settings = dict(case.settings, seed=SEED)
    if case.method == "energy_map":
        points = map_points(scene, settings.pop("spacing"))
        start = time.perf_counter()
        energy_map = ca.EnergyMap.from_scene(scene, points, **settings)
        seconds = time.perf_counter() - start
        return {"seconds": seconds, "sha256": digest([energy_map.energy]), "receivers": len(points)}
    method = method_class(case.method)(**settings)
    start = time.perf_counter()
    responses = scene.simulate(method)
    seconds = time.perf_counter() - start
    pairs = sorted(responses.values(), key=lambda ir: (ir.source.name, ir.receiver.name))
    if len(pairs) != case.sources * case.receivers:
        raise RuntimeError(f"{len(pairs)} responses, expected {case.sources * case.receivers}")
    return {"seconds": seconds, "sha256": digest([ir.denormalized() for ir in pairs]), "receivers": case.receivers}


def limit_processes(limit):
    """Let the library start at most ``limit`` processes. It has no setting for that, so this raises the memory it
    reserves per process (a private constant) until only ``limit`` fit. The results do not depend on the count."""
    from compas_acoustics.room import processes

    processes._PROCESS_MEMORY = max(processes._PROCESS_MEMORY, processes._physical_memory() // 2 // limit)


def _child(name, output, max_processes):
    case = next(case for case in CASES if case.name == name)
    if max_processes:
        limit_processes(max_processes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        result = simulate(case)
    result["warnings"] = sorted({str(w.message) for w in caught if issubclass(w.category, UserWarning)})
    with open(output, "w", encoding="utf-8") as file:
        json.dump(result, file)


def _measure(case, max_processes):
    """One run of ``case`` in a new process, its memory sampled from here."""
    with tempfile.TemporaryDirectory() as folder:
        output = os.path.join(folder, "result.json")
        command = [sys.executable, os.path.abspath(__file__), "--child", case.name, "--output", output]
        if max_processes:
            command += ["--max-processes", str(max_processes)]
        child = subprocess.Popen(command)
        peak, count = 0, 0
        try:
            while child.poll() is None:
                memory, processes = tree_memory(child.pid)
                peak, count = max(peak, memory), max(count, processes)
                time.sleep(SAMPLING_INTERVAL)
        finally:
            child.kill()
        if child.returncode != 0:
            raise RuntimeError(f"exit code {child.returncode}")
        with open(output, encoding="utf-8") as file:
            result = json.load(file)
    return dict(result, peak_bytes=peak, peak_processes=count)


def run_case(case, repeats, max_processes):
    row = {"name": case.name, "room": case.room, "method": case.method, "sources": case.sources, "receivers": case.receivers, "settings": case.settings}
    reason = missing_for(case.method)
    if reason:
        return dict(row, status=f"skipped: {reason}")
    try:
        runs = [_measure(case, max_processes) for _ in range(repeats)]
    except RuntimeError as error:
        return dict(row, status=f"failed: {error}")
    hashes = sorted({run["sha256"] for run in runs})
    seconds = [run["seconds"] for run in runs]
    return dict(
        row,
        status="ok" if len(hashes) == 1 else "results differ between repeats",
        receivers=runs[0]["receivers"],
        seconds=min(seconds),
        seconds_median=statistics.median(seconds),
        seconds_all=seconds,
        peak_bytes=max(run["peak_bytes"] for run in runs),
        peak_processes=max(run["peak_processes"] for run in runs),
        sha256=hashes[0],
        warnings=runs[0]["warnings"],
    )


def _commit():
    """The commit of the compas_acoustics that is imported, with ``-dirty`` for uncommitted changes in it; None where
    it is not a git checkout."""
    folder = os.path.dirname(os.path.abspath(ca.__file__))

    def git(*arguments):
        return subprocess.run(["git", "-C", folder, *arguments], capture_output=True, text=True, check=True).stdout.strip()

    try:
        # an installed package inside some other repository is not a checkout of this one
        git("ls-files", "--error-unmatch", "__init__.py")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", ".") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def machine(max_processes):
    from compas_acoustics.room.processes import _physical_memory

    return {
        "compas_acoustics": ca.__version__,
        "commit": _commit(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "cores": os.cpu_count(),
        "memory_bytes": _physical_memory(),
        "python": platform.python_version(),
        "numpy": metadata.version("numpy"),
        "scipy": metadata.version("scipy"),
        "pyroomacoustics": metadata.version("pyroomacoustics"),
        "max_processes": max_processes,
    }


def _facts(facts):
    commit = facts["commit"] or "unknown commit"
    limit = f", process limit {facts['max_processes']}" if facts["max_processes"] else ""
    return (
        f"compas_acoustics {facts['compas_acoustics']} ({commit}), Python {facts['python']}, {facts['os']}, "
        f"{facts['cores']} cores, {facts['memory_bytes'] / 2**30:.0f} GB, pyroomacoustics {facts['pyroomacoustics']}{limit}"
    )


def table(report):
    """The report as Markdown."""
    repeats = report["repeats"]
    lines = [_facts(report["machine"]), "", f"| case | sources x receivers | time (s, best of {repeats}) | peak memory (MB) | result |", "| --- | --- | --- | --- | --- |"]
    for row in report["cases"]:
        size = f"{row['sources']} x {row['receivers'] or '?'}"
        if "seconds" not in row:
            lines.append(f"| {row['name']} | {size} | | | {row['status']} |")
            continue
        result = f"`{row['sha256'][:12]}`" + ("" if row["status"] == "ok" else f" ({row['status']})")
        lines.append(f"| {row['name']} | {size} | {row['seconds']:.1f} | {row['peak_bytes'] / 2**20:.0f} | {result} |")
    return "\n".join(lines)


def comparison(before, after):
    """Two reports side by side as Markdown: the times, the memory and whether the results are bit-identical."""
    lines = [f"before: {_facts(before['machine'])}", f"after: {_facts(after['machine'])}", ""]
    lines += ["| case | before (s) | after (s) | after / before | before (MB) | after (MB) | results |", "| --- | --- | --- | --- | --- | --- | --- |"]
    old = {row["name"]: row for row in before["cases"]}
    for row in after["cases"]:
        was = old.get(row["name"])
        if was is None or "seconds" not in was or "seconds" not in row:
            continue
        if (was["settings"], was["sources"], was["receivers"]) != (row["settings"], row["sources"], row["receivers"]):
            same = "not comparable: the case changed"
        else:
            same = "identical" if was["sha256"] == row["sha256"] else "different"
        lines.append(
            f"| {row['name']} | {was['seconds']:.1f} | {row['seconds']:.1f} | {row['seconds'] / was['seconds']:.2f} | "
            f"{was['peak_bytes'] / 2**20:.0f} | {row['peak_bytes'] / 2**20:.0f} | {same} |"
        )
    return "\n".join(lines)


def _load(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Run the compas_acoustics benchmarks, or compare two runs.")
    parser.add_argument("--set", choices=("quick", "full"), default="quick", dest="name_set")
    parser.add_argument("--case", action="append", help="only cases whose name holds this text; may be repeated")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-processes", type=int, help="processes the library may start; default its own choice")
    parser.add_argument("--output", help="the JSON file; default benchmarks/results/<commit>_<set>[_filtered].json")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two JSON files and run nothing")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)

    if options.child:
        _child(options.child, options.output, options.max_processes)
        return 0
    if options.compare:
        print(comparison(*[_load(path) for path in options.compare]))
        return 0
    if options.repeats < 1 or (options.max_processes is not None and options.max_processes < 1):
        parser.error("--repeats and --max-processes must be 1 or more")
    cases = selected(options.name_set, options.case)
    if not cases:
        parser.error(f"no case of the {options.name_set} set matches {options.case}")

    report = {"machine": machine(options.max_processes), "set": options.name_set, "repeats": options.repeats, "cases": []}
    measured = report["machine"]["commit"] or report["machine"]["compas_acoustics"]
    # a filtered run does not overwrite the whole set's file
    name = f"{measured}_{options.name_set}{'_filtered' if options.case else ''}.json"
    output = options.output or os.path.join(RESULTS, name)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case.name} ...", flush=True)
        row = run_case(case, options.repeats, options.max_processes)
        report["cases"].append(row)
        print(f"    {row['status']}" + (f", {row['seconds']:.1f} s, {row['peak_bytes'] / 2**20:.0f} MB" if "seconds" in row else ""), flush=True)
        # written after every case, so that an interrupted run keeps what it measured
        with open(output, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
    print("\n" + table(report) + f"\n\nWritten to {output}")
    return 0 if all(row["status"] == "ok" or row["status"].startswith("skipped") for row in report["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
