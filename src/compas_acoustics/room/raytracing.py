# _pair_responses, the rays of _job, the microphones of _tracer and _traced_part are adapted from pyroomacoustics
# 0.10.1, Room.compute_rir and Room.ray_tracing (pyroomacoustics/room.py), which carries this notice:
#
# Copyright (C) 2019  Robin Scheibler, Ivan Dokmanic, Sidney Barthe, Cyril Cadoux
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Monaural responses from image sources alone or with ray tracing, and the rays' energy per direction.

The backend of :class:`~compas_acoustics.simulation_methods.Mono` and of the hybrid methods' reference runs and
directional histograms. With ray tracing, specular reflections up to ``max_order`` come from the image sources and the
rest from pyroomacoustics' stochastic ray tracer, which also carries the scattered energy of every reflection. The
tracer logs a ray's specular arrivals from its ``max_order``-th reflection on, so order ``max_order`` is in both the
image sources and the rays. Responses are on the package scale: spreading ``1 / (4 pi r)``, the direct sound on its
geometric sample (pyroomacoustics spreads as ``1 / r`` and delays by half its fractional-delay kernel).
"""

from __future__ import annotations

import math
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List
from typing import Optional
from typing import Sequence

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.simulation import compute_ism_rir
from pyroomacoustics.simulation import compute_rt_rir
from pyroomacoustics.utilities import design_highpass_filter_sos
from scipy.signal import sosfiltfilt

from .diffuse import predicted_rt
from .geometry import SYNTHESIS_BANDS
from .geometry import RoomGeometry
from .geometry import pra_state
from .processes import Pool
from .search import search_source
from .search import searched_sources
from .search import take_search

__all__ = [
    "MIN_RAYS",
    "MAX_DURATION",
    "PARTS",
    "DURATION_RT_FACTOR",
    "DirectionalHistogram",
    "RayTracedRun",
    "default_duration",
    "default_rays",
    "directional_histograms",
    "image_source_rirs",
    "ray_traced_run",
]

# Floor on the default ray count (the package's choice)
MIN_RAYS = 20_000
# n / (dt pooled) of hybrid.envelope.histogram_rays on the hybrid's 96-line grid, in 1/s: written out because the grid
# needs spharpy, which Python < 3.11 lacks; a test checks it against the grid
_GRID_RAYS = 271.1566980495139
# A response lasts this many times the longest Eyring RT, within 0.5 s and MAX_DURATION (the three numbers are the
# package's choices). The margin over 1 keeps the T30 evaluation range inside the response where Eyring underestimates
# the decay; a room whose decay outlasts it is caught by the methods' length warnings.
DURATION_RT_FACTOR = 1.5
MAX_DURATION = 12.0
# pyroomacoustics' default histogram bin
_HIST_BIN = 0.004
# Every source's rays are traced in this many interleaved parts, each from a tracer seed of its own (the package's
# choice): a count that does not depend on the machine, so that a seed gives the same responses on every one, while the
# parts can be traced in processes at once
PARTS = 8
# What is left of the parts and of the image source searches is given to processes when it would take longer than this
# here, in seconds (the package's choice: starting the processes takes 2 to 5 s)
_PROCESS_SECONDS = 10.0
# With per_pair_seeds, positions enter the seeds rounded to this many metres (the package's choice): a position that
# moves by less, as through a unit conversion, keeps its rays and tail
_SEED_RESOLUTION = 1e-4
# What a seed of _pair_seed is for, its first word
_PART_SEED, _TAIL_SEED = 1, 2


def _pair_seed(seed: int, kind: int, positions, *indices: int) -> np.random.SeedSequence:
    """The seed sequence of ``kind`` from ``seed``, the ``positions`` (each 3 coordinates) rounded to
    ``_SEED_RESOLUTION`` and ``indices``: the same in every process and Python session (no ``hash``), whichever other
    sources and microphones share the run.

    Every value is written in a fixed number of 32-bit words behind a count of the seed's, so that no two different
    keys give one entropy.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed!r}")
    words, value = [], int(seed)
    while True:
        words.append(value & 0xFFFFFFFF)
        value >>= 32
        if not value:
            break
    entropy = [kind, len(words)] + words
    for position in positions:
        for x in np.asarray(position, dtype=float).reshape(3):
            q = int(round(float(x) / _SEED_RESOLUTION)) & 0xFFFFFFFFFFFFFFFF
            entropy += [q & 0xFFFFFFFF, q >> 32]
    entropy += [int(i) for i in indices]
    return np.random.SeedSequence(np.array(entropy, dtype=np.uint32))


def default_rays(volume: float, receiver_radius: float, speed_of_sound: float) -> int:
    """Rays per source by default: those at which a direction's energy over one slot of the hybrid's late envelope has
    a standard deviation of 1 dB, on its 96-line grid (Vorlaender 2020, Sec. 11.3.7, Eq. 11.20;
    :func:`compas_acoustics.hybrid.envelope.histogram_rays`), and at least ``MIN_RAYS``.

    One count for every method, so that a ``Mono`` reference traces what ``Binaural`` and ``Ambisonics`` trace
    themselves; the floor is the package's choice.
    """
    hits = (10.0 / np.log(10.0)) ** 2
    return max(int(np.ceil(hits * volume * _GRID_RAYS / (np.pi * receiver_radius**2 * speed_of_sound))), MIN_RAYS)


def default_duration(geometry: RoomGeometry, air_absorption: bool, air=None, factor: float = DURATION_RT_FACTOR) -> float:
    """How long to simulate this room: ``factor`` times the longest Eyring RT, within 0.5 s and ``MAX_DURATION``.

    Eyring only sizes the buffer, so its diffuse-field check is skipped. A scene that closes no volume gets 10 s,
    pyroomacoustics' default ray time limit.
    Hitting ``MAX_DURATION`` warns: the rays then live for hundreds of reflections, and the cause is usually a
    large surface without low-frequency absorption.
    """
    if not geometry.is_closed:
        return 10.0
    rt = predicted_rt(geometry, air_absorption=air_absorption, air=air, warn=False)
    longest = int(np.argmax(rt))
    if factor * rt[longest] > MAX_DURATION:
        # the 62.5 Hz band holds the 125 Hz coefficients
        band = f"{SYNTHESIS_BANDS[longest]:g} Hz" + (" (the 125 Hz coefficients held)" if longest == 0 else "")
        warnings.warn(
            f"Predicted reverberation time {rt[longest]:.1f} s at {band}: the response is capped at "
            f"{MAX_DURATION:g} s and the ray tracing will take seconds per source. Check the low-frequency absorption of the "
            "large surfaces, or pass duration= to size the response yourself.",
            UserWarning,
            stacklevel=2,
        )
    return float(np.clip(factor * rt[longest], 0.5, MAX_DURATION))


def _on_package_scale(rir, latency: int, n_samples: int) -> np.ndarray:
    rir = np.asarray(rir, dtype=float)[latency:] / (4.0 * np.pi)
    return np.pad(rir, (0, max(0, n_samples - rir.size)))[:n_samples]


def _pair_responses(room, tail_seed: Optional[int] = None) -> List[List[np.ndarray]]:
    """The room's responses ``[mic][source]`` as pyroomacoustics composes them, except that a pair without a visible
    image has no image part (the room's own call fails on it, or renders the blocked direct sound when the source is
    hidden from every microphone).

    With ``tail_seed``, pyroomacoustics' generator restarts before each pair's ray-traced tail from that seed and the
    pair's source and microphone positions (:func:`_pair_seed`), so that the tail's noise does not depend on the other
    pairs; None draws every tail from the generator as it stands, as pyroomacoustics does."""
    if room.simulator_state["ism_needed"] and not room.simulator_state["ism_done"]:
        room.image_source_model()
    if room.simulator_state["rt_needed"] and not room.simulator_state["rt_done"]:
        room.ray_tracing()
    hpf = None
    if pra.constants.get("rir_hpf_enable"):
        hpf = design_highpass_filter_sos(room.fs, pra.constants.get("rir_hpf_fc"), **pra.constants.get("rir_hpf_kwargs"))
    fdl = pra.constants.get("frac_delay_length")
    volume = room.get_volume()
    responses = []
    for m, mic in enumerate(room.mic_array.R.T):
        responses.append([])
        for s, source in enumerate(room.sources):
            parts = []
            visible = np.asarray(room.visibility[s][m, :], dtype=bool) if room.simulator_state["ism_needed"] else None
            if visible is not None and visible.any():
                parts.append(
                    compute_ism_rir(
                        source,
                        mic,
                        room.mic_array.directivity[m],
                        source.directions[m, :, :],
                        visible,
                        fdl,
                        room.c,
                        room.fs,
                        room.octave_bands,
                        min_phase=room.min_phase,
                        air_abs_coeffs=room.air_absorption,
                    )
                )
            if room.simulator_state["rt_needed"]:
                t0 = np.linalg.norm(source.position - mic) / room.c
                if tail_seed is not None:
                    pra.random.seed(_pair_seed(tail_seed, _TAIL_SEED, (source.position, mic)))
                parts.append(
                    compute_rt_rir(
                        t0.item(),
                        room.rt_histograms[m][s],
                        room.rt_directional_responses[m],
                        room.rt_args["hist_bin_size"],
                        room.rt_args["hist_bin_size_samples"],
                        volume,
                        fdl,
                        room.c,
                        room.fs,
                        room.octave_bands,
                        air_abs_coeffs=room.air_absorption,
                    )
                )
            if not parts:
                responses[m].append(np.zeros(fdl))
                continue
            if len(parts) == 1:
                rir = parts[0]
            else:
                rir = np.zeros(max(p.shape[0] for p in parts))
                for p in parts:
                    rir[: p.shape[0]] += p
            if hpf is not None:
                rir = np.ascontiguousarray(sosfiltfilt(hpf, rir))
            responses[m].append(rir)
    return responses


def image_source_rirs(geometry: RoomGeometry, sources, mic_positions, fs: int, *, max_order: int, air_absorption: bool = True, air=None) -> List[List[np.ndarray]]:
    """Image-source responses ``[mic][source]`` on the package scale at their natural length; arguments as
    :func:`ray_traced_run`."""
    mic_positions = np.asarray(mic_positions, dtype=float).reshape(3, -1)
    room = geometry.to_pra(fs, max_order, air_absorption=air_absorption, air=air)
    for source in sources:
        room.add_soundsource(source)
    room.add_microphone_array(pra.MicrophoneArray(mic_positions, fs))
    rirs = _pair_responses(room)
    latency = pra.constants.get("frac_delay_length") // 2
    return [[_on_package_scale(rir, latency, len(rir) - latency) for rir in row] for row in rirs]


def ray_traced_run(
    geometry: RoomGeometry,
    sources,
    mic_positions,
    fs: int,
    *,
    max_order: int = 6,
    duration: Optional[float] = None,
    n_rays: Optional[int] = None,
    receiver_radius: float = 0.5,
    energy_threshold: float = 1e-7,
    air_absorption: bool = True,
    seed: Optional[int] = None,
    air=None,
    directions: Optional[Sequence[np.ndarray]] = None,
    searched: Optional[pra.Room] = None,
    pool: Optional[Pool] = None,
    per_pair_seeds: bool = False,
) -> RayTracedRun:
    """Monaural responses of every source at every microphone from one image source search and one ray trace.

    ``sources`` are ``pra.SoundSource``; ``mic_positions`` is ``(3, M)``. ``max_order`` is the last image source
    order; the rays hold it too (module docstring). ``duration`` None: :func:`default_duration`. ``n_rays`` None:
    :func:`default_rays`. ``seed`` None: unseeded. ``air`` sets the speed of sound and
    the air absorption. ``directions``, one ``(n, 3)`` array of unit vectors in room coordinates per microphone, also
    returns the detected rays' energy by the direction nearest their last leg (``histograms``); the responses are
    unchanged. ``searched``, the room of an earlier run that differed in ``duration`` alone, lends its image source
    search, which does not depend on the duration: the run is bit for bit the one that searches.

    The rays are traced in parts, and the parts and the searches run in processes where they would take long here,
    with the same result (:func:`_searched_and_traced`): those of ``pool``, which the runs of one simulation share,
    or of a pool of this run alone.

    ``per_pair_seeds`` with a ``seed`` keys every random draw on the pair instead of on the run: a source's rays are
    seeded from the seed and its position instead of its index, and each pair's tail noise from the seed and the
    positions of its source and microphone (:func:`_pair_seed`). A pair then has the same response whichever other
    sources and microphones share the run, so a seeded simulation can be split over several runs or processes.
    Sources less than 0.1 mm apart trace the same rays. Off, the responses are those of one random sequence through the
    whole run, as pyroomacoustics' own ``Room.compute_rir`` draws them.
    """
    # from the seed to the last draw of the tail's noise
    with pra_state():
        room, duration, unit = _traced_room(
            geometry, sources, mic_positions, fs, directions, max_order, duration, n_rays, receiver_radius, energy_threshold, air_absorption, seed, air
        )
        n_mics = room.mic_array.M
        # with directions a copy of every microphone sorts the same rays by them
        microphones = [(room.mic_array.R[:, m], None) for m in range(n_mics)] + [(room.mic_array.R[:, m], d) for m, d in enumerate(unit or [])]
        if searched is not None:
            take_search(room, searched_sources(searched))
        job = _job(room, geometry, max_order, air_absorption, air, microphones, seed, per_pair_seeds)
        with Pool() if pool is None else nullcontext(pool) as processes:
            totals = _searched_and_traced(room, job, searched is None, processes)
        room.rt_directional_responses = [{"response": np.ones(1), "is_impulse_response": False} for _ in range(n_mics)]
        room.rt_histograms = [[per_source[m] for per_source in totals] for m in range(n_mics)]
        room.simulator_state["rt_done"] = True
        rirs = _pair_responses(room, seed) if per_pair_seeds else _pair_responses(room)
    histograms = None
    if unit is not None:
        histograms = [[_directional_histogram(room, per_source[n_mics + m], d, duration, air_absorption) for per_source in totals] for m, d in enumerate(unit)]

    latency = pra.constants.get("frac_delay_length") // 2
    n_samples = round(duration * fs)
    return RayTracedRun(room=room, responses=[[_on_package_scale(rir, latency, n_samples) for rir in row] for row in rirs], histograms=histograms)


def _traced_room(geometry, sources, mic_positions, fs, directions, max_order, duration, n_rays, receiver_radius, energy_threshold, air_absorption, seed, air):
    """``(room, duration, unit directions or None)``: the room built for ray tracing with every source and
    microphone and its tracer set, not yet searched or traced; the arguments are those of :func:`ray_traced_run`."""
    if duration is None:
        duration = default_duration(geometry, air_absorption, air=air)
    if duration <= 0.0:
        raise ValueError(f"duration must be positive, got {duration!r}")
    mic_positions = np.asarray(mic_positions, dtype=float).reshape(3, -1)
    unit = None if directions is None else _unit_directions(directions, mic_positions.shape[1])
    options = {
        "receiver_radius": receiver_radius,
        "energy_thres": energy_threshold,
        "time_thres": float(duration),
        "hist_bin_size": _HIST_BIN,
    }
    # The numpy seed only: pyroomacoustics derives the tracer's seed from it. None reseeds both from the OS.
    pra.random.seed(seed)
    room = geometry.to_pra(fs, max_order, ray_tracing=True, air_absorption=air_absorption, air=air)
    for source in sources:
        room.add_soundsource(source)
    room.add_microphone_array(pra.MicrophoneArray(mic_positions, fs))
    room.set_ray_tracing(n_rays=default_rays(room.get_volume(), receiver_radius, room.c) if n_rays is None else n_rays, **options)
    return room, duration, unit


def _room(job: dict):
    settings = job["room"]
    return job["geometry"].to_pra(settings["fs"], settings["max_order"], ray_tracing=True, air_absorption=settings["air_absorption"], air=settings["air"])


def _tracer(job: dict):
    """The engine that traces the parts of ``job`` (:func:`_job`): that of a room of its own, built as the run's, which
    keeps to the image source search, so that parts are traced before a search and beside it.

    It has one microphone per ``(position, directions)`` of the job's ``microphones``, which sorts the rays it detects
    by its ``directions``, or is omnidirectional for None.
    """
    room = _room(job)
    room.add_microphone_array(pra.MicrophoneArray(job["mics"], job["room"]["fs"]))
    room.set_ray_tracing(**job["tracer"])
    engine = room.room_engine
    for position, _ in job["microphones"][room.mic_array.M :]:
        engine.add_mic(position)
    # A microphone with directions holds a search tree on its own memory and is not safe to copy: all are added before
    # any gets its directions, so no later addition moves one (MSVC grows the list by half).
    for m, (_, directions) in enumerate(job["microphones"]):
        if directions is None:
            engine.microphones[m].make_omnidirectional()
        else:
            engine.microphones[m].set_directions(np.asarray(directions, dtype=np.float32))
    return engine


def _task(job: dict, task: tuple, kept: dict):
    """What a process of a :class:`~compas_acoustics.room.processes.Pool` does for one task of ``job``.

    ``("search", source)``: the image sources of that source, found in a room with it alone
    (:func:`~compas_acoustics.room.search.searched_sources`). ``("part", source, part)``: the histograms of that part
    of the source's rays (:func:`_traced_part`), traced by an engine ``kept`` for the tasks of the job.
    """
    if task[0] == "search":
        room = _room(job)
        room.add_soundsource(pra.SoundSource(job["trace"]["positions"][task[1]]))
        room.add_microphone_array(pra.MicrophoneArray(job["mics"], job["room"]["fs"]))
        room.image_source_model()
        return searched_sources(room)[0]
    if "tracer" not in kept:
        kept["tracer"] = _tracer(job)
    return _traced_part(kept["tracer"], job["trace"], task[1], task[2])


def _job(room, geometry, max_order, air_absorption, air, microphones, seed, per_pair_seeds=False) -> dict:
    """What it takes to search and trace as ``room`` does, in any process: the room, its microphones and tracer, and
    every source's position, rays (directions and energies, as pyroomacoustics' ``Room.ray_tracing`` casts them) and
    the tracer seed of each of its parts, from ``seed``, the source and the part (from the operating system for
    None), so that it does not depend on the machine. The source is its index, or with ``per_pair_seeds`` its
    position, so that it does not depend on the other sources either."""
    n_rays = room.rt_args["n_rays"]
    rays = []
    for source in room.sources:
        if source.directivity is None:
            rays.append((pra.fibonacci_spherical_sampling(n_rays).T, np.ones((1, 1))))
        else:
            rays.append(source.directivity.sample_rays(n_rays))
    if seed is not None and per_pair_seeds:
        sequences = [[_pair_seed(seed, _PART_SEED, (source.position,), k) for k in range(PARTS)] for source in room.sources]
    else:
        sequences = [[np.random.SeedSequence(None if seed is None else [seed, s, k]) for k in range(PARTS)] for s in range(len(room.sources))]
    seeds = [[int(sequence.generate_state(1, np.uint64)[0]) for sequence in parts] for parts in sequences]
    return {
        "geometry": geometry,
        "room": {"fs": room.fs, "max_order": max_order, "air_absorption": air_absorption, "air": air},
        "mics": room.mic_array.R,
        "tracer": {name: room.rt_args[name] for name in ("n_rays", "receiver_radius", "energy_thres", "time_thres")} | {"hist_bin_size": _HIST_BIN},
        "microphones": microphones,
        "trace": {
            "positions": [np.asarray(source.position, dtype=float) for source in room.sources],
            "rays": rays,
            "seeds": seeds,
            "n_bands": len(room.octave_bands.get_bw()) if room.is_multi_band else 1,
        },
    }


def _traced_part(engine, trace, source: int, part: int) -> List[list]:
    """The histograms ``[microphone][line]`` of every microphone of ``engine`` after part ``part`` of the rays of
    source ``source`` of ``trace`` (:func:`_job`), its microphones reset after."""
    directions, energies = trace["rays"][source]
    n_rays = len(directions)
    rays = slice(part, None, PARTS)
    if len(directions[rays]):
        from pyroomacoustics import libroom

        libroom.set_rng_seed(trace["seeds"][source][part])
        # the engine shares the source's energy among the rays of a call: a part's rays carry their share of it
        share = len(directions[rays]) / n_rays
        engine.ray_tracing(directions[rays], np.broadcast_to(energies, (n_rays, trace["n_bands"]))[rays] * share, trace["positions"][source])
    histograms = [[np.array(h.get_hist()) for h in engine.microphones[m].histograms] for m in range(len(engine.microphones))]
    engine.reset_mics()
    return histograms


def _added(total, part):
    """``total`` plus ``part``, both ``[microphone][line]`` of ``(bands, bins)`` histograms, each line as long as the
    longer of the two (libroom lengthens a line that is hit later than its length)."""
    if total is None:
        return [[np.asarray(line, dtype=float) for line in lines] for lines in part]
    for lines, added in zip(total, part):
        for i, line in enumerate(added):
            if line.shape[1] > lines[i].shape[1]:
                lines[i] = np.pad(lines[i], ((0, 0), (0, line.shape[1] - lines[i].shape[1])))
            lines[i][:, : line.shape[1]] += line
    return total


def _searched_and_traced(room, job: dict, search: bool, pool: Pool) -> List[List[list]]:
    """The histograms ``[source][microphone][line]`` of every microphone of ``job`` (:func:`_tracer`): every source's
    rays traced in ``PARTS`` interleaved parts, each from its own tracer seed, and summed in their order. With
    ``search`` the image sources of every source of ``room`` are searched too.

    The first part is traced here, and with a trace that short the first source searched: if the parts and searches
    left would take more than ``_PROCESS_SECONDS`` here, the processes of ``pool`` take them
    (:mod:`~compas_acoustics.room.processes`), while the sources are searched here, from the first on, until a process
    has taken the rest. A pool that runs takes every part. No estimate is involved, the image source search having
    none that holds. Wherever a part is traced or a source searched, the result is the same, bit for bit; where the
    processes fail or cannot start, it all runs here. A cancelled job starts no part and no search here.
    """
    from compas_acoustics.worker import jobs

    n_sources = len(room.sources)
    if n_sources == 0:
        return []
    parts = [(s, k) for s in range(n_sources) for k in range(PARTS)]
    to_search = list(range(n_sources)) if search else []
    totals, found = [None] * n_sources, {}
    tracer, traced, seconds = None, 0, math.inf
    if not pool.started:
        tracer = _tracer(job)
        start = time.perf_counter()
        totals[0] = _added(None, _traced_part(tracer, job["trace"], *parts[0]))
        traced = 1
        seconds = (time.perf_counter() - start) * (len(parts) - 1)
        if to_search and seconds <= _PROCESS_SECONDS:
            start = time.perf_counter()
            found[0] = search_source(room, 0)
            seconds += (time.perf_counter() - start) * (n_sources - 1)
    # the processes take the parts first and then the searches from the last source back
    tasks = [("part", s, k) for s, k in parts[traced:]] + [("search", s) for s in reversed(to_search) if s not in found]
    work = pool.work(job, tasks) if seconds > _PROCESS_SECONDS else None
    results = None
    if work is not None:
        for index in reversed(range(len(parts) - traced, len(tasks))):
            if work.claim(index):
                found[tasks[index][1]] = search_source(room, tasks[index][1])
        results = work.results()
    if results is None:
        for s in to_search:
            if s not in found:
                found[s] = search_source(room, s)
        tracer = _tracer(job) if tracer is None else tracer
        for s, k in parts[traced:]:
            jobs.check()
            totals[s] = _added(totals[s], _traced_part(tracer, job["trace"], s, k))
    here = set(found)
    if results is not None:
        for task, result in zip(tasks, results):
            if task[0] == "part":
                totals[task[1]] = _added(totals[task[1]], result)
            elif task[1] not in here:
                found[task[1]] = result
    if search:
        take_search(room, [found[s] for s in range(n_sources)], searched_here=here)
    return totals


def _unit_directions(directions, n_mics: int) -> List[np.ndarray]:
    if len(directions) != n_mics:
        raise ValueError(f"directions must hold one array per microphone ({n_mics}), got {len(directions)}")
    unit = []
    for d in directions:
        d = np.asarray(d, dtype=float)
        if d.ndim != 2 or d.shape[1] != 3 or d.shape[0] < 1:
            raise ValueError("each microphone's directions must be (n, 3)")
        unit.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    return unit


def _directional_histogram(room, lines: list, directions: np.ndarray, duration: float, air_absorption: bool) -> DirectionalHistogram:
    """One microphone's raw histograms of one source on the package scale, air absorption applied per bin."""
    bin_size = float(room.rt_args["hist_bin_size"])
    n_bins = int(np.ceil(duration / bin_size))
    n_bands = len(room.octave_bands.get_bw())
    distance = (np.arange(n_bins) + 0.5) * bin_size * room.c
    damping = np.exp(-np.asarray(room.air_absorption, dtype=float)[:, np.newaxis] * distance[np.newaxis, :]) if air_absorption else np.ones((n_bands, n_bins))
    # every line's histogram is sized for the default 10 s and doubled only for lines hit later
    width = max(n_bins, *(line.shape[1] for line in lines))
    energy = np.stack([np.pad(line, ((0, 0), (0, width - line.shape[1]))) for line in lines])[:, :, :n_bins]
    return DirectionalHistogram(
        energy=energy * damping / (4.0 * np.pi) ** 2,
        bin_size=bin_size,
        directions=directions,
        bands=np.asarray(room.octave_bands.centers, dtype=float),
    )


@dataclass(frozen=True)
class DirectionalHistogram:
    """The ray-traced energy of one source at one receiver, per direction of arrival, band and time bin.

    ``energy`` is ``(n_directions, n_bands, n_bins)``: the package-scale energy arriving within each bin of
    ``bin_size`` seconds from emission, from the one of ``directions`` (unit vectors in room coordinates) nearest
    its last leg, in each band of ``bands``. Summed over the directions it is the omnidirectional histogram;
    over the bins, the energy the rays log: their specular arrivals from the run's image source order on and the
    scattered energy of every reflection.
    """

    energy: np.ndarray
    bin_size: float
    directions: np.ndarray
    bands: np.ndarray


@dataclass(frozen=True)
class RayTracedRun:
    """One image source search and one ray trace of a scene (:func:`ray_traced_run`).

    ``responses[mic][source]`` are on the package scale; ``histograms[mic][source]`` hold the rays' energy per
    direction where directions were asked for, else None; ``room`` is the searched room, built for ray tracing, whose
    image sources the hybrid methods take up.
    """

    room: pra.Room
    responses: List[List[np.ndarray]]
    histograms: Optional[List[List[DirectionalHistogram]]]


def directional_histograms(
    geometry: RoomGeometry,
    sources,
    mic_positions,
    fs: int,
    directions: Sequence[np.ndarray],
    *,
    max_order: int = 6,
    duration: Optional[float] = None,
    n_rays: Optional[int] = None,
    receiver_radius: float = 0.5,
    energy_threshold: float = 1e-7,
    air_absorption: bool = True,
    seed: Optional[int] = None,
    air=None,
    per_pair_seeds: bool = False,
) -> List[List[DirectionalHistogram]]:
    """Ray-traced energy per direction of arrival, ``[mic][source]``.

    The detection sphere divided into directivity groups (Lentz et al. 2007, Sec. 2.4; Schroeder 2011, Sec. 5.3.4):
    every detected ray is binned by the direction nearest its last leg. ``directions`` holds one ``(n, 3)`` array of
    unit vectors in room coordinates per microphone; the other arguments and the rays are those of
    :func:`ray_traced_run`, so order ``max_order`` is in the bins and in the image sources. Air absorption is applied
    per band over each bin's travel distance. ``per_pair_seeds`` seeds a source's rays from its position, as in
    :func:`ray_traced_run`.
    """
    # from the seed to the last ray
    with pra_state():
        room, duration, unit = _traced_room(
            geometry, sources, mic_positions, fs, directions, max_order, duration, n_rays, receiver_radius, energy_threshold, air_absorption, seed, air
        )
        microphones = [(room.mic_array.R[:, m], d) for m, d in enumerate(unit)]
        with Pool() as pool:
            totals = _searched_and_traced(room, _job(room, geometry, max_order, air_absorption, air, microphones, seed, per_pair_seeds), False, pool)
    return [[_directional_histogram(room, per_source[m], d, duration, air_absorption) for per_source in totals] for m, d in enumerate(unit)]
