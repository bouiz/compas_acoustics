"""Measured source directivities: SOFA files and pyroomacoustics objects against the named patterns and against
patterns whose gains are known. Every pattern is generated here; ``measurements()`` gives the numbers the tests check.
"""

import math
import os
import warnings

import numpy as np
import pytest
from compas.data import json_dumps
from compas.data import json_loads

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import EnergyMap
from compas_acoustics import Mono
from compas_acoustics import RayField
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.defaults import Defaults
from compas_acoustics.directivity import band_gains
from compas_acoustics.directivity import broadband_energy
from compas_acoustics.directivity import is_sofa
from compas_acoustics.directivity import orientation
from compas_acoustics.directivity import read_sofa
from compas_acoustics.directivity import to_pra
from compas_acoustics.room.geometry import SYNTHESIS_BANDS

FS = 48000
# Diffusing walls: the late field is then mixed, and the energy of a tail is the power its source radiates
WALL = AcousticMaterial("wall", [0.25, 0.28, 0.3, 0.32, 0.34, 0.36, 0.38], 0.9)
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
# How omnidirectional the pattern of ``banded_irs`` is in each band of SYNTHESIS_BANDS: a loudspeaker, which beams
# more the higher the frequency
OMNI_SHARE = (1.0, 1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
# The points of the patterns the proof tests measure
GRID = 2000


# ---------------------------------------------------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------------------------------------------------


def fibonacci(n: int) -> np.ndarray:
    """``n`` unit vectors (n, 3) on a Fibonacci lattice of the sphere."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def omni(v):
    return np.ones(len(v))


def cardioid(v):
    return 0.5 + 0.5 * v[:, 0]


def lopsided(v):
    """Front 0.9, back 0.1, left 0.65, right 0.35, up 0.4, down 0.6: no two axes alike."""
    return 0.5 + 0.4 * v[:, 0] + 0.15 * v[:, 1] - 0.1 * v[:, 2]


LOPSIDED_MEAN_POWER = 0.5**2 + (0.4**2 + 0.15**2 + 0.1**2) / 3.0


def impulses(gains, taps: int = 16) -> np.ndarray:
    """One impulse response per gain, (n, taps): the gain at sample 0."""
    irs = np.zeros((len(gains), taps))
    irs[:, 0] = gains
    return irs


def _banded_magnitude(freqs, share):
    """The magnitude over ``freqs`` of a response whose omnidirectional share is ``OMNI_SHARE`` at the band centres,
    interpolated over log frequency and held outside them."""
    return np.interp(np.log2(np.maximum(freqs, 1.0)), np.log2(SYNTHESIS_BANDS), share)


def banded_irs(v, taps: int = 256, fs: int = FS) -> np.ndarray:
    """Linear-phase responses (n, taps) of the pattern ``a(f) + (1 - a(f)) (0.5 + 0.5 x)``: omnidirectional at low
    frequencies, a cardioid at 8 kHz."""
    freqs = np.fft.rfftfreq(taps, 1.0 / fs)
    a = _banded_magnitude(freqs, OMNI_SHARE)
    magnitude = a[np.newaxis, :] + (1.0 - a[np.newaxis, :]) * cardioid(v)[:, np.newaxis]
    return np.roll(np.fft.irfft(magnitude, n=taps, axis=1), taps // 2, axis=1) * np.hanning(taps + 2)[1:-1]


def banded_gain(x: float, band: int, fs: int = FS, mean_power: bool = False) -> float:
    """What ``banded_irs`` radiates in octave ``band`` of SYNTHESIS_BANDS towards a direction of cosine ``x`` to its
    axis: the root mean square of the designed magnitude over the octave; with ``mean_power`` the mean over the sphere
    of its square instead."""
    centre = SYNTHESIS_BANDS[band]
    freqs = np.linspace(centre / math.sqrt(2.0), centre * math.sqrt(2.0), 400, endpoint=False)
    a = _banded_magnitude(freqs, OMNI_SHARE)
    if mean_power:
        # of (c + d u)^2 over u in [-1, 1], with c = a + (1 - a) / 2 and d = (1 - a) / 2
        c, d = a + (1.0 - a) / 2.0, (1.0 - a) / 2.0
        return float(np.mean(c**2 + d**2 / 3.0))
    return float(np.sqrt(np.mean((a + (1.0 - a) * (0.5 + 0.5 * x)) ** 2)))


def write_sofa(path, directions, irs, fs: int = FS, spherical: bool = False, convention: str = "GeneralFIR") -> str:
    """A SOFA file of one measurement of a source: ``irs`` (n, taps) at the receiver ``directions`` (n, 3)."""
    import sofar

    sofa = sofar.Sofa(convention)
    sofa.Data_IR = np.asarray(irs, dtype=float)[np.newaxis]
    sofa.Data_SamplingRate = float(fs)
    sofa.Data_Delay = np.zeros((1, len(directions)))
    if spherical:
        azimuth = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
        elevation = np.degrees(np.arcsin(directions[:, 2]))
        sofa.ReceiverPosition = np.stack([azimuth, elevation, np.full(len(azimuth), 2.0)], axis=1)
        sofa.ReceiverPosition_Type = "spherical"
        sofa.ReceiverPosition_Units = "degree, degree, metre"
    else:
        sofa.ReceiverPosition = 2.0 * np.asarray(directions, dtype=float)
    sofar.write_sofa(str(path), sofa, compression=1)
    return str(path)


def pattern_file(path, pattern, n: int = GRID, **kwargs) -> str:
    v = fibonacci(n)
    return write_sofa(path, v, impulses(pattern(v)), **kwargs)


def pattern_object(pattern, n: int = GRID, facing=(1, 0, 0), fs: int = FS, taps: int = 512, delay: int = 0):
    """A pyroomacoustics ``MeasuredDirectivity`` of ``pattern`` facing ``facing``, its impulses at sample ``delay``;
    pyroomacoustics needs 256 samples or more to build one at 48 kHz."""
    import pyroomacoustics as pra
    from pyroomacoustics.directivities import MeasuredDirectivity

    v = fibonacci(n)
    irs = np.roll(impulses(pattern(v), taps), delay, axis=1)
    return MeasuredDirectivity(orientation(facing), pra.doa.GridSphere(cartesian_points=v.T), irs, fs)


# ---------------------------------------------------------------------------------------------------------------------
# Scenes and readings
# ---------------------------------------------------------------------------------------------------------------------

SOURCE = (4.0, 4.0, 1.5)


def on_grid(angle: float) -> np.ndarray:
    """The direction in the room of the point of the ``GRID`` point lattice nearest ``angle`` degrees off the axis
    of a pattern facing +y, in the horizontal plane."""
    v = fibonacci(GRID)
    # facing +y: the pattern's x is the room's y, its y the room's -x
    room = np.stack([-v[:, 1], v[:, 0], v[:, 2]], axis=1)
    return room[np.argmax(room @ [math.sin(math.radians(angle)), math.cos(math.radians(angle)), 0.0])]


# 3 m from a source facing +y, on its axis and 60, 90 and 150 degrees off it, each along a measured direction: what
# the nearest measured direction adds off them is test_a_direction_between_measured_ones_takes_the_nearest's
RECEIVERS = tuple(tuple(np.add(SOURCE, 3.0 * on_grid(angle))) for angle in (0.0, 60.0, 90.0, 150.0))


def scene(directivity=None, direction=(0, 1, 0), receivers=RECEIVERS, source=SOURCE, dims=(10.0, 8.0, 4.0)) -> Scene:
    s = Scene("directivity")
    s.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(*dims, materials=WALL))
    s.add_source(Source("source", *source, directivity=directivity, direction=list(direction)))
    for i, position in enumerate(receivers):
        s.add_receiver(Receiver(f"r{i}", *position))
    return s


def simulate(sc: Scene, method) -> list:
    """The raw responses of ``sc`` in the order of its receivers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rirs = sc.simulate(method)
    by_name = {ir.receiver.name: np.asarray(ir.denormalized(), dtype=float) for ir in rirs.values()}
    return [by_name[receiver.name] for receiver in sc.receivers]


def mono(sc: Scene, **settings) -> list:
    return simulate(sc, Mono(**settings))


def db(ratio) -> float:
    return float(10.0 * np.log10(ratio))


def energy(x) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def band_energy(x, fs: int = FS) -> np.ndarray:
    """The energy of ``x`` in each octave of SYNTHESIS_BANDS."""
    # one long transform, so that responses of different lengths are read on the same frequencies
    n_fft = max(1 << 16, 1 << int(np.ceil(np.log2(len(x)))))
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    return np.array([power[(freqs >= f / math.sqrt(2.0)) & (freqs < f * math.sqrt(2.0))].sum() for f in SYNTHESIS_BANDS])


def decay_times(x, fs: int = FS) -> tuple:
    """``(EDT, T30)`` in seconds from the backward integrated response (ISO 3382-1)."""
    decay = np.cumsum(x[::-1] ** 2)[::-1]
    level = 10.0 * np.log10(decay / decay[0])
    t = np.arange(len(x)) / fs

    def fitted(start, end):
        inside = (level <= start) & (level >= end)
        return -60.0 / np.polyfit(t[inside], level[inside], 1)[0]

    return float(fitted(0.0, -10.0)), float(fitted(-5.0, -35.0))


RAYS = dict(image_source_order=2, n_rays=20000, duration=0.7, seed=7)
# the tail of a response: well after the image sources of RAYS, whose paths are under 0.1 s long in this room
TAIL = slice(int(0.25 * FS), None)

_MEASURED = {}


def measurements(tmp_path) -> dict:
    """Every number the proof tests check, simulated once per session: ``{label: (reference, result)}`` or lists of
    them."""
    if _MEASURED:
        return _MEASURED
    m = _MEASURED
    ism = dict(image_source_order=3, ray_tracing=False)
    direct = dict(image_source_order=0, ray_tracing=False)

    # 1. omnidirectional
    omni_file = pattern_file(tmp_path / "omni.sofa", omni, n=200)
    builtin, measured = mono(scene(), **ism), mono(scene(omni_file), **ism)
    n = min(len(builtin[0]), len(measured[0]))
    m["omni ism peak"] = (0.0, float(np.max(np.abs(builtin[0][:n] - measured[0][:n])) / np.max(np.abs(builtin[0]))))
    m["omni ism energy"] = (0.0, db(energy(measured[0]) / energy(builtin[0])))
    builtin_rt, measured_rt = mono(scene(), **RAYS), mono(scene(omni_file), **RAYS)
    m["omni tail energy"] = (0.0, db(energy(measured_rt[0][TAIL]) / energy(builtin_rt[0][TAIL])))

    # 2. cardioid, image sources
    cardioid_file = pattern_file(tmp_path / "cardioid.sofa", cardioid)
    named, measured = mono(scene("cardioid"), **direct), mono(scene(cardioid_file), **direct)
    m["cardioid direct"] = [(db(energy(a)), db(energy(b))) for a, b in zip(named, measured)]
    named, measured = mono(scene("cardioid"), **ism), mono(scene(cardioid_file), **ism)
    m["cardioid total"] = [(db(energy(a)), db(energy(b))) for a, b in zip(named, measured)]

    # 3. cardioid, ray tracing
    named_rt, measured_rt = mono(scene("cardioid"), **RAYS), mono(scene(cardioid_file), **RAYS)
    m["cardioid edt"] = [(decay_times(a)[0], decay_times(b)[0]) for a, b in zip(named_rt, measured_rt)]
    m["cardioid t30"] = [(decay_times(a)[1], decay_times(b)[1]) for a, b in zip(named_rt, measured_rt)]

    # 7. the tail's energy against the pattern's mean power
    lopsided_file = pattern_file(tmp_path / "lopsided.sofa", lopsided)
    lopsided_rt = mono(scene(lopsided_file), **RAYS)
    m["tail mean power"] = [
        (db(1.0 / 3.0), db(energy(named_rt[0][TAIL]) / energy(builtin_rt[0][TAIL]))),
        (db(1.0 / 3.0), db(energy(measured_rt[0][TAIL]) / energy(builtin_rt[0][TAIL]))),
        (db(LOPSIDED_MEAN_POWER), db(energy(lopsided_rt[0][TAIL]) / energy(builtin_rt[0][TAIL]))),
    ]
    v = fibonacci(GRID)
    banded_file = write_sofa(tmp_path / "banded.sofa", v, banded_irs(v))
    banded_rt = mono(scene(banded_file), **RAYS)
    # tapered, so that the tail's start does not leak the lower bands into the weaker upper ones
    taper = np.hanning(len(builtin_rt[0][TAIL]))
    ratio = band_energy(banded_rt[0][TAIL] * taper) / band_energy(builtin_rt[0][TAIL] * taper)
    m["tail mean power per band"] = [(db(banded_gain(0.0, b, mean_power=True)), db(ratio[b])) for b in range(1, len(SYNTHESIS_BANDS))]

    # 5. per-band gains: read from the pattern, and heard in the direct sound
    pattern = to_pra(banded_file, (0, 1, 0), FS)
    cosines = [float(np.dot(np.subtract(r, SOURCE), (0, 1, 0)) / np.linalg.norm(np.subtract(r, SOURCE))) for r in RECEIVERS]
    gains = band_gains(pattern, np.subtract(RECEIVERS, SOURCE).T)
    m["band gains"] = [(db(banded_gain(x, b) ** 2), db(gains[i, b] ** 2)) for i, x in enumerate(cosines) for b in range(len(SYNTHESIS_BANDS))]
    builtin, measured = mono(scene(), **direct), mono(scene(banded_file), **direct)
    m["band gains direct sound"] = [
        (db(banded_gain(x, b) ** 2), db(band_energy(measured[i])[b] / band_energy(builtin[i])[b])) for i, x in enumerate(cosines) for b in range(1, len(SYNTHESIS_BANDS))
    ]
    return m


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    return measurements(tmp_path_factory.mktemp("patterns"))


def worst(pairs) -> float:
    """The largest difference between result and reference of ``pairs``."""
    pairs = [pairs] if isinstance(pairs, tuple) else pairs
    return max(abs(result - reference) for reference, result in pairs)


# ---------------------------------------------------------------------------------------------------------------------
# The proof: measured patterns against the named ones and against known gains
# ---------------------------------------------------------------------------------------------------------------------


def test_a_measured_omnidirectional_pattern_is_the_omnidirectional_source(measured):
    # pyroomacoustics renders a measured pattern through its impulse-response path (attenuation filters convolved in
    # single precision), not the octave-band path of a source without one: 1.9e-4 of the peak is what the two agree to
    assert measured["omni ism peak"][1] < 5e-4
    assert abs(measured["omni ism energy"][1]) < 0.01
    # the rays of a unit impulse carry 1 in every band, as those of a source without a pattern
    assert abs(measured["omni tail energy"][1]) < 0.001


def test_a_sampled_cardioid_is_the_named_cardioid_in_the_image_sources(measured):
    assert worst(measured["cardioid direct"]) < 0.1
    assert worst(measured["cardioid total"]) < 0.1


def test_a_sampled_cardioid_decays_as_the_named_cardioid_with_ray_tracing(measured):
    assert max(abs(b - a) / a for a, b in measured["cardioid edt"]) < 0.02
    assert max(abs(b - a) / a for a, b in measured["cardioid t30"]) < 0.02


def orientation_levels(tmp_path) -> list:
    """``(expected dB, simulated dB)`` of the direct sound of the lopsided pattern at a receiver on each axis, for the
    source facing each axis."""
    # the six axes are measured directions, whichever axis the pattern faces
    v = np.vstack([fibonacci(GRID), np.array(list(AXES.values()), dtype=float)])
    file = write_sofa(tmp_path / "lopsided_axes.sofa", v, impulses(lopsided(v)))
    centre = np.array([5.0, 4.0, 3.0])
    receivers = [tuple(centre + 1.5 * np.array(axis)) for axis in AXES.values()]
    reference = mono(scene(None, receivers=receivers, source=centre, dims=(10.0, 8.0, 6.0)), image_source_order=0, ray_tracing=False)
    rows = []
    for facing in AXES.values():
        # the pattern's frame in the room: x along the facing, z kept in the vertical plane through it, no roll
        if facing[2] == 0:
            x, z = np.array(facing, dtype=float), np.array([0.0, 0.0, 1.0])
        else:
            x, z = np.array(facing, dtype=float), np.array([-float(facing[2]), 0.0, 0.0])
        y = np.cross(z, x)
        turned = mono(scene(file, direction=facing, receivers=receivers, source=centre, dims=(10.0, 8.0, 6.0)), image_source_order=0, ray_tracing=False)
        for axis, heard, free in zip(AXES.values(), turned, reference):
            local = np.array([[np.dot(axis, x), np.dot(axis, y), np.dot(axis, z)]])
            rows.append((db(lopsided(local)[0] ** 2), db(energy(heard) / energy(free))))
    return rows


def test_a_pattern_turns_with_the_direction_of_its_source(tmp_path):
    rows = orientation_levels(tmp_path)
    assert len(rows) == 36
    # front 0.9, back 0.1, left 0.65, right 0.35, up 0.4, down 0.6 of the pattern, wherever the source faces: a
    # pattern turned the wrong way is 3.7 dB off or more
    assert worst(rows) < 1.0


def test_the_gains_of_a_measured_pattern_follow_its_spectrum_in_every_band(measured):
    assert worst(measured["band gains"]) < 0.5
    assert worst(measured["band gains direct sound"]) < 0.5


def test_the_ray_traced_tail_has_the_mean_power_of_the_pattern(measured):
    assert worst(measured["tail mean power"]) < 0.5
    assert worst(measured["tail mean power per band"]) < 0.5


def hybrid_early_bands(tmp_path) -> list:
    """``(named dB, measured dB)`` of the first 50 ms of the omnidirectional channel per octave band and receiver."""
    from compas_acoustics.simulation_methods import Ambisonics

    file = pattern_file(tmp_path / "cardioid_hybrid.sofa", cardioid)
    settings = dict(image_source_order=2, n_rays=20000, duration=0.6, seed=7, normalize=False)
    named = simulate(scene("cardioid"), Ambisonics(**settings))
    turned = simulate(scene(file), Ambisonics(**settings))
    early = slice(0, int(0.05 * FS))
    return [(db(a), db(b)) for x, y in zip(named, turned) for a, b in zip(band_energy(x[early, 0])[1:], band_energy(y[early, 0])[1:])]


def test_the_hybrid_hears_a_sampled_cardioid_as_the_named_cardioid(tmp_path):
    pytest.importorskip("pyFDN")
    pytest.importorskip("spharpy")
    assert worst(hybrid_early_bands(tmp_path)) < 0.5


def energy_map_levels(tmp_path) -> list:
    """``(named dB, measured dB)`` of the map of a cardioid at each point and band."""
    file = pattern_file(tmp_path / "cardioid_map.sofa", cardioid, n=5000)
    points = [[1.0 + 1.0 * i, 1.0 + 1.0 * j, 1.2] for i in range(8) for j in range(6)]
    settings = dict(n_rays=20000, duration=0.6, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        named = EnergyMap.from_scene(scene("cardioid"), points, **settings).spl()
        turned = EnergyMap.from_scene(scene(file), points, **settings).spl()
    return list(zip(named.ravel().tolist(), turned.ravel().tolist()))


def test_an_energy_map_takes_a_measured_pattern(tmp_path):
    rows = energy_map_levels(tmp_path)
    assert len(rows) == 48 * len(Defaults().DEFAULT_FREQUENCY_BANDS)
    assert worst(rows) < 0.5


def test_an_energy_map_takes_a_pattern_with_a_spectrum(tmp_path):
    v = fibonacci(1000)
    file = write_sofa(tmp_path / "banded.sofa", v, banded_irs(v))
    # in front of and behind the source, 2 m away: the direct sound carries the level there
    points = [[4.0, 6.0, 1.5], [4.0, 2.0, 1.5]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        levels = EnergyMap.from_scene(scene(file), points, n_rays=20000, duration=0.6, seed=7).spl()
    bands = [float(f) for f in Defaults().DEFAULT_FREQUENCY_BANDS]
    front_to_back = levels[0] - levels[1]
    # omnidirectional at 125 Hz, a cardioid at 8 kHz
    assert abs(front_to_back[bands.index(125.0)]) < 0.5
    assert front_to_back[bands.index(8000.0)] > 6.0
    assert np.all(np.diff(front_to_back) > -0.5)


def ray_field_shares(tmp_path) -> list:
    """``(named, measured)`` share of a cardioid's rays in the front hemisphere, on the sphere and in a cone."""
    file = pattern_file(tmp_path / "cardioid_rays.sofa", cardioid, n=2000)

    def front(directivity, **cone):
        field = RayField.from_scene(scene(directivity), n_rays=2000, max_reflection_order=1, **cone)
        cosines = [np.dot(list(ray.direction), (0, 1, 0)) / np.linalg.norm(list(ray.direction)) for ray in field]
        return float(np.mean(np.array(cosines) > 0.0))

    cone = dict(direction=(1, 0, 0), angle=60.0)
    return [(front("cardioid"), front(file)), (front("cardioid", **cone), front(file, **cone))]


def test_a_ray_field_follows_a_measured_pattern(tmp_path):
    (named, turned), (named_cone, turned_cone) = ray_field_shares(tmp_path)
    # 7/8 of a cardioid's energy leaves into its front hemisphere
    assert named == pytest.approx(0.875, abs=0.01)
    assert turned == pytest.approx(0.875, abs=0.01)
    assert turned_cone == pytest.approx(named_cone, abs=0.02)


# ---------------------------------------------------------------------------------------------------------------------
# Sampling rate, the grid, and the file
# ---------------------------------------------------------------------------------------------------------------------


def test_a_pattern_measured_at_another_sampling_rate_is_resampled(tmp_path):
    v = fibonacci(1000)
    for fs in (44100, 96000):
        # as long in seconds as at 48 kHz, so that the spectrum is drawn as finely
        irs = banded_irs(v, taps=2 * round(128 * fs / FS), fs=fs)
        pattern = to_pra(write_sofa(tmp_path / f"banded_{fs}.sofa", v, irs, fs=fs), (1, 0, 0), FS)
        assert pattern.fs == FS
        gains = band_gains(pattern, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).T)
        expected = [[banded_gain(x, b) for b in range(len(SYNTHESIS_BANDS))] for x in (1.0, 0.0, -1.0)]
        # on a 1000 point grid the nearest direction is within 3.6 degrees
        assert np.max(np.abs(20.0 * np.log10(gains / expected))) < 0.5
    given = pattern_object(cardioid, fs=44100, delay=64)
    rebuilt = to_pra(given, (0, 0, 1), FS)
    assert rebuilt.fs == FS and given.fs == 44100
    # an object keeps its own orientation, +x here, whatever the direction
    assert band_gains(rebuilt, np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]).T)[:, 4] == pytest.approx([1.0, 0.0], abs=0.02)
    # the resampling filter is zero-phase, to add no delay: an impulse at the first sample loses the half of it that
    # would come before, 0.36 dB from 44.1 kHz
    cut = band_gains(to_pra(pattern_object(cardioid, fs=44100), (0, 0, 1), FS), np.array([[1.0, 0.0, 0.0]]).T)[0, 4]
    assert 20.0 * np.log10(cut) == pytest.approx(-0.36, abs=0.05)


def test_a_simulation_at_another_sampling_rate_than_the_file_runs(tmp_path):
    v = fibonacci(200)
    # the impulse in the middle of the response: the resampling filter rings on both sides of it
    irs = np.roll(impulses(omni(v), taps=64), 32, axis=1)
    file = write_sofa(tmp_path / "omni_44100.sofa", v, irs, fs=44100)
    builtin, turned = mono(scene(), image_source_order=1, ray_tracing=False), mono(scene(file), image_source_order=1, ray_tracing=False)
    ratio = band_energy(turned[0]) / band_energy(builtin[0])
    assert np.max(np.abs(10.0 * np.log10(ratio[1:]))) < 0.1


def test_a_direction_between_measured_ones_takes_the_nearest():
    coarse, fine = pattern_object(cardioid, n=100), pattern_object(cardioid, n=5000)
    directions = fibonacci(333)
    expected = cardioid(directions)
    for pattern, grid, tolerance in ((coarse, fibonacci(100), 0.12), (fine, fibonacci(5000), 0.02)):
        pattern = to_pra(pattern, (1, 0, 0), FS)
        gains = band_gains(pattern, directions.T)[:, 4]
        nearest = np.argmax(directions @ grid.T, axis=1)
        assert gains == pytest.approx(cardioid(grid)[nearest], abs=1e-9)
        # no interpolation: the error is the pattern's change over half the grid's spacing
        assert np.max(np.abs(gains - expected)) < tolerance
    assert broadband_energy(to_pra(fine, (1, 0, 0), FS), directions.T) == pytest.approx(expected**2, abs=0.03)


def test_a_file_with_spherical_positions_reads_as_one_with_cartesian_positions(tmp_path):
    v = fibonacci(300)
    cartesian = read_sofa(write_sofa(tmp_path / "cartesian.sofa", v, impulses(lopsided(v))))
    spherical = read_sofa(write_sofa(tmp_path / "spherical.sofa", v, impulses(lopsided(v)), spherical=True))
    assert cartesian[1] == spherical[1] == FS
    assert cartesian[2] == pytest.approx(v, abs=1e-12) and spherical[2] == pytest.approx(v, abs=1e-12)
    assert np.array_equal(cartesian[0], spherical[0])


def test_a_file_that_is_no_source_directivity_says_why(tmp_path):
    import sofar

    with pytest.raises(ValueError, match="does not exist"):
        read_sofa(tmp_path / "missing.sofa")
    junk = tmp_path / "junk.sofa"
    junk.write_bytes(b"not a SOFA file")
    with pytest.raises(ValueError, match="cannot be read as a SOFA file"):
        read_sofa(junk)
    # the package's own HRIR set: two receivers (the ears), one measurement per direction
    hrirs = os.path.join(str(Defaults().HRTF_LIBRARY_PATH), "KU100_HRIR_L2702.sofa")
    with pytest.raises(ValueError, match="describes a receiver, not a source"):
        read_sofa(hrirs)
    with pytest.raises(ValueError, match="describes a receiver, not a source"):
        mono(scene(hrirs), image_source_order=0, ray_tracing=False)
    transfer = sofar.Sofa("GeneralTF")
    sofar.write_sofa(str(tmp_path / "transfer.sofa"), transfer)
    with pytest.raises(ValueError, match="holds 'TF' data"):
        read_sofa(tmp_path / "transfer.sofa")
    several = sofar.Sofa("GeneralFIR")
    several.Data_IR = np.zeros((3, 6, 8))
    several.Data_Delay = np.zeros((3, 6))
    several.ReceiverPosition = fibonacci(6)
    sofar.write_sofa(str(tmp_path / "several.sofa"), several)
    with pytest.raises(ValueError, match="holds 3 measurements"):
        read_sofa(tmp_path / "several.sofa")


def test_what_is_neither_a_name_a_file_nor_a_pattern_is_refused():
    with pytest.raises(ValueError, match="'Cardioid' is not supported"):
        mono(scene("Cardioid"), image_source_order=0, ray_tracing=False)
    with pytest.raises(ValueError, match="is not supported"):
        mono(scene(object()), image_source_order=0, ray_tracing=False)
    with pytest.raises(ValueError, match="is not supported"):
        RayField.from_scene(scene(object()), n_rays=10, max_reflection_order=1)


# ---------------------------------------------------------------------------------------------------------------------
# The named patterns are as before
# ---------------------------------------------------------------------------------------------------------------------


def test_a_named_pattern_is_the_first_order_pattern_it_was():
    import pyroomacoustics as pra

    from compas_acoustics.room.pra import CARDIOID_P
    from compas_acoustics.room.pra import source_to_pra

    assert source_to_pra(Source("s", 0, 0, 0)).directivity is None
    for name, p in CARDIOID_P.items():
        if name == "omnidirectional":
            continue
        pattern = source_to_pra(Source("s", 0, 0, 0, directivity=name, direction=[0.0, 1.0, 0.0]), FS).directivity
        assert type(pattern) is pra.CardioidFamily and not pattern.is_impulse_response
        v = fibonacci(50)
        # one gain for every band, where a measured pattern has one per band
        assert band_gains(pattern, v.T).shape == (50, 1)
        assert band_gains(pattern, v.T)[:, 0] == pytest.approx(p + (1.0 - p) * v[:, 1], abs=1e-12)


def test_a_pyroomacoustics_first_order_pattern_gives_the_responses_of_its_name():
    import pyroomacoustics as pra

    from compas_acoustics.room.pra import vector_to_pra

    given = pra.CardioidFamily(orientation=vector_to_pra(Source("s", 0, 0, 0, direction=[0.0, 1.0, 0.0]).direction), p=0.5, gain=1.0)
    for settings in (dict(image_source_order=2, ray_tracing=False), dict(image_source_order=1, n_rays=5000, duration=0.3, seed=3)):
        named, turned = mono(scene("cardioid"), **settings), mono(scene(given, direction=(1, 0, 0)), **settings)
        assert all(np.array_equal(a, b) for a, b in zip(named, turned))


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation and the worker
# ---------------------------------------------------------------------------------------------------------------------


def test_a_name_and_a_file_are_serialised_and_an_object_is_not(tmp_path):
    file = pattern_file(tmp_path / "cardioid.sofa", cardioid, n=100)
    assert is_sofa(file) and is_sofa(tmp_path / "cardioid.SOFA") and not is_sofa("cardioid") and not is_sofa(None)
    for directivity in ("hypercardioid", file):
        source = json_loads(json_dumps(Source("s", 1.0, 2.0, 3.0, directivity=directivity, direction=[0.0, 1.0, 0.0])))
        assert source.directivity == directivity and list(source.direction) == [0.0, 1.0, 0.0]
    # a path object is kept as its string
    assert Source("s", 0, 0, 0, directivity=tmp_path / "cardioid.sofa").directivity == file
    with pytest.raises(ValueError, match="'s' has a directivity object .MeasuredDirectivity., which cannot be serialised"):
        json_dumps(Source("s", 0, 0, 0, directivity=pattern_object(cardioid, n=100)))


def test_a_scene_with_a_file_gives_the_same_responses_after_serialisation(tmp_path):
    file = pattern_file(tmp_path / "lopsided.sofa", lopsided, n=500)
    sc = scene(file)
    settings = dict(image_source_order=1, ray_tracing=False)
    assert all(np.array_equal(a, b) for a, b in zip(mono(sc, **settings), mono(json_loads(json_dumps(sc)), **settings)))


def test_the_worker_makes_a_source_with_a_file_and_refuses_anything_else(tmp_path):
    from compas_acoustics.worker import api

    file = pattern_file(tmp_path / "cardioid.sofa", cardioid, n=100)
    assert api.make_source("s", [0, 0, 1], [0, 1, 0], file).directivity == file
    assert api.make_source("s", [0, 0, 1], [0, 1, 0], "cardioid").directivity == "cardioid"
    for refused in ("Cardioid", "pattern.wav"):
        with pytest.raises(ValueError, match="'directivity' is not valid"):
            api.make_source("s", [0, 0, 1], [0, 1, 0], refused)


def test_a_saved_response_names_the_pattern_of_its_source(tmp_path):
    import json

    file = pattern_file(tmp_path / "cardioid.sofa", cardioid, n=100)
    for directivity, stored in ((file, file), (pattern_object(cardioid, n=100), "<MeasuredDirectivity>")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ir = next(iter(scene(directivity, receivers=RECEIVERS[:1]).simulate(Mono(image_source_order=0, ray_tracing=False)).values()))
        _, json_path = ir.to_wav(tmp_path / "response.wav")
        assert json.loads(json_path.read_text())["source"]["directivity"] == stored


def test_the_hybrid_warns_that_diffracted_paths_do_not_take_a_measured_pattern(tmp_path):
    pytest.importorskip("pyFDN")
    pytest.importorskip("spharpy")
    from compas_acoustics.simulation_methods import Ambisonics

    file = pattern_file(tmp_path / "cardioid.sofa", cardioid, n=200)
    settings = dict(image_source_order=1, n_rays=5000, duration=0.3, seed=7)
    with pytest.warns(UserWarning, match="measured directivity, which the diffracted paths do not take"):
        scene(file, receivers=RECEIVERS[:1]).simulate(Ambisonics(diffraction=True, **settings))
    for directivity, diffraction in ((file, False), ("cardioid", True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scene(directivity, receivers=RECEIVERS[:1]).simulate(Ambisonics(diffraction=diffraction, **settings))
        assert not [w for w in caught if "diffracted paths" in str(w.message)]
