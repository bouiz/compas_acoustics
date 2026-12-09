"""Source directivities: the first-order patterns by name, and measured ones from a SOFA file or a pyroomacoustics
object.

:attr:`compas_acoustics.Source.directivity` takes

- a name of :data:`~compas_acoustics.room.pra.CARDIOID_P` (``"omnidirectional"``, ``"cardioid"``, ...);
- the path of a SOFA file of a measured source (``"loudspeaker.sofa"``, :func:`read_sofa`);
- a ``pyroomacoustics.directivities.MeasuredDirectivity`` or ``CardioidFamily``, used with the orientation it
  carries: :attr:`Source.direction` does not turn it.

A measured pattern is a set of impulse responses, one per measured direction, and a direction between them takes
the response of the nearest (pyroomacoustics' rule; no interpolation). It is expected with a gain of 1 on its axis
and without a delay: its impulse responses filter every path that leaves the source, so a delay in them delays the
whole response. A pattern from a file faces :attr:`Source.direction`: its +x axis is turned there, and its +z axis
stays in the vertical plane through that direction (no roll).

Whatever the sampling rate of the measurement, the pattern is resampled to that of the simulation
(:func:`to_pra`).
"""

from __future__ import annotations

import math
import os

import numpy as np
from pyroomacoustics.directivities import MeasuredDirectivity

__all__ = ["is_sofa", "read_sofa", "orientation", "to_pra", "band_gains", "broadband_energy"]

# A pattern needs this many measured directions: the spherical Voronoi cells that weight them need four points
_MIN_DIRECTIONS = 4
# The shortest transform band_gains reads a measured pattern's spectrum from: four bins in the 62.5 Hz octave at 48 kHz
_MIN_FFT = 4096


def is_sofa(directivity) -> bool:
    """Whether ``directivity`` names a SOFA file (by its extension; the file is read when a method simulates)."""
    return isinstance(directivity, (str, os.PathLike)) and os.fspath(directivity).lower().endswith(".sofa")


def read_sofa(path) -> tuple[np.ndarray, int, np.ndarray]:
    """The measured pattern of a source in a SOFA file: ``(impulse responses (n, taps), sampling rate, unit
    directions (n, 3))``.

    The file holds one measurement of impulse responses (data type ``FIR``, as the ``GeneralFIR`` convention) at
    ``n >= 4`` receiver positions around the source, which is at the origin of the receivers' coordinates
    (``ReceiverPosition``, cartesian or spherical; x is the source's axis, z its up). A file of transfer functions,
    of several measurements, or of a receiver (an HRIR set has two receivers and one measurement per direction)
    raises a ``ValueError`` that says so.
    """
    import sofar

    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError(f"Directivity file '{path}' does not exist.")
    try:
        sofa = sofar.read_sofa(path, verify=False, verbose=False)
        convention = str(sofa.GLOBAL_SOFAConventions)
        data_type = str(sofa.GLOBAL_DataType)
    except Exception as error:
        raise ValueError(f"Directivity file '{path}' cannot be read as a SOFA file: {error}") from error
    if not data_type.startswith("FIR") or not hasattr(sofa, "Data_IR"):
        raise ValueError(f"Directivity file '{path}' ({convention}) holds '{data_type}' data: a source directivity is read from impulse responses (data type FIR).")
    irs = np.asarray(sofa.Data_IR, dtype=float)
    if irs.ndim != 3:
        raise ValueError(f"Directivity file '{path}' ({convention}): the impulse responses must be (measurements, receivers, samples), not {irs.shape}.")
    n_measurements, n_receivers, _ = irs.shape
    if n_receivers < _MIN_DIRECTIONS:
        raise ValueError(
            f"Directivity file '{path}' ({convention}) has {n_receivers} receiver position(s) and {n_measurements} measurement(s): it describes a "
            f"receiver, not a source. A source directivity has one measurement at {_MIN_DIRECTIONS} or more receiver positions around the source."
        )
    if n_measurements != 1:
        raise ValueError(
            f"Directivity file '{path}' ({convention}) holds {n_measurements} measurements: a source directivity is one. Build a "
            "pyroomacoustics MeasuredDirectivity from the one you need and give that."
        )
    directions = _unit_positions(sofa, path, n_receivers)
    return irs[0], int(round(float(np.atleast_1d(sofa.Data_SamplingRate)[0]))), directions


def _unit_positions(sofa, path: str, n_receivers: int) -> np.ndarray:
    """The receiver positions of ``sofa`` as unit vectors (n, 3)."""
    positions = np.asarray(sofa.ReceiverPosition, dtype=float)
    if positions.ndim == 3:
        positions = positions[..., 0]
    if positions.shape != (n_receivers, 3):
        raise ValueError(f"Directivity file '{path}': {n_receivers} receivers but positions of shape {positions.shape}.")
    kind = str(getattr(sofa, "ReceiverPosition_Type", "cartesian")).strip().lower()
    if kind == "spherical":
        # SOFA: azimuth and elevation in degrees, radius in metres
        units = str(getattr(sofa, "ReceiverPosition_Units", "degree, degree, metre")).lower()
        azimuth, elevation = positions[:, 0], positions[:, 1]
        if "degree" in units:
            azimuth, elevation = np.radians(azimuth), np.radians(elevation)
        positions = np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=1)
    elif kind != "cartesian":
        raise ValueError(f"Directivity file '{path}': receiver positions of type '{kind}' are not supported (cartesian or spherical).")
    norms = np.linalg.norm(positions, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError(f"Directivity file '{path}': a receiver position at the origin has no direction.")
    return positions / norms[:, np.newaxis]


def orientation(direction):
    """The ``pyroomacoustics.directivities.Rotation3D`` that turns +x to ``direction`` and keeps +z in the vertical
    plane through it (elevation about y, then azimuth about z)."""
    from pyroomacoustics.directivities import Rotation3D

    x, y, z = (float(v) for v in direction)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError("A source's 'direction' must be a non-zero vector.")
    azimuth = math.degrees(math.atan2(y, x))
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, z / norm))))
    return Rotation3D([-elevation, azimuth], rot_order="yz", degrees=True)


def _octave_rms(irs: np.ndarray, fs: float, bands) -> np.ndarray:
    """The root mean square of the magnitude spectrum of each impulse response (n, taps) over each octave of ``bands``
    (centres in Hz), (n, n_bands); 1 in every band for a unit impulse."""
    n_fft = max(_MIN_FFT, 1 << int(math.ceil(math.log2(irs.shape[1]))))
    power = np.abs(np.fft.rfft(irs, n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(fs))
    out = np.empty((irs.shape[0], len(bands)))
    for k, centre in enumerate(bands):
        inside = (freqs >= centre / math.sqrt(2.0)) & (freqs < centre * math.sqrt(2.0))
        if not np.any(inside):  # an octave above the Nyquist frequency: the nearest bin
            inside = np.abs(freqs - centre) == np.min(np.abs(freqs - centre))
        out[:, k] = np.sqrt(power[:, inside].mean(axis=1))
    return out


class _Measured(MeasuredDirectivity):
    """A pyroomacoustics ``MeasuredDirectivity`` whose ray energies per octave band are the mean of the squared
    magnitude spectrum over the band (:func:`_octave_rms`), so that a unit impulse radiates 1 in every band.

    pyroomacoustics 0.10 takes them from its octave filter bank, which gives a unit impulse 0.88 to 1.25 depending on
    its length, fails on fewer than 256 samples at 48 kHz and takes seconds per thousand directions.
    """

    def set_orientation(self, orientation):
        super().set_orientation(orientation)
        # what band_gains keeps per set of bands: the gains of every measured direction and the tree that finds one
        self._band_gains = {}

    def _compute_band_energies(self):
        from pyroomacoustics.acoustics import OctaveBandsFactory
        from pyroomacoustics.directivities.integration import robust_spherical_voronoi_areas
        from pyroomacoustics.parameters import constants

        # the octave bands of a room at this sampling rate, which the tracer gives each ray an energy for
        centres = OctaveBandsFactory(base_frequency=constants.get("octave_bands_base_freq"), fs=self.fs, n_fft=constants.get("octave_bands_n_fft")).centers
        self.areas = robust_spherical_voronoi_areas(self._original_grid.cartesian.T)
        self.energies = _octave_rms(np.asarray(self._irs, dtype=float), self.fs, centres) ** 2
        self.energy_per_direction = self.energies.sum(axis=-1)
        self.total_energy = np.sum(self.energies * self.areas[:, None])
        self.energies_coeff_deterministic = self.energies
        share = (self.energy_per_direction / self.total_energy)[:, None]
        self.energies_coeff_random = np.divide(self.energies, share, out=np.zeros_like(self.energies), where=share > 0.0)


def _measured(rotation, grid, irs, fs_measured: int, fs: int) -> _Measured:
    """A measured directivity at ``fs`` on the package's octave grid, which its ray energies are computed on when it
    is built."""
    from compas_acoustics.room.geometry import pra_octave_grid

    irs = np.asarray(irs, dtype=float)
    if int(fs_measured) != int(fs):
        from scipy.signal import resample_poly

        # A zero-phase polyphase filter, which adds no delay; it keeps the waveform, so the samples are scaled by the
        # ratio of the rates to keep the frequency response instead, up to the lower Nyquist frequency
        divisor = math.gcd(int(fs), int(fs_measured))
        irs = resample_poly(irs, int(fs) // divisor, int(fs_measured) // divisor, axis=-1) * (float(fs_measured) / float(fs))
    with pra_octave_grid():
        return _Measured(rotation, grid, irs, int(fs))


def to_pra(directivity, direction, fs: int):
    """The pyroomacoustics directivity of a source's ``directivity`` at the sampling rate ``fs``; None when
    omnidirectional.

    A name of :data:`~compas_acoustics.room.pra.CARDIOID_P` and a SOFA path face ``direction``. A measured pattern,
    from a file or given as a pyroomacoustics ``MeasuredDirectivity``, is rebuilt at ``fs`` and on the package's
    octave grid; a given object keeps its own orientation.
    """
    import pyroomacoustics as pra
    from compas.geometry import Vector

    from compas_acoustics.room.pra import CARDIOID_P
    from compas_acoustics.room.pra import vector_to_pra

    if directivity is None or (isinstance(directivity, str) and directivity == "omnidirectional"):
        return None
    if isinstance(directivity, str) and directivity in CARDIOID_P:
        return pra.CardioidFamily(orientation=vector_to_pra(Vector(*direction)), p=CARDIOID_P[directivity], gain=1.0)
    if is_sofa(directivity):
        irs, fs_measured, directions = read_sofa(directivity)
        return _measured(orientation(direction), pra.doa.GridSphere(cartesian_points=directions.T), irs, fs_measured, fs)
    if isinstance(directivity, MeasuredDirectivity):
        return _measured(directivity._orientation, directivity._original_grid, directivity._irs, directivity.fs, fs)
    if isinstance(directivity, pra.directivities.CardioidFamily):
        return directivity
    if isinstance(directivity, str):
        raise ValueError(f"Directivity '{directivity}' is not supported: give one of {sorted(CARDIOID_P)}, the path of a .sofa file or a pyroomacoustics directivity.")
    raise ValueError(f"Directivity {directivity!r} is not supported: give a pattern name, the path of a .sofa file, or a pyroomacoustics MeasuredDirectivity or CardioidFamily.")


def _unit(directions) -> np.ndarray:
    directions = np.asarray(directions, dtype=float).reshape(3, -1)
    return directions / np.linalg.norm(directions, axis=0)


def _towards(directivity, unit: np.ndarray) -> np.ndarray:
    """The response of a pyroomacoustics directivity towards the unit vectors (3, M): (M,) gains, or (M, taps)."""
    azimuth = np.arctan2(unit[1], unit[0])
    colatitude = np.arccos(np.clip(unit[2], -1.0, 1.0))
    return np.asarray(directivity.get_response(azimuth=azimuth, colatitude=colatitude, degrees=False), dtype=float)


def band_gains(directivity, directions, bands=None) -> np.ndarray:
    """The amplitude of a pyroomacoustics ``directivity`` towards each of ``directions`` (3, M): (M, 1) for a
    broadband pattern, (M, n_bands) for a measured one.

    A measured pattern gives the root mean square of its magnitude spectrum over each octave of ``bands`` (centres in
    Hz, default :data:`~compas_acoustics.room.geometry.SYNTHESIS_BANDS`), of the measured direction nearest each
    direction. None gives ones.
    """
    unit = _unit(directions)
    if directivity is None:
        return np.ones((unit.shape[1], 1))
    if not getattr(directivity, "is_impulse_response", False):
        return _towards(directivity, unit).reshape(-1, 1)
    from scipy.spatial import cKDTree

    if bands is None:
        from compas_acoustics.room.geometry import SYNTHESIS_BANDS

        bands = SYNTHESIS_BANDS
    # once per measured direction, then the nearest of them, as the pattern itself answers; a pattern of to_pra keeps
    # them for the next source-receiver pair
    kept = getattr(directivity, "_band_gains", {})
    key = tuple(float(f) for f in bands)
    if key not in kept:
        measured = np.asarray(directivity.get_direction_vectors(), dtype=float)
        gains = _octave_rms(np.asarray(directivity.get_response_cartesian(measured), dtype=float), directivity.fs, bands)
        kept[key] = (gains, cKDTree(measured))
    gains, tree = kept[key]
    _, nearest = tree.query(unit.T)
    return gains[nearest]


def broadband_energy(directivity, directions) -> np.ndarray:
    """The energy a pyroomacoustics ``directivity`` radiates towards each of ``directions`` (3, M), (M,): the squared
    gain of a broadband pattern, the summed squares of a measured one's impulse response. None gives ones."""
    unit = _unit(directions)
    if directivity is None:
        return np.ones(unit.shape[1])
    response = _towards(directivity, unit)
    if getattr(directivity, "is_impulse_response", False):
        return np.sum(response.reshape(unit.shape[1], -1) ** 2, axis=1)
    return response.reshape(-1) ** 2
