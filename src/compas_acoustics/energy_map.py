"""The sound pressure level of a scene's sources over many points.

Per point, the energy per octave band and time bin of the direct sound and the specular part of the image sources
up to ``image_source_order``, and of the rays: the specular part from that order on and the scattered part of
every order. The bins are the ray tracer's, 4 ms in whole samples. Each source is weighted by its level at 1 m
(:attr:`compas_acoustics.Source.spl`). No impulse response is synthesised.
"""

from __future__ import annotations

import math
import numbers
import warnings

import numpy as np
from compas.data import Data
from scipy.spatial import cKDTree

from compas_acoustics.defaults import Defaults
from compas_acoustics.defaults import _PackageDtype

__all__ = ["EnergyMap", "map_rays"]


def map_rays(volume: float, duration: float) -> int:
    """Rays per source for about 16000 detections per receiver over the response, within 20000 and 250000.

    In a diffuse field a ray of length ``c T`` crosses a sphere of radius ``r`` about ``c T pi r^2 / V`` times
    (Vorlaender 2008, Eq. 11.12, with the response length as ``T``); ``r`` is 0.5 m, the tracer's receiver radius.
    The target and the limits are the package's choice.
    """
    c = Defaults().DEFAULT_SPEED_OF_SOUND
    n = math.ceil(16000 * volume / (math.pi * 0.5**2 * c * duration))
    return int(min(max(n, 20000), 250000))


class EnergyMap(_PackageDtype, Data):
    """The energy of a scene's sources at many points, per octave band and time bin.

    Scaled so that ``10 log10`` of the sum over the bins is the level in dB re 20 uPa of sources radiating
    :attr:`compas_acoustics.Source.spl` (:meth:`spl`).

    Parameters
    ----------
    points : array-like
        The points, (n, 3).
    inside : array-like
        Whether each point is in the air of the room, (n,); the others hold no energy and read NaN.
    bands : array-like
        The octave bands' centres in Hz, (b,).
    bin_size : float
        The length of a time bin in seconds; bin ``k`` starts ``k * bin_size`` after the emission.
    energy : array-like
        (n, b, bins).
    name : str, optional
    """

    def __init__(self, points, inside, bands, bin_size, energy, name=None):
        super().__init__(name=name)
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.inside = np.asarray(inside, dtype=bool).reshape(-1)
        self.bands = np.asarray(bands, dtype=float).reshape(-1)
        self.bin_size = float(bin_size)
        self.energy = np.asarray(energy, dtype=float).reshape(len(self.points), len(self.bands), -1)

    @property
    def __data__(self):
        return {
            "points": self.points.tolist(),
            "inside": [bool(v) for v in self.inside],
            "bands": self.bands.tolist(),
            "bin_size": self.bin_size,
            "energy": self.energy.tolist(),
        }

    @classmethod
    def __from_data__(cls, data):
        return cls(data["points"], data["inside"], data["bands"], data["bin_size"], data["energy"])

    def spl(self) -> np.ndarray:
        """The sound pressure level per point and band, (n, b), in dB; NaN outside the room."""
        with np.errstate(divide="ignore"):
            levels = 10.0 * np.log10(self.energy.sum(axis=2))
        levels[~self.inside] = np.nan
        return levels

    def spl_a(self) -> np.ndarray:
        """The A-weighted total of the bands per point, (n,), in dB(A); IEC 61672-1:2013 weights at the band centres."""
        from compas_acoustics.analyser import _A_WEIGHTS

        weights = np.array([_A_WEIGHTS[int(round(f))] for f in self.bands])
        with np.errstate(divide="ignore"):
            levels = 10.0 * np.log10(np.sum(self.energy.sum(axis=2) * 10.0 ** (weights / 10.0), axis=1))
        levels[~self.inside] = np.nan
        return levels

    def frames(self, frame_s: float = 0.012):
        """The frames' start times (k,) in seconds and the broadband levels (n, k) in dB, per point in frames of
        ``frame_s`` rounded up to whole bins: -inf before any energy arrives, NaN outside the room."""
        per = max(1, math.ceil(frame_s / self.bin_size - 1e-9))
        broadband = self.energy.sum(axis=1)
        count = math.ceil(broadband.shape[1] / per)
        padded = np.pad(broadband, ((0, 0), (0, count * per - broadband.shape[1])))
        with np.errstate(divide="ignore"):
            levels = 10.0 * np.log10(padded.reshape(len(self.points), count, per).sum(axis=2))
        levels[~self.inside] = np.nan
        return np.arange(count) * per * self.bin_size, levels

    @classmethod
    def from_scene(
        cls,
        scene,
        points,
        source_index=None,
        n_rays=None,
        image_source_order=1,
        duration=None,
        air_absorption=True,
        seed=True,
        ray_spacing=1.0,
        *,
        air=None,
        energy_threshold=1e-7,
        receiver_radius=0.5,
        responses_sh_order=None,
        receiver_rotation=None,
        n_jobs=1,
        per_pair_seeds=False,
    ) -> "EnergyMap":
        """The energy map of ``scene``'s sources at ``points``.

        Points outside the room or inside a closed obstacle are left out with one ``UserWarning``.

        Parameters
        ----------
        scene : :class:`compas_acoustics.Scene`
        points : iterable of xyz
        source_index : int, optional
            One source of ``scene.sources``; default all, their energies added.
        n_rays : int, optional
            Per source; default :func:`map_rays`.
        image_source_order : int, default=1
            Image sources up to this order, the rays from it on. At least 1: at 0 the rays log the direct path too.
        duration : float, optional
            Seconds; default :func:`compas_acoustics.room.raytracing.default_duration`, as the Mono method: 1.5 times
            the longest Eyring reverberation time within 0.5 s and 12 s, 10 s for a scene that closes no volume.
        air_absorption : bool, default=True
        seed : bool or int, default=True
            True seeds the rays with 42, an int with that value, False not at all.
        ray_spacing : float or None, default=1.0
            The rays are traced to one point per cell of this size in metres, the one nearest the cell's centre, and
            interpolated to the others from the four nearest by inverse squared distance; None traces them to every
            point. The image sources are computed at every point. The package's choice: a run costs rays times
            receivers.
        air : :class:`compas_acoustics.room.air.AirConditions`, optional
            The speed of sound and air absorption of the rays and the image sources; default ``AirConditions()``.
        energy_threshold : float, default=1e-7
            A ray ends once its energy falls this far below its start, as in :class:`compas_acoustics.Mono`.
        receiver_radius : float, default=0.5
            The rays' detection sphere at each point, in metres.
        responses_sh_order : int, optional
            0 or 1: also keep, per point and source, what renders its response of that ambisonic order later without
            the room (``responses``, a :class:`compas_acoustics.hybrid.stored.MapResponses`).
            Needs the hybrid extra and a room that closes a volume. Default None keeps nothing.
        receiver_rotation : array-like, optional
            (3, 3), the columns a listener's facing, left and up axes in room coordinates
            (:attr:`compas_acoustics.Receiver.rotation`), for every point's response; default the room's axes.
        n_jobs : int, default=1
            Processes for each source's rays, as the methods' ``n_jobs``.
        per_pair_seeds : bool, default=False
            With a seed, restart each source's rays from it, as the methods' ``per_pair_seeds``.
        """
        from compas_acoustics.room.geometry import RoomGeometry
        from compas_acoustics.room.raytracing import default_duration
        from compas_acoustics.simulation_methods.base import _seed

        if image_source_order < 1:
            raise ValueError(f"image_source_order must be 1 or more, got {image_source_order!r}")
        if responses_sh_order is not None and responses_sh_order not in (0, 1):
            raise ValueError(f"responses_sh_order must be 0, 1 or None, got {responses_sh_order!r}")
        if source_index is None:
            sources = list(scene.sources)
        else:
            if not isinstance(source_index, numbers.Integral) or not 0 <= source_index < len(scene.sources):
                raise ValueError(f"No source at index {source_index}; the scene has {len(scene.sources)} source(s), 0 to {len(scene.sources) - 1}.")
            sources = [scene.sources[source_index]]
        if not sources:
            raise ValueError("The scene has no source.")

        geometry = RoomGeometry.from_scene(scene)
        points = np.asarray([list(p) for p in points], dtype=float).reshape(-1, 3)
        inside = np.array([geometry.is_inside(p) for p in points], dtype=bool)
        if not inside.all():
            warnings.warn(f"{int((~inside).sum())} of {len(points)} points are outside the room or inside an obstacle and are left out.", UserWarning, stacklevel=2)
        if duration is None:
            duration = default_duration(geometry, air_absorption, air=air)
        bands = np.asarray(Defaults().DEFAULT_FREQUENCY_BANDS, dtype=float)
        keep = responses_sh_order is not None
        if keep and not getattr(geometry, "has_volume", geometry.is_closed):
            raise ValueError("responses_sh_order needs a room that closes a volume, or a prepared one with its air volume")
        rotation = np.eye(3) if receiver_rotation is None else np.asarray(receiver_rotation, dtype=float)

        if n_rays is None:
            n_rays = map_rays(geometry.volume, duration)
        fs = int(scene.sampling_rate)
        mapped = points[inside]
        receivers = mapped if ray_spacing is None else _ray_receivers(mapped, ray_spacing)
        trace = dict(air=air, energy_threshold=energy_threshold, receiver_radius=receiver_radius, n_jobs=int(n_jobs), per_pair_seeds=bool(per_pair_seeds))
        histograms = [] if keep else None
        rays, bin_size = _ray_energy(geometry, sources, receivers, fs, image_source_order, duration, n_rays, air_absorption, _seed(seed), bands, trace=trace, kept=histograms)
        if receivers is not mapped:
            rays = _interpolate(receivers, rays, mapped)
            if keep:
                histograms = _interpolated_histograms(receivers, histograms, mapped)
        images = [] if keep else None
        early = _image_source_energy(geometry, sources, mapped, fs, image_source_order, air_absorption, bands, rays.shape[2], bin_size, air=air, kept=images, rotation=rotation)
        energy = np.zeros((len(points), len(bands), rays.shape[2]))
        energy[inside] = rays + early
        result = cls(points, inside, bands, bin_size, energy)
        # the rays traced, for a caller's message; not data of the map
        result.n_rays = int(n_rays)
        # what renders each point's responses later (responses_sh_order); not data of the map either
        result.responses = None
        if keep:
            from compas_acoustics.hybrid.stored import map_responses

            result.responses = map_responses(
                geometry, sources, points, inside, images, histograms, rotation, int(responses_sh_order), image_source_order, fs, duration, air_absorption, air
            )
        return result


def _ray_receivers(points: np.ndarray, spacing: float) -> np.ndarray:
    """One point per cell of ``spacing``, the one nearest the mean of the cell's points, in their order."""
    if not len(points):
        return points
    cells = np.floor(points / spacing).astype(np.int64)
    _, cell = np.unique(cells, axis=0, return_inverse=True)
    cell = np.asarray(cell).reshape(-1)
    chosen = []
    for c in range(cell.max() + 1):
        members = np.flatnonzero(cell == c)
        centre = points[members].mean(axis=0)
        chosen.append(members[np.argmin(np.linalg.norm(points[members] - centre, axis=1))])
    return points[np.sort(chosen)]


def _interpolate(receivers: np.ndarray, energy: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Energy at ``points`` (n, 3) from the receivers' (r, b, bins): the four nearest, by inverse squared distance."""
    if not len(points):
        return np.zeros((0,) + energy.shape[1:])
    k = min(4, len(receivers))
    distance, index = cKDTree(receivers).query(points, k=k)
    distance = np.asarray(distance, dtype=float).reshape(len(points), k)
    index = np.asarray(index).reshape(len(points), k)
    with np.errstate(divide="ignore"):
        weights = 1.0 / distance**2
    # a point on a receiver takes the receiver's energy alone
    exact = distance[:, 0] < 1e-9
    weights[exact] = 0.0
    weights[exact, 0] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkbt->nbt", weights, energy[index])


def _interpolated_histograms(receivers: np.ndarray, histograms: list, points: np.ndarray) -> list:
    """Every point's histograms ``[point][source]`` from the receivers' ``[receiver][source]`` by
    :func:`_interpolate`."""
    from dataclasses import replace

    if not len(points):
        return []
    out = [[None] * len(histograms[0]) for _ in range(len(points))]
    for s in range(len(histograms[0])):
        energy = np.stack([per_source[s].energy[0] for per_source in histograms])  # (r, bands, bins)
        mapped = _interpolate(receivers, energy, points)
        for m in range(len(points)):
            out[m][s] = replace(histograms[0][s], energy=mapped[m][np.newaxis])
    return out


def _level_weights(source) -> np.ndarray:
    """Per band, the factor that makes the package-scale free field at 1 m on axis, ``1 / (16 pi^2)``, equal
    ``10^(spl / 10)``."""
    return np.array([10.0 ** ((spl + 20.0 * np.log10(4.0 * np.pi)) / 10.0) for spl in np.asarray(source.spl, dtype=float)])


def _ray_energy(geometry, sources, mics, fs, order, duration, n_rays, air_absorption, seed, bands, trace=None, kept=None) -> np.ndarray:
    """The rays' energy from ``order`` on at every microphone, weighted by each source's level, (m, b, bins), and the
    tracer's bin size in seconds.

    ``trace`` holds further arguments of :func:`~compas_acoustics.room.raytracing.directional_histograms`; ``kept``, a
    list, receives its omnidirectional histograms ``[mic][source]``, unweighted."""
    from compas_acoustics.room.pra import source_to_pra
    from compas_acoustics.room.raytracing import directional_histograms
    from compas_acoustics.worker import jobs

    if not len(mics):
        # nothing is traced: the bin pyroomacoustics' tracer would take, 4 ms in whole samples
        bin_size = math.floor(fs * 0.004) / fs
        return np.zeros((0, len(bands), int(np.ceil(duration / bin_size)))), bin_size
    jobs.progress("energy map: rays")
    histograms = directional_histograms(
        geometry,
        [source_to_pra(s) for s in sources],
        mics.T,
        fs,
        [np.array([[1.0, 0.0, 0.0]])] * len(mics),
        max_order=order,
        duration=duration,
        n_rays=n_rays,
        air_absorption=air_absorption,
        seed=seed,
        **(trace or {}),
    )
    if kept is not None:
        kept.extend(histograms)
    # one room's bands and bins for every histogram
    first = histograms[0][0]
    index = [int(np.argmin(np.abs(first.bands - f))) for f in bands]
    weights = [_level_weights(source)[:, np.newaxis] for source in sources]
    total = np.zeros((len(mics), len(bands), first.energy.shape[2]))
    for m, per_source in enumerate(histograms):
        for weight, histogram in zip(weights, per_source):
            total[m] += histogram.energy.sum(axis=0)[index] * weight
    return total, first.bin_size


def _image_source_energy(geometry, sources, mics, fs, order, air_absorption, bands, n_bins, bin_size, air=None, kept=None, rotation=None) -> np.ndarray:
    """The direct sound and image sources up to ``order`` at every microphone, weighted by each source's level,
    (m, b, bins).

    The room is built for ray tracing, as the rays' run is, so an image carries its specular part ``prod sqrt(1 - s)``
    and the rays the scattered rest. ``kept``, a list, receives every microphone's
    :class:`~compas_acoustics.hybrid.early.ImageSourceSet` per source, ``[mic][source]``, in the frame of ``rotation``.
    """
    import pyroomacoustics as pra

    from compas_acoustics.room.air import AirConditions
    from compas_acoustics.room.pra import source_to_pra
    from compas_acoustics.room.raytracing import search_images
    from compas_acoustics.room.reflections import first_of_each_position
    from compas_acoustics.worker import jobs

    total = np.zeros((len(mics), len(bands), n_bins))
    if not len(mics):
        return total
    jobs.progress("energy map: image sources")
    room = geometry.to_pra(fs, order, ray_tracing=True, air_absorption=False, air=air)
    pra_sources = [source_to_pra(s) for s in sources]
    for source in pra_sources:
        room.add_soundsource(source)
    room.add_microphone_array(pra.MicrophoneArray(mics.T, fs))
    # the room's own search, which a path recorder (compas_acoustics.record_paths) also keeps the paths of
    search_images(room)
    centres = np.asarray(room.octave_bands.centers, dtype=float)
    index = [int(np.argmin(np.abs(centres - f))) for f in bands]
    if kept is not None:
        from compas_acoustics.hybrid.stored import image_sets

        kept.extend(image_sets(room, geometry, mics, fs, air_absorption, air, rotation))
    air = (air or AirConditions()).air_attenuation(bands) if air_absorption else np.zeros(len(bands))
    c = float(room.c)
    for s, (source, pra_source) in enumerate(zip(sources, room.sources)):
        images = np.asarray(pra_source.images, dtype=float)
        damping = np.asarray(pra_source.damping, dtype=float)
        if damping.shape[0] == 1:
            damping = np.repeat(damping, len(centres), axis=0)
        weights = _level_weights(source)
        for m, mic in enumerate(mics):
            visible = np.flatnonzero(np.asarray(room.visibility[s][m], dtype=bool))
            if not visible.size:
                continue
            visible = visible[first_of_each_position(images[:, visible], geometry)]
            distance = np.linalg.norm(images[:, visible] - mic[:, np.newaxis], axis=0)
            gain = damping[index][:, visible] ** 2
            if pra_source.directivity is not None:
                emitted = np.asarray(pra_source.directions[m], dtype=float)[:, visible]
                response = pra_source.directivity.get_response(
                    azimuth=np.arctan2(emitted[1], emitted[0]),
                    colatitude=np.arccos(np.clip(emitted[2] / np.linalg.norm(emitted, axis=0), -1.0, 1.0)),
                    degrees=False,
                )
                gain = gain * np.asarray(response, dtype=float).reshape(1, -1) ** 2
            energy = gain * np.exp(-np.outer(air, distance)) / (16.0 * np.pi**2 * distance**2)
            bins = np.minimum((distance / c / bin_size).astype(int), n_bins - 1)
            for b in range(len(bands)):
                np.add.at(total[m, b], bins, energy[b] * weights[b])
    return total
