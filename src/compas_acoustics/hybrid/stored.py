"""Ambisonic responses of an energy map's points, rendered later from what the map kept, without the room.

:meth:`compas_acoustics.EnergyMap.from_scene` with ``responses_sh_order`` traces its rays and searches its image
sources once for every point, as it must for the map, and keeps per point and source what
:class:`compas_acoustics.Ambisonics` with ``late_field="moments"`` and a ray-traced reference takes from that same work
(:class:`MapResponses`):

- the image sources (:class:`~compas_acoustics.hybrid.early.ImageSourceSet`), their specular part, in the listener's
  frame;
- the rays' omnidirectional bins (:class:`~compas_acoustics.room.raytracing.DirectionalHistogram`), the late energy;
- the decay target per band, fitted to the point's own binned energy;
- the late field's directional shape, the boundary's reflection seen from the point
  (:func:`~compas_acoustics.hybrid.moments.absorption_shape`), as the method's ``late_envelope="omni"`` takes it.

:func:`render_stored` turns one point and source into its response: a map of many points renders only the responses
asked for. The response is the method's own but for its decay target, which the method fits to the reference's
impulse response and this module to the reference's bins; it sets only how the late energy continues past the rays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
from typing import Optional

import numpy as np

from compas_acoustics.room.raytracing import DirectionalHistogram

from .ambisonics import _from_n3d
from .ambisonics import default_num_delays
from .bands import BANDS
from .bands import N_BANDS
from .early import ImageSourceSet
from .early import encode
from .late import fdn_directions
from .moments import LateField
from .moments import absorption_shape
from .moments import pair_seed
from .moments import ray_late_field
from .moments import synthesize
from .pair import Pair
from .synthesis import HybridCore
from .synthesis import HybridResult
from .synthesis import _select
from .target import RoomTarget

__all__ = ["MapResponses", "render_stored", "decay_rt"]

# The decay range fitted for the target, from -5 dB, as RoomTarget.from_rir's single slope (T30); a point whose bins
# do not fall that far is fitted over the range they cover, down to this many dB.
_FIT_DB = 30.0
_MIN_FIT_DB = 10.0
# The early part is rendered on a buffer that ends this long after the last image, then padded to the response:
# its kernels have rung out by then (under -85 dB re the peak), and the spectra take a few thousand bins instead of
# the whole response's (the package's choice).
EARLY_MARGIN_S = 0.2


class _StoredRoom:
    """The room of a stored pair, which its rendering never looks into: it closed a volume when the map was made."""

    is_closed = True
    has_volume = True


@dataclass
class MapResponses:
    """Per point and source of an energy map, what renders its ambisonic response (:func:`render_stored`).

    ``images[point][source]`` and ``rays[point][source]`` are None for a point outside the room. ``target_rt``
    (points, sources, 8) and ``shape`` (points, 9, (2 sh_order + 1) ** 2) are NaN there. Positions are in room
    coordinates; ``rotation`` is every point's listener frame.
    """

    points: np.ndarray
    sources: np.ndarray
    rotation: np.ndarray
    images: List[List[Optional[ImageSourceSet]]]
    rays: List[List[Optional[DirectionalHistogram]]]
    target_rt: np.ndarray
    shape: np.ndarray
    sh_order: int
    image_source_order: int
    fs: int
    duration: float
    speed_of_sound: float

    def render(self, point: int, source: int, *, seed: int = 42, duration: Optional[float] = None, normalization: str = "SN3D") -> HybridResult:
        """The response of ``source`` at ``point`` (:func:`render_stored`)."""
        if self.images[point][source] is None:
            raise ValueError(f"point {point} is outside the room: it has no response")
        return render_stored(
            self.images[point][source],
            self.rays[point][source],
            self.target_rt[point, source],
            self.shape[point],
            self.sources[source],
            self.points[point],
            fs=self.fs,
            sh_order=self.sh_order,
            image_source_order=self.image_source_order,
            seed=seed,
            duration=self.duration if duration is None else duration,
            normalization=normalization,
            speed_of_sound=self.speed_of_sound,
            rotation=self.rotation,
        )


def render_stored(
    images: ImageSourceSet,
    rays: DirectionalHistogram,
    target_rt,
    shape,
    source,
    receiver,
    *,
    fs: int,
    sh_order: int,
    image_source_order: int,
    seed: int,
    duration: float,
    normalization: str = "SN3D",
    speed_of_sound: float = 343.0,
    rotation=None,
) -> HybridResult:
    """One pair's ambisonic response from its stored image sources, rays' bins, decay target and late shape.

    What :class:`compas_acoustics.Ambisonics` (``late_field="moments"``, a ray-traced reference) renders from the same
    inputs: the images up to ``image_source_order`` encoded at their directions (on a buffer that ends
    ``EARLY_MARGIN_S`` after the last of them, so their cost does not grow with the response), and the late field's
    noise with the rays' energy per band (:func:`~compas_acoustics.hybrid.moments.ray_late_field`) and the stored
    shape, seeded from ``seed`` and the pair's positions (:func:`~compas_acoustics.hybrid.moments.pair_seed`) as the
    method seeds it.
    ``source`` and ``receiver`` are the positions in room coordinates; ``duration`` the response's length in seconds.
    """
    source = np.asarray(source, dtype=float).ravel()
    receiver = np.asarray(receiver, dtype=float).ravel()
    pair = Pair(
        geometry=_StoredRoom(),
        source=source,
        receiver=receiver,
        receiver_rotation=np.eye(3) if rotation is None else np.asarray(rotation, dtype=float),
        fs=float(fs),
        speed_of_sound=float(speed_of_sound),
    )
    target = RoomTarget(rt=np.asarray(target_rt, dtype=float), bands=BANDS.copy(), fs=float(fs))
    n_samples = int(np.ceil(float(duration) * fs))
    # the omnidirectional bins carry no direction: the shape is the stored one, as with late_envelope="omni"
    energy, _, _ = ray_late_field(rays, int(sh_order), None, target, n_samples, float(fs), shape=False)
    late = LateField(
        energy=energy,
        shape=np.asarray(shape, dtype=float),
        bin_samples=1,
        moment_order=2 * int(sh_order),
        follows_reference=False,
        seed=pair_seed(seed, source, receiver),
        source="rays",
    )
    kept = images.order <= image_source_order
    core = HybridCore(
        pair=pair,
        n_samples=n_samples,
        fs=float(fs),
        max_order=int(image_source_order),
        target=target,
        images=_select(images, kept),
        diffraction_paths=(),
        btms_contributions=(),
        builds=[],
        lines=None,
        line_directions=None,
        late_envelope=None,
        directional_envelope=None,
        drive_gain=1.0,
        driving_images=int(np.sum(images.order == image_source_order)),
        late=late,
    )
    if normalization not in ("SN3D", "N3D"):
        raise ValueError(f"normalization must be 'SN3D' or 'N3D', not {normalization!r}")
    order = int(sh_order)
    early = np.zeros((n_samples, (order + 1) ** 2))
    if core.images.delay.size:
        n_early = min(n_samples, int(np.ceil((float(core.images.delay.max()) + EARLY_MARGIN_S) * fs)))
        early[:n_early] = encode(core.images, order, n_early)
    late_signal = synthesize(late, order, float(fs))
    early, late_signal = (_from_n3d(x, normalization) for x in (early, late_signal))
    return HybridResult(core=core, rir=early + late_signal, early=early, late=late_signal, late_lines=None, normalization=normalization)


def decay_rt(energy: np.ndarray, bin_size: float, fallback: np.ndarray) -> np.ndarray:
    """Per band, the reverberation time of binned energy (bands, bins): the backward-integrated decay fitted by least
    squares from -5 dB over 30 dB (T30), or over the range the bins cover down to 10 dB; ``fallback`` (bands,) where
    they cover less, or hold no energy."""
    energy = np.asarray(energy, dtype=float)
    rt = np.asarray(fallback, dtype=float).copy()
    times = (np.arange(energy.shape[1]) + 0.5) * bin_size
    for b, row in enumerate(energy):
        edc = np.cumsum(row[::-1])[::-1]
        if edc[0] <= 0.0:
            continue
        with np.errstate(divide="ignore"):
            level = 10.0 * np.log10(edc / edc[0])
        floor = float(level[np.isfinite(level)].min())
        span = min(_FIT_DB, -5.0 - floor)
        if span < _MIN_FIT_DB:
            continue
        fit = (level <= -5.0) & (level >= -5.0 - span)
        if np.count_nonzero(fit) < 2:
            continue
        slope = np.polyfit(times[fit], level[fit], 1)[0]
        if slope < 0.0:
            rt[b] = -60.0 / slope
    return rt


def image_sets(room, geometry, mics: np.ndarray, fs: int, air_absorption: bool, air, rotation) -> list:
    """Every microphone's image sources of every source of a searched ``room``, ``[mic][source]``, as
    :func:`~compas_acoustics.hybrid.early.image_sources` gives them to the method, in the frame of ``rotation``."""
    from .early import image_sources

    out = []
    for m, mic in enumerate(mics):
        per_source = []
        for s, pra_source in enumerate(room.sources):
            pair = Pair(
                geometry=geometry,
                source=np.asarray(pra_source.position, dtype=float),
                receiver=np.asarray(mic, dtype=float),
                receiver_rotation=rotation,
                fs=float(fs),
                speed_of_sound=float(room.c),
                air_absorption=air_absorption,
                air=air,
            )
            per_source.append(image_sources(room, s, m, pair, pra_source.directivity))
        out.append(per_source)
    return out


def map_responses(geometry, sources, points, inside, images, rays, rotation, sh_order, image_source_order, fs, duration, air_absorption, air) -> MapResponses:
    """The :class:`MapResponses` of an energy map from the image sources and rays its run kept for the mapped points."""
    from compas_acoustics.room.air import AirConditions
    from compas_acoustics.room.diffuse import predicted_rt
    from compas_acoustics.simulation_methods.hybrid import _without_full_absorption

    from .directional import scanned_absorption

    n, n_sources = len(points), len(sources)
    n_moments = (2 * sh_order + 1) ** 2
    every_images: list = [[None] * n_sources for _ in range(n)]
    every_rays: list = [[None] * n_sources for _ in range(n)]
    target_rt = np.full((n, n_sources, N_BANDS), np.nan)
    shape = np.full((n, N_BANDS + 1, n_moments), np.nan)
    fallback = predicted_rt(geometry, air_absorption=air_absorption, air=air, warn=False)
    # the method scans the boundary of its room without fully absorbing faces, along its lines' directions
    scanned = _without_full_absorption(geometry)
    directions = fdn_directions(default_num_delays(sh_order))
    unit = directions.cartesian / np.linalg.norm(directions.cartesian, axis=1, keepdims=True)
    c = float((air or AirConditions()).speed_of_sound)
    for m, k in enumerate(np.flatnonzero(inside)):
        receiver = points[k]
        pair = Pair(geometry=scanned, source=np.asarray(sources[0].position, dtype=float), receiver=receiver, receiver_rotation=rotation, fs=float(fs), speed_of_sound=c)
        shape[k] = absorption_shape(scanned_absorption(pair, directions), unit, 2 * sh_order)[0]
        for s in range(n_sources):
            iss, histogram = images[m][s], rays[m][s]
            every_images[k][s], every_rays[k][s] = iss, histogram
            target_rt[k, s] = decay_rt(_binned(iss, histogram), histogram.bin_size, fallback)
    return MapResponses(
        points=np.asarray(points, dtype=float),
        sources=np.array([list(s.position) for s in sources], dtype=float),
        rotation=np.asarray(rotation, dtype=float),
        images=every_images,
        rays=every_rays,
        target_rt=target_rt,
        shape=shape,
        sh_order=int(sh_order),
        image_source_order=int(image_source_order),
        fs=int(fs),
        duration=float(duration),
        speed_of_sound=c,
    )


def _binned(iss: ImageSourceSet, rays: DirectionalHistogram) -> np.ndarray:
    """A pair's package-scale energy per synthesis band and ray bin, (8, bins): the rays' bins and the images."""
    index = [int(np.argmin(np.abs(rays.bands - f))) for f in BANDS]
    energy = rays.energy.sum(axis=0)[index].copy()
    bins = np.minimum((iss.delay / rays.bin_size).astype(int), energy.shape[1] - 1)
    for b in range(N_BANDS):
        np.add.at(energy[b], bins, iss.gain[:, b] ** 2)
    return energy
