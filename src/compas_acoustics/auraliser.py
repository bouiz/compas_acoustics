import warnings
from pathlib import Path

import numpy as np
import pyfar as pf
from scipy.signal import fftconvolve
from scipy.signal import sosfilt

from compas_acoustics.defaults import Defaults

__all__ = ["Auraliser", "integrated_loudness"]

#: The integrated loudness, in LKFS, every anechoic recording is brought to before its convolution
ANECHOIC_LOUDNESS = -23.0

# ITU-R BS.1770-4, Annex 1: the K-weighting at 48 kHz (a high shelf, then a high pass), as second-order sections
_K_WEIGHTING = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ]
)


def integrated_loudness(signal, sampling_rate):
    """The gated integrated loudness of a mono signal in LKFS (ITU-R BS.1770-4, Annex 1), or None when no block passes
    the gates: a signal shorter than 400 ms, or nowhere above -70 LKFS.

    The standard gives its K-weighting at 48 kHz only: a signal at another rate is measured resampled to it.

    Parameters
    ----------
    signal : array_like, shape (samples,)
        The signal, full scale at 1.
    sampling_rate : int
        In Hz.

    Returns
    -------
    float or None
    """
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if sampling_rate != 48000:
        signal = pf.dsp.resample(pf.Signal(signal, sampling_rate), 48000, match_amplitude="time").time.reshape(-1)
    block, step = 19200, 4800  # 400 ms, overlapping by 75 %
    if signal.size < block:
        return None
    energy = np.concatenate([[0.0], np.cumsum(sosfilt(_K_WEIGHTING, signal) ** 2)])
    starts = np.arange(0, signal.size - block + 1, step)
    power = (energy[starts + block] - energy[starts]) / block

    def loudness(mean_square):
        return -0.691 + 10 * np.log10(mean_square)

    power = power[power > 10 ** ((-70 + 0.691) / 10)]
    if power.size == 0:
        return None
    power = power[power > 10 ** ((loudness(np.mean(power)) - 10 + 0.691) / 10)]
    return float(loudness(np.mean(power)))


def _checked_level(level):
    if level not in ("relative", "individual", "none"):
        raise ValueError("Auraliser level must be one of ['individual', 'none', 'relative'].")
    return level


def _peak(signal):
    return float(np.max(np.abs(signal))) if np.size(signal) else 0.0


def _n3d_to_sn3d(ir):
    degree = np.floor(np.sqrt(np.arange(ir.shape[1]))).astype(int)
    return ir / np.sqrt(2 * degree + 1)


class Auraliser:
    """Convolves impulse responses with their anechoic sounds and sums them.

    The signal has the format of its responses (:attr:`format`): ``'mono'``, ``'binaural'`` or ``'ambisonic'``
    (ACN/SN3D at the highest order present; N3D is converted). Formats cannot be mixed: there is no decoding. The
    sounds are brought to one loudness (``ANECHOIC_LOUDNESS``, :func:`integrated_loudness`), so that the level
    differences between sources come from the responses, which are used at their raw level. :attr:`level` sets the
    gain on export: ``'relative'`` (one gain for a group of renders, the loudest peaking at :attr:`headroom_db`),
    ``'individual'`` (each peaks at it) or ``'none'`` (no gain; warns above 0 dBFS).

    Parameters
    ----------
    impulse_responses : dict or list
        :class:`ImpulseResponse` objects (ACN/SN3D when they state no convention), or a dict of ids to dicts with
        ``'ir'`` ((samples,) or (samples, channels)), ``'sampling_rate'``, ``'ambisonic_order'``, ``'channel_order'``
        (``'acn'``) and ``'normalization'`` (``'sn3d'`` or ``'n3d'``).
    anechoic_sounds : dict or list, optional
        File paths, or a dict of ids to dicts with ``'filepath'``: paired by id when both are dicts with the same ids,
        else by position. Default: the ``sound_file`` of each response's source.
    sampling_rate : int, optional
        Responses and sounds are resampled to it; default that of the first response.
    level : str, optional
        Default ``'relative'``.
    headroom_db : float, optional
        In dBFS; default -1.

    Examples
    --------
    >>> import compas_acoustics as ca
    >>> sound = ca.Defaults().ANECHOIC_SOUNDFILES_LIBRARY_PATH + "/female_speech.wav"
    >>> scene = ca.Scene("office")
    >>> room = ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=ca.AcousticMaterial("wall", 0.2, 0.1))
    >>> scene.add_acoustic_objects(room)
    >>> scene.add_source(ca.Source("talker", 1.5, 1.5, 1.6, sound_file=sound))
    >>> scene.add_receiver(ca.Receiver("listener", 4.0, 3.0, 1.2))
    >>> responses = scene.simulate(ca.Mono(ray_tracing=True, n_rays=2000, duration=0.5))
    >>> auraliser = ca.Auraliser(list(responses.values()))
    >>> auraliser.format, auraliser.convolve().shape[1]
    ('mono', 1)
    """

    def __init__(self, impulse_responses, anechoic_sounds=None, sampling_rate: int = None, level: str = "relative", headroom_db: float = -1.0):
        self.level = level
        self.headroom_db = headroom_db
        if not isinstance(impulse_responses, dict):
            impulse_responses = list(impulse_responses)
        self.sampling_rate = sampling_rate if sampling_rate is not None else self._default_sampling_rate(impulse_responses)
        self.impulse_responses = impulse_responses
        if anechoic_sounds is None:
            anechoic_sounds = self._sounds_from_impulse_response_sources(self._impulse_responses_input)
        self.anechoic_sounds = anechoic_sounds
        if len(self.impulse_responses) != len(self.anechoic_sounds):
            raise ValueError("Number of impulse responses not coherent with number of anechoic sounds")

    @property
    def sampling_rate(self):
        return self._sampling_rate

    @sampling_rate.setter
    def sampling_rate(self, value: int):
        if value <= 0:
            raise ValueError("Sample rate must be a positive integer.")
        self._sampling_rate = int(value)
        # Re-derive the impulse responses at the new rate from the original input
        if hasattr(self, "_impulse_responses_input"):
            self.impulse_responses = self._impulse_responses_input

    @property
    def level(self):
        return self._level

    @level.setter
    def level(self, level):
        self._level = _checked_level(level)

    @property
    def headroom_db(self):
        return self._headroom_db

    @headroom_db.setter
    def headroom_db(self, headroom_db):
        if headroom_db > 0:
            raise ValueError("Auraliser headroom_db must be 0 dBFS or lower.")
        self._headroom_db = float(headroom_db)

    @property
    def impulse_responses(self):
        """dict : The impulse responses, (samples, channels) arrays at :attr:`sampling_rate`, ambisonic in ACN/SN3D."""
        return self._impulse_responses

    @impulse_responses.setter
    def impulse_responses(self, impulse_responses):
        if not isinstance(impulse_responses, dict):
            impulse_responses = list(impulse_responses)
        self._impulse_responses_input = impulse_responses
        if not isinstance(impulse_responses, dict):
            impulse_responses = self._impulse_responses_from_objects(impulse_responses)
        # copies, so the caller's data is never modified
        prepared = {ir_id: self._prepare_impulse_response(ir_id, dict(data)) for ir_id, data in impulse_responses.items()}
        formats = {ir_id: self._format_of(data) for ir_id, data in prepared.items()}
        if len(set(formats.values())) > 1:
            raise ValueError(
                "The impulse responses are of different formats ("
                + ", ".join(f"{ir_id}: {fmt}" for ir_id, fmt in formats.items())
                + "); auralise each format on its own, there is no decoding between them."
            )
        self._impulse_responses = prepared
        self._format = next(iter(formats.values()), "mono")

    @staticmethod
    def _format_of(data):
        if data.get("binaural"):
            return "binaural"
        return "mono" if data["ambisonic_order"] == 0 else "ambisonic"

    @property
    def anechoic_sounds(self):
        return self._anechoic_sounds

    @anechoic_sounds.setter
    def anechoic_sounds(self, anechoic_sounds):
        if not isinstance(anechoic_sounds, dict):
            anechoic_sounds = {f"sound_{i}": {"filepath": filepath} for i, filepath in enumerate(anechoic_sounds)}

        for sound_id, data in anechoic_sounds.items():
            filepath = Path(data["filepath"])
            extensions = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}
            if filepath.suffix.lower() not in extensions:
                raise ValueError(f"File {filepath} must be one of {', '.join(sorted(extensions))}")

        self._anechoic_sounds = anechoic_sounds

    @property
    def maximum_ambisonics_order(self):
        return max((data["ambisonic_order"] for data in self.impulse_responses.values() if not data.get("binaural")), default=0)

    @property
    def format(self):
        """str : ``'mono'``, ``'binaural'`` or ``'ambisonic'``, of the impulse responses and of the signal."""
        return self._format

    @property
    def output_channels(self):
        """int : Number of channels of the auralised signal: 1, 2, or (order + 1)**2 for ambisonics."""
        if self.format == "binaural":
            return 2
        return (self.maximum_ambisonics_order + 1) ** 2

    @staticmethod
    def _default_sampling_rate(impulse_responses):
        """The sample rate of the first impulse response, or :attr:`Defaults.SAMPLING_RATE` if there are none."""
        if isinstance(impulse_responses, dict):
            impulse_responses = [data["sampling_rate"] for data in impulse_responses.values()]
        else:
            impulse_responses = [ir.sampling_rate for ir in impulse_responses]
        return impulse_responses[0] if impulse_responses else Defaults().SAMPLING_RATE

    @staticmethod
    def _impulse_responses_from_objects(impulse_responses):
        """ImpulseResponse objects in the dict format, keyed by name, at their raw level."""
        names = [getattr(ir, "name", None) for ir in impulse_responses]
        use_names = all(names) and len(set(names)) == len(names)

        converted = {}
        for i, ir in enumerate(impulse_responses):
            ir_array = np.asarray(ir.denormalized() if hasattr(ir, "denormalized") else ir.ir, dtype=float)
            channels = 1 if ir_array.ndim == 1 else ir_array.shape[1]
            order = getattr(ir, "ambisonic_order", None)
            converted[names[i] if use_names else f"ir_{i}"] = {
                "ir": ir_array,
                "sampling_rate": ir.sampling_rate,
                "ambisonic_order": int(round(np.sqrt(channels))) - 1 if order is None else int(order),
                "channel_order": getattr(ir, "channel_order", None) or "acn",
                "normalization": getattr(ir, "normalization", None) or "sn3d",
                "binaural": getattr(ir, "format", None) == "binaural",
            }
        return converted

    @staticmethod
    def _sounds_from_impulse_response_sources(impulse_responses):
        if isinstance(impulse_responses, dict):
            raise ValueError("anechoic_sounds is required when impulse_responses is a dict.")
        sound_files = []
        for ir in impulse_responses:
            sound_file = getattr(getattr(ir, "source", None), "sound_file", None)
            if not sound_file:
                raise ValueError(f"No anechoic sound given and the source of impulse response '{getattr(ir, 'name', ir)}' has no sound_file.")
            sound_files.append(sound_file)
        return sound_files

    def _prepare_impulse_response(self, ir_id, data):
        """One impulse response validated, in ACN/SN3D at :attr:`sampling_rate`."""
        ir = data.get("ir")
        if ir is None or not isinstance(ir, np.ndarray) or ir.size == 0:
            raise ValueError(f"Impulse response {ir_id} is empty or invalid.")
        ir = np.asarray(ir, dtype=float)
        if ir.ndim == 1:
            ir = ir[:, np.newaxis]
        elif ir.ndim != 2:
            raise ValueError(f"Impulse response {ir_id} must be 1D or 2D, got {ir.ndim}D.")

        if ir.shape[1] > ir.shape[0]:
            warnings.warn(f"Impulse response {ir_id} is transposed. Impulse response will be transposed to the correct format")
            ir = ir.T

        if data["sampling_rate"] <= 0:
            raise ValueError(f"Impulse response {ir_id} has invalid sample rate {data['sampling_rate']}. Must be positive.")

        if data.get("binaural"):
            if ir.shape[1] != 2:
                raise ValueError(f"Binaural impulse response {ir_id} must have 2 channels, got {ir.shape[1]}.")
            data["binaural"] = True
            data["ambisonic_order"] = None
            data["ir"] = self._at_sampling_rate(ir_id, ir, data)
            return data
        data["binaural"] = False

        order = int(round(np.sqrt(ir.shape[1]))) - 1
        if (order + 1) ** 2 != ir.shape[1]:
            raise ValueError(f"Impulse response {ir_id}, does not have a valid channel count to be a ambisonics impulse response.")

        try:
            given_order = int(data.get("ambisonic_order"))
        except (TypeError, ValueError):
            given_order = None
        if given_order != order:
            warnings.warn(f"Mismatch detected between ambisonic order {data.get('ambisonic_order')} and channel count {ir.shape[1]} of {ir_id}. " + f"Using order {order}.")
        data["ambisonic_order"] = order

        channel_order = data.get("channel_order")
        if not channel_order:
            warnings.warn(f"No channel order noted for {ir_id}. acn assumed.")
            channel_order = "acn"
        channel_order = channel_order.lower()
        if channel_order != "acn":
            raise ValueError(f"Impulse response {ir_id} has unknown channel order '{channel_order}'. Must be one of ['acn'].")

        normalization = data.get("normalization")
        if not normalization:
            normalization = "sn3d"
            warnings.warn(f"No normalization noted for {ir_id}. {normalization} assumed.")
        normalization = normalization.lower()
        if normalization not in ("n3d", "sn3d"):
            raise ValueError(f"Impulse response {ir_id} has unknown normalization '{normalization}'. Must be one of ['n3d', 'sn3d'].")

        if normalization == "n3d":
            warnings.warn(f"Converting {ir_id} from n3d to sn3d normalization.")
            ir = _n3d_to_sn3d(ir)
        data["channel_order"] = "acn"
        data["normalization"] = "sn3d"

        data["ir"] = self._at_sampling_rate(ir_id, ir, data)
        return data

    def _at_sampling_rate(self, ir_id, ir, data):
        """The impulse response at :attr:`sampling_rate`, resampled keeping its frequency response (and so its gain)."""
        if data["sampling_rate"] != self.sampling_rate:
            warnings.warn(
                f"Mismatch detected between {ir_id} sample rate of {data['sampling_rate']} Hz, and default sample rate of {self.sampling_rate} Hz. "
                + f"Impulse response will be resampled to {self.sampling_rate} Hz."
            )
            ir = pf.dsp.resample(pf.Signal(ir.T, data["sampling_rate"]), self.sampling_rate, match_amplitude="freq").time.T
            data["sampling_rate"] = self.sampling_rate
        return ir

    def _pairs(self):
        """``(id, data, sound file)`` per impulse response, paired by id when the ids match, otherwise by position."""
        ir_items = list(self.impulse_responses.items())
        if self.impulse_responses.keys() == self.anechoic_sounds.keys():
            return [(ir_id, ir_data, self.anechoic_sounds[ir_id]["filepath"]) for ir_id, ir_data in ir_items]
        sounds = list(self.anechoic_sounds.values())
        return [(ir_id, ir_data, sound["filepath"]) for (ir_id, ir_data), sound in zip(ir_items, sounds)]

    def import_anechoic_sound(self, filepath):
        """An audio file as a mono (samples,) array at :attr:`sampling_rate`, multichannel files mixed down, at
        ``ANECHOIC_LOUDNESS``: the levels of the recordings do not set those of the sources. A recording whose
        :func:`integrated_loudness` is None keeps its level, with a warning."""
        sound = pf.io.read_audio(filepath)
        if sound.cshape != (1,):
            warnings.warn(f"Anechoic sound {filepath} has {sound.cshape[0]} channels; mixing down to mono.")
            sound = pf.dsp.average(sound)

        if sound.sampling_rate != self.sampling_rate:
            sound = pf.dsp.resample(sound, self.sampling_rate, match_amplitude="time")

        samples = sound.time.reshape(-1)
        loudness = integrated_loudness(samples, self.sampling_rate)
        if loudness is None:
            warnings.warn(f"Anechoic sound {filepath} is too short or too quiet to measure its loudness; it keeps its level.")
            return samples
        return samples * 10 ** ((ANECHOIC_LOUDNESS - loudness) / 20)

    @staticmethod
    def _at_order(ir, order):
        """An ACN/SN3D response padded with zero channels up to ``order``."""
        return np.pad(ir, ((0, 0), (0, (int(order) + 1) ** 2 - ir.shape[1])))

    def convolve(self):
        """Convolve each impulse response with its anechoic sound and sum, in :attr:`format`.

        Responses that share a sound are summed first, so each sound is read and convolved once.
        Lower-order ambisonic responses are padded with zero channels to the highest order.

        Returns
        -------
        np.ndarray
            The auralised signal, shaped (samples, :attr:`output_channels`).
        """
        order = self.maximum_ambisonics_order
        summed_impulse_responses = {}
        for ir_id, ir_data, filepath in self._pairs():
            ir = ir_data["ir"] if self.format == "binaural" else self._at_order(ir_data["ir"], order)
            key = str(Path(filepath).resolve())
            current = summed_impulse_responses.get(key)
            if current is None:
                summed_impulse_responses[key] = ir
            else:
                length = max(current.shape[0], ir.shape[0])
                current = np.pad(current, ((0, length - current.shape[0]), (0, 0)))
                current[: ir.shape[0]] += ir
                summed_impulse_responses[key] = current

        convolved = []
        for filepath, ir in summed_impulse_responses.items():
            anechoic_sound = self.import_anechoic_sound(filepath)
            convolved.append(fftconvolve(ir, anechoic_sound[:, np.newaxis], axes=0))

        convolved_sound_summed = np.zeros((max((c.shape[0] for c in convolved), default=0), self.output_channels))
        for c in convolved:
            convolved_sound_summed[: c.shape[0]] += c

        return convolved_sound_summed

    @staticmethod
    def peak_dbfs(signal):
        """Peak absolute value of a signal in dBFS (-inf for silence)."""
        peak = _peak(signal)
        return 20.0 * np.log10(peak) if peak > 0 else -np.inf

    @staticmethod
    def render_gains(signals, level="relative", headroom_db=-1.0):
        """One gain per signal of a group of :meth:`convolve` results, for ``level`` as :attr:`level`.

        Parameters
        ----------
        signals : list of np.ndarray
        level : str, optional
        headroom_db : float, optional
            The target peak in dBFS.

        Returns
        -------
        list of float
        """
        _checked_level(level)
        target = 10.0 ** (headroom_db / 20.0)
        peaks = [_peak(signal) for signal in signals]

        if level == "none":
            return [1.0] * len(peaks)
        if level == "individual":
            return [target / peak if peak > 0 else 1.0 for peak in peaks]
        loudest = max(peaks, default=0.0)
        return [target / loudest if loudest > 0 else 1.0] * len(peaks)

    def export_convolved_sound(self, filepath, convolved_sound=None, gain=None):
        """Write an auralised signal at its output level as a 32-bit float audio file.

        Parameters
        ----------
        filepath : str
        convolved_sound : np.ndarray, optional
            Default: :meth:`convolve`.
        gain : float, optional
            E.g. from :meth:`render_gains` for a group of renders. Default: from :attr:`level` and :attr:`headroom_db`
            for this signal alone.

        Returns
        -------
        np.ndarray
            The written signal, shaped (samples, channels), as float32.
        """
        exported_sound = self.convolve() if convolved_sound is None else convolved_sound
        if gain is None:
            gain = self.render_gains([exported_sound], self.level, self.headroom_db)[0]

        exported_sound = (exported_sound * gain).astype(np.float32)

        peak_dbfs = self.peak_dbfs(exported_sound)
        if peak_dbfs > 0:
            warnings.warn(f"Auralised signal peaks at {peak_dbfs:+.1f} dBFS and will clip on playback. Use level 'relative' or 'individual', or a lower gain.")

        pf.io.write_audio(pf.Signal(exported_sound.T, self.sampling_rate), filepath, subtype="FLOAT")

        return exported_sound
