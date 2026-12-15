"""A simulation as files any software can read: ``simulation.json`` and one WAV per source-receiver pair.

The layout, in a folder or at the root of a zip archive::

    simulation.json                    the scene, settings and responses (simulation.schema.json describes it)
    irs/<n>_<source>__<receiver>.wav   32-bit float, peak-normalized (ImpulseResponse.to_wav)
    irs/<n>_<source>__<receiver>.json  the response's metadata (ImpulseResponse.metadata)

Lengths are in metres, Z up, as compas_acoustics simulates them. Objects, sources and receivers carry their guid as
``id``; responses refer to their source and receiver by it. An object's ``external_id`` is its id in the tool the
geometry came from (the Rhino object id when Grasshopper referenced it), for software that maps results back to that
model. A WAV times ``gain_to_raw`` gives the response at the level it was simulated.
"""

import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from datetime import timezone
from pathlib import Path
from pathlib import PurePosixPath

import numpy as np

from compas_acoustics.defaults import Defaults
from compas_acoustics.ir import ImpulseResponse

__all__ = ["FORMAT", "VERSION", "SCHEMA_PATH", "export_simulation", "read_simulation"]

FORMAT = "compas_acoustics.simulation"
"""str : The ``format`` of every ``simulation.json``."""
VERSION = 1
"""int : The format version this module writes, and the newest it reads."""
SCHEMA_PATH = Path(__file__).with_name("simulation.schema.json")
"""Path : The JSON Schema of ``simulation.json``."""

MANIFEST = "simulation.json"
_IRS = "irs"
_ARCHIVE_SUFFIX = ".zip"
# generation keys that describe the run, not the method's settings
_NOT_SETTINGS = ("scene",)


def export_simulation(path, scene, responses=None, name=None, external_ids=None, archive=True) -> Path:
    """Write ``scene`` and its simulated ``responses`` as a folder, and by default a zip archive of it beside it.

    Parameters
    ----------
    path : str or Path
        The folder to write; ``<name>.zip`` stands for the folder ``<name>`` and its archive. An existing folder must
        be empty or hold an earlier export, which is replaced; nothing else in it is touched.
    scene : Scene
        Its acoustic objects, materials, sources and receivers are written.
    responses : iterable or dict of ImpulseResponse, optional
        The simulated pairs, as :meth:`Scene.simulate` returns them. None or empty: the scene only.
    name : str, optional
        Default: the scene's name.
    external_ids : dict, optional
        Acoustic object guid (str) to its id in the authoring tool.
    archive : bool, optional
        Also write ``<folder>.zip`` with the same layout at its root; default True.

    Returns
    -------
    Path
        The archive, or the folder when ``archive`` is False.

    Examples
    --------
    >>> import tempfile, os
    >>> import compas_acoustics as ca
    >>> from compas_acoustics.exchange import export_simulation
    >>> scene = ca.Scene("office")
    >>> wall = ca.AcousticMaterial("wall", 0.2, 0.1)
    >>> scene.add_acoustic_objects(ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=wall))
    >>> scene.add_source(ca.Source("talker", 1.5, 1.5, 1.6))
    >>> scene.add_receiver(ca.Receiver("listener", 4.0, 3.0, 1.2))
    >>> export_simulation(os.path.join(tempfile.mkdtemp(), "office"), scene).name
    'office.zip'
    """
    folder = Path(path)
    if folder.suffix.lower() == _ARCHIVE_SUFFIX:
        folder = folder.with_suffix("")
    zip_path = folder.with_name(folder.name + _ARCHIVE_SUFFIX)
    _clear_earlier_export(folder)
    if archive and zip_path.exists() and not _is_bundle_archive(zip_path):
        raise FileExistsError(f"{zip_path} exists and is not a compas_acoustics simulation: choose another name.")

    responses = _response_list(responses)
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    if responses:
        (folder / _IRS).mkdir()
    for index, ir in enumerate(responses):
        relative = f"{_IRS}/{index:03d}_{_slug(ir.source.name)}__{_slug(ir.receiver.name)}.wav"
        ir.to_wav(folder / relative)
        entries.append(_response_entry(ir, relative))

    generation = next((ir.generation for ir in responses if ir.generation), None) or {}
    import compas_acoustics

    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "generator": {"name": "compas_acoustics", "version": compas_acoustics.__version__},
        "name": name or scene.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "length_unit": "m",
        "up_axis": "z",
        "method": generation.get("method"),
        "settings": {key: value for key, value in generation.items() if key not in _NOT_SETTINGS},
        "sampling_rate": int(scene.sampling_rate),
        "frequency_bands": list(Defaults.DEFAULT_FREQUENCY_BANDS),
        "materials": [_material_entry(material) for material in scene.scene_materials.values()],
        "objects": [_object_entry(obj, external_ids or {}) for obj in scene.acoustic_objects],
        "sources": [_source_entry(source) for source in _unique(list(scene.sources) + [ir.source for ir in responses])],
        "receivers": [_receiver_entry(receiver) for receiver in _unique(list(scene.receivers) + [ir.receiver for ir in responses])],
        "responses": entries,
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, default=_json_value), encoding="utf-8")
    if not archive:
        return folder
    _write_archive(folder, zip_path)
    return zip_path


def read_simulation(path) -> dict:
    """The manifest of an export, folder or zip archive, with each response's :class:`ImpulseResponse` under
    ``"impulse_response"``, at the level it was simulated.

    Raises
    ------
    ValueError
        The files are not a compas_acoustics simulation, were written by a newer format version, or a response names a
        file outside ``irs/`` or missing.
    """
    path = Path(path)
    if path.is_dir():
        return _read(path)
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as folder:
        if MANIFEST not in archive.namelist():
            raise ValueError(f"{path} is not a compas_acoustics simulation (no {MANIFEST} at its root).")
        manifest = _checked_manifest(json.loads(archive.read(MANIFEST)), path)
        names = set(archive.namelist())
        for response in manifest["responses"]:
            wav = _checked_file(response["file"], path)
            for member in (wav, str(PurePosixPath(wav).with_suffix(".json"))):
                if member in names:
                    archive.extract(member, folder)
        return _read(Path(folder), manifest)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def _read(folder: Path, manifest: dict = None) -> dict:
    if manifest is None:
        manifest = _checked_manifest(json.loads((folder / MANIFEST).read_text(encoding="utf-8")), folder)
    for response in manifest["responses"]:
        wav = folder / _checked_file(response["file"], folder)
        if not wav.is_file():
            raise ValueError(f"The response file {response['file']} is missing.")
        response["impulse_response"] = ImpulseResponse.from_wav(wav)
    return manifest


def _checked_manifest(manifest: dict, where) -> dict:
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"{where} is not a compas_acoustics simulation (no format '{FORMAT}' in {MANIFEST}).")
    version = manifest.get("version")
    if not isinstance(version, int) or version > VERSION:
        raise ValueError(f"{where} has format version {version!r}; this compas_acoustics reads up to version {VERSION}: update it.")
    manifest.setdefault("responses", [])
    return manifest


def _checked_file(name: str, where) -> str:
    """``name`` when it is a relative path inside ``irs/``."""
    relative = PurePosixPath(str(name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != (_IRS,) or len(relative.parts) != 2:
        raise ValueError(f"The response file {name!r} in {where} points outside the bundle's '{_IRS}/' folder.")
    return str(relative)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


def _clear_earlier_export(folder: Path) -> None:
    """Remove an earlier export from ``folder``; refuse a folder holding anything else."""
    if not folder.exists():
        return
    if not folder.is_dir():
        raise FileExistsError(f"{folder} exists and is not a folder.")
    children = {child.name for child in folder.iterdir()}
    if not children:
        return
    if not children <= {MANIFEST, _IRS} or not _is_bundle_manifest(folder / MANIFEST):
        raise FileExistsError(f"{folder} holds other files: choose an empty or new folder.")
    shutil.rmtree(folder / _IRS, ignore_errors=True)
    (folder / MANIFEST).unlink(missing_ok=True)


def _is_bundle_manifest(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("format") == FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def _is_bundle_archive(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read(MANIFEST)).get("format") == FORMAT
    except (OSError, KeyError, ValueError, AttributeError, zipfile.BadZipFile):
        return False


def _write_archive(folder: Path, zip_path: Path) -> None:
    """``folder``'s files at the root of ``zip_path``, written beside it first, so a failure keeps the earlier one."""
    staged = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(folder / MANIFEST, MANIFEST)
        for file in sorted((folder / _IRS).glob("*")) if (folder / _IRS).is_dir() else ():
            archive.write(file, f"{_IRS}/{file.name}")
    os.replace(staged, zip_path)


def _response_list(responses) -> list:
    if responses is None:
        return []
    if isinstance(responses, dict):
        responses = responses.values()
    return [ir for ir in responses if ir is not None]


def _unique(items: list) -> list:
    """``items`` without repeats of a guid, in order."""
    seen = set()
    unique = []
    for item in items:
        if str(item.guid) not in seen:
            seen.add(str(item.guid))
            unique.append(item)
    return unique


def _slug(name) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(name or "")).strip("-")[:40] or "unnamed"


def _xyz(vector) -> list:
    return [float(v) for v in vector]


def _coefficients(values) -> list:
    return [] if values is None else [float(v) for v in values]


def _material_entry(material) -> dict:
    return {
        "name": material.name,
        "category": material.category.value,
        "description": material.description or "",
        "absorption": _coefficients(material.absorption_coefficients),
        "scattering": _coefficients(material.scattering_coefficients),
        "transmission": _coefficients(material.transmission_coefficients),
    }


def _object_entry(obj, external_ids: dict) -> dict:
    guid = str(obj.guid)
    return {
        "id": guid,
        "name": obj.name,
        "group": getattr(obj, "group", None),
        "role": obj.role,
        "material": obj.material.name if obj.material is not None else None,
        "external_id": external_ids.get(guid),
    }


def _source_entry(source) -> dict:
    return {"id": str(source.guid), "name": source.name, "position": _xyz(source.position), "direction": _xyz(source.direction)}


def _receiver_entry(receiver) -> dict:
    return {
        "id": str(receiver.guid),
        "name": receiver.name,
        "position": _xyz(receiver.position),
        "direction": _xyz(receiver.direction),
        "up": _xyz(receiver.up),
    }


def _response_entry(ir: ImpulseResponse, relative: str) -> dict:
    return {
        "name": ir.name,
        "source_id": str(ir.source.guid),
        "receiver_id": str(ir.receiver.guid),
        "file": relative,
        "channels": int(ir.n_channels),
        "sample_rate": int(ir.sampling_rate),
        "samples": int(len(ir.ir)),
        "format": ir.format,
        "ambisonic_order": None if ir.ambisonic_order is None else int(ir.ambisonic_order),
        "channel_order": ir.channel_order,
        "normalization": ir.normalization,
        "gain_to_raw": float(ir.normalization_factor),
    }


def _json_value(value):
    """Numpy values and other objects of a generation dict, as JSON can hold them."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
