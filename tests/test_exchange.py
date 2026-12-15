"""A simulation exported as JSON and WAV files (compas_acoustics.exchange), and read back."""

import json
import zipfile

import numpy as np
import pytest

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.exchange import FORMAT
from compas_acoustics.exchange import SCHEMA_PATH
from compas_acoustics.exchange import VERSION
from compas_acoustics.exchange import export_simulation
from compas_acoustics.exchange import read_simulation
from compas_acoustics.ir import ImpulseResponse

RATE = 48000
GENERATION = {"method": "mono", "scale": "package", "ray_tracing": True, "n_rays": 1000, "scene": "office"}


def office():
    scene = Scene("office")
    wall = AcousticMaterial("plaster", [0.1, 0.1, 0.08, 0.06, 0.05, 0.05, 0.05], [0.1] * 7)
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=wall))
    scene.add_source(Source("talker", 1.5, 1.5, 1.6))
    scene.add_receiver(Receiver("desk", 4.0, 3.0, 1.2))
    scene.add_receiver(Receiver("door", 5.0, 1.0, 1.2))
    return scene


def decay(channels=1, level=0.5, seed=0):
    rng = np.random.default_rng(seed)
    envelope = np.exp(-np.arange(2400) / 300.0)
    data = rng.normal(size=(2400, channels)) * envelope[:, None] * level
    return data[:, 0] if channels == 1 else data


def mono_responses(scene):
    source = scene.sources[0]
    responses = {}
    for k, receiver in enumerate(scene.receivers):
        key = f"{source.name}_{receiver.name}"
        responses[key] = ImpulseResponse(key, source, receiver, decay(level=0.5 / (k + 1), seed=k), RATE, generation=dict(GENERATION))
    return responses


def foa_response(scene):
    generation = dict(GENERATION, method="ambisonics", sh_order=1)
    ambisonics = {"ambisonic_order": 1, "normalization": "sn3d", "channel_order": "acn"}
    return ImpulseResponse("foa", scene.sources[0], scene.receivers[0], decay(channels=4), RATE, generation=generation, **ambisonics)


def manifest_of(folder):
    return json.loads((folder / "simulation.json").read_text(encoding="utf-8"))


def test_folder_holds_the_manifest_and_one_wav_with_its_metadata_per_pair(tmp_path):
    scene = office()
    written = export_simulation(tmp_path / "office", scene, mono_responses(scene), archive=False)
    assert written == tmp_path / "office"
    manifest = manifest_of(written)
    assert manifest["format"] == FORMAT and manifest["version"] == VERSION
    assert manifest["name"] == "office" and manifest["length_unit"] == "m" and manifest["up_axis"] == "z"
    assert manifest["sampling_rate"] == RATE
    assert manifest["frequency_bands"] == [125, 250, 500, 1000, 2000, 4000, 8000]
    assert len(manifest["responses"]) == 2
    for response in manifest["responses"]:
        wav = written / response["file"]
        assert wav.exists() and wav.with_suffix(".json").exists()
        assert response["file"].startswith("irs/")
    assert not (tmp_path / "office.zip").exists()


def test_sources_receivers_and_responses_refer_to_each_other_by_id(tmp_path):
    scene = office()
    manifest = manifest_of(export_simulation(tmp_path / "office", scene, mono_responses(scene), archive=False))
    sources = {s["id"]: s for s in manifest["sources"]}
    receivers = {r["id"]: r for r in manifest["receivers"]}
    assert [s["name"] for s in manifest["sources"]] == ["talker"]
    assert [r["name"] for r in manifest["receivers"]] == ["desk", "door"]
    assert sources[str(scene.sources[0].guid)]["position"] == pytest.approx([1.5, 1.5, 1.6])
    assert receivers[str(scene.receivers[1].guid)]["up"] == pytest.approx(list(scene.receivers[1].up))
    for response in manifest["responses"]:
        assert response["source_id"] in sources and response["receiver_id"] in receivers


def test_objects_name_their_material_and_materials_carry_their_coefficients(tmp_path):
    scene = office()
    manifest = manifest_of(export_simulation(tmp_path / "office", scene, archive=False))
    assert len(manifest["objects"]) == len(scene.acoustic_objects)
    assert {o["material"] for o in manifest["objects"]} == {"plaster"}
    assert [o["id"] for o in manifest["objects"]] == [str(o.guid) for o in scene.acoustic_objects]
    assert all(o["external_id"] is None and o["role"] == "boundary" for o in manifest["objects"])
    (plaster,) = manifest["materials"]
    assert plaster["name"] == "plaster"
    assert plaster["absorption"] == pytest.approx([0.1, 0.1, 0.08, 0.06, 0.05, 0.05, 0.05])
    assert plaster["scattering"] == pytest.approx([0.1] * 7)
    assert plaster["transmission"] == []


def test_external_ids_tie_objects_to_the_authoring_tool(tmp_path):
    scene = office()
    first = scene.acoustic_objects[0]
    manifest = manifest_of(export_simulation(tmp_path / "office", scene, external_ids={str(first.guid): "9b1c-rhino"}, archive=False))
    assert manifest["objects"][0]["external_id"] == "9b1c-rhino"
    assert all(o["external_id"] is None for o in manifest["objects"][1:])


def test_settings_are_the_generation_of_the_responses_without_the_scene_name(tmp_path):
    scene = office()
    manifest = manifest_of(export_simulation(tmp_path / "office", scene, mono_responses(scene), archive=False))
    assert manifest["method"] == "mono"
    assert manifest["settings"] == {"method": "mono", "scale": "package", "ray_tracing": True, "n_rays": 1000}


def test_a_scene_without_responses_exports_its_settings_only(tmp_path):
    manifest = manifest_of(export_simulation(tmp_path / "office", office(), archive=False))
    assert manifest["responses"] == [] and manifest["method"] is None and manifest["settings"] == {}
    assert len(manifest["sources"]) == 1 and len(manifest["receivers"]) == 2


def test_wav_is_peak_normalized_and_gain_to_raw_restores_the_simulated_level(tmp_path):
    import soundfile as sf

    scene = office()
    responses = mono_responses(scene)
    folder = export_simulation(tmp_path / "office", scene, responses, archive=False)
    for response, ir in zip(manifest_of(folder)["responses"], responses.values()):
        samples, rate = sf.read(folder / response["file"], dtype="float64")
        assert rate == RATE and response["sample_rate"] == RATE and response["samples"] == len(samples)
        assert np.max(np.abs(samples)) == pytest.approx(1.0, rel=1e-6)
        assert response["gain_to_raw"] == pytest.approx(ir.normalization_factor)
        np.testing.assert_allclose(samples * response["gain_to_raw"], ir.denormalized(), atol=1e-6)


def test_ambisonic_response_states_its_order_channel_order_and_normalization(tmp_path):
    scene = office()
    manifest = manifest_of(export_simulation(tmp_path / "office", scene, [foa_response(scene)], archive=False))
    (response,) = manifest["responses"]
    assert response["format"] == "ambisonic" and response["channels"] == 4
    assert response["ambisonic_order"] == 1 and response["channel_order"] == "acn" and response["normalization"] == "sn3d"
    assert manifest["method"] == "ambisonics"


def test_mono_response_has_no_ambisonic_fields(tmp_path):
    scene = office()
    response = manifest_of(export_simulation(tmp_path / "office", scene, mono_responses(scene), archive=False))["responses"][0]
    assert response["format"] == "mono" and response["channels"] == 1
    assert response["ambisonic_order"] is None and response["channel_order"] is None and response["normalization"] is None


def test_two_pairs_with_the_same_names_get_distinct_files(tmp_path):
    scene = office()
    twin = Receiver("desk", 2.0, 2.0, 1.2)
    scene.add_receiver(twin)
    source = scene.sources[0]
    responses = [ImpulseResponse("a", source, scene.receivers[0], decay(), RATE), ImpulseResponse("b", source, twin, decay(seed=1), RATE)]
    files = [r["file"] for r in manifest_of(export_simulation(tmp_path / "office", scene, responses, archive=False))["responses"]]
    assert len(set(files)) == 2


def test_archive_holds_the_same_layout_at_its_root(tmp_path):
    scene = office()
    written = export_simulation(tmp_path / "office", scene, mono_responses(scene))
    assert written == tmp_path / "office.zip"
    assert (tmp_path / "office" / "simulation.json").exists()
    with zipfile.ZipFile(written) as archive:
        names = set(archive.namelist())
        assert "simulation.json" in names
        manifest = json.loads(archive.read("simulation.json"))
        assert {r["file"] for r in manifest["responses"]} <= names


def test_export_refuses_an_existing_non_empty_folder(tmp_path):
    (tmp_path / "office").mkdir()
    (tmp_path / "office" / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        export_simulation(tmp_path / "office", office(), archive=False)


def test_export_replaces_its_own_earlier_export(tmp_path):
    scene = office()
    export_simulation(tmp_path / "office", scene, mono_responses(scene))
    export_simulation(tmp_path / "office", scene)
    assert manifest_of(tmp_path / "office")["responses"] == []
    assert not list((tmp_path / "office").glob("irs/*.wav"))
    with zipfile.ZipFile(tmp_path / "office.zip") as archive:
        assert json.loads(archive.read("simulation.json"))["responses"] == []


@pytest.mark.parametrize("archive", [False, True])
def test_read_simulation_gives_back_the_manifest_and_the_responses(tmp_path, archive):
    scene = office()
    responses = list(mono_responses(scene).values()) + [foa_response(scene)]
    written = export_simulation(tmp_path / "office", scene, responses, archive=archive)
    simulation = read_simulation(written)
    assert simulation["name"] == "office" and len(simulation["responses"]) == 3
    for entry, ir in zip(simulation["responses"], responses):
        read = entry["impulse_response"]
        assert isinstance(read, ImpulseResponse)
        np.testing.assert_allclose(read.denormalized(), ir.denormalized(), atol=1e-6)
        assert read.ambisonic_order == ir.ambisonic_order
        assert read.source.name == ir.source.name and read.receiver.name == ir.receiver.name


def test_read_simulation_refuses_another_format(tmp_path):
    folder = export_simulation(tmp_path / "office", office(), archive=False)
    manifest = manifest_of(folder)
    manifest["format"] = "something.else"
    (folder / "simulation.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not a compas_acoustics simulation"):
        read_simulation(folder)


def test_read_simulation_refuses_a_newer_version(tmp_path):
    folder = export_simulation(tmp_path / "office", office(), archive=False)
    manifest = manifest_of(folder)
    manifest["version"] = VERSION + 1
    (folder / "simulation.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        read_simulation(folder)


def test_read_simulation_refuses_a_file_outside_the_bundle(tmp_path):
    scene = office()
    written = export_simulation(tmp_path / "office", scene, mono_responses(scene))
    with zipfile.ZipFile(written) as archive:
        manifest = json.loads(archive.read("simulation.json"))
    manifest["responses"][0]["file"] = "../outside.wav"
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("simulation.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="outside"):
        read_simulation(evil)


def test_manifest_follows_the_published_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    scene = office()
    responses = list(mono_responses(scene).values()) + [foa_response(scene)]
    for manifest in (
        manifest_of(export_simulation(tmp_path / "full", scene, responses, archive=False)),
        manifest_of(export_simulation(tmp_path / "empty", scene, archive=False)),
    ):
        jsonschema.validate(manifest, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
