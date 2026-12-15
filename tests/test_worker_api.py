"""The worker API the Grasshopper plugin calls, in-process; every argument and result crosses compas_pb as on the
wire."""

import importlib.util
import json
import sys

import numpy as np
import pytest
import soundfile as sf
from compas.datastructures import Mesh
from compas.geometry import Frame
from compas.geometry import Polyline
from compas_pb import pb_dump_bts
from compas_pb import pb_load_bts

import compas_acoustics.pb
from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import MaterialCategory
from compas_acoustics import MaterialsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.auraliser import Auraliser
from compas_acoustics.pb import plain
from compas_acoustics.worker import api

from model_check_scenes import closed_scene
from model_check_scenes import closed_scene_with_pair
from model_check_scenes import scene_missing_one_wall

#: The geometric method casts its rays with trimesh and embreex, the lab extra (Python >= 3.11)
needs_raycaster = pytest.mark.skipif(
    importlib.util.find_spec("trimesh") is None or importlib.util.find_spec("embreex") is None,
    reason="the geometric method needs trimesh and embreex (pip install compas_acoustics[lab])",
)


def wire(value):
    # the service wraps every payload in a dict: compas_pb refuses an empty or zero top-level value
    return pb_load_bts(pb_dump_bts({"value": plain(value)}))["value"]


def call(function, *args, **kwargs):
    """``api.<function>`` with its arguments and result sent through compas_pb, as the service does."""
    args, kwargs = wire(list(args)), wire(kwargs)
    return wire(getattr(api, function)(*args, **kwargs))


def box_mesh():
    return Mesh.from_vertices_and_faces(
        [[0, 0, 0], [7, 0, 0], [7, 5, 0], [0, 5, 0], [0, 0, 3], [7, 0, 3], [7, 5, 3], [0, 5, 3]],
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    )


# ---------------------------------------------------------------------------
# Materials and model makers
# ---------------------------------------------------------------------------


def test_every_function_the_service_serves_is_listed():
    for name in ("materials_library", "material_from_name", "make_material", "make_source", "make_receiver", "make_acoustic_object", "make_scene", "room_measures", "check_scene"):
        assert name in api.__all__


def test_the_library_lists_every_material_under_its_category():
    library = MaterialsLibrary()
    listed = call("materials_library")
    assert [category for category, _ in listed] == [category.value for category in library.materials_by_category]
    names = [name for _, group in listed for name in group]
    assert sorted(names) == sorted(library.material_names)
    material = call("material_from_name", names[0])
    assert isinstance(material, AcousticMaterial) and material.name == names[0]


def test_an_unknown_material_name_is_a_value_error():
    with pytest.raises(ValueError, match="No material 'nope' in the materials library"):
        api.material_from_name("nope")


def test_make_material_validates_like_the_class():
    material = call("make_material", "m", [0.1] * 7, [0.05] * 7, "Wood")
    assert material.category is MaterialCategory.WOOD and list(material.scattering_coefficients) == [0.05] * 7
    with pytest.raises(ValueError):
        api.make_material("m", [-0.1] * 7)


def test_make_source_defaults_match_the_component():
    source = call("make_source", None, [1, 2, 3])
    assert isinstance(source, Source)
    assert source.name == "my_source" and list(source.position) == [1, 2, 3]
    assert list(source.direction) == [1, 0, 0] and source.directivity == "omnidirectional"
    given = call("make_source", "s", [0, 0, 1], [0, 1, 0], "cardioid")
    assert given.name == "s" and list(given.direction) == [0, 1, 0] and given.directivity == "cardioid"


def test_make_receiver_defaults_to_room_aligned_at_one_metre():
    result = call("make_receiver", None)
    receiver = result["receiver"]
    assert isinstance(receiver, Receiver) and receiver.name == "my_receiver" and list(receiver.position) == [0, 0, 1]
    assert set(result) == {"receiver"}


def test_make_receiver_takes_a_direction_and_stays_upright():
    receiver = call("make_receiver", "r", [1, 2, 3], [0, 1, 0])["receiver"]
    assert np.allclose(list(receiver.direction), [0, 1, 0]) and np.allclose(list(receiver.up), [0, 0, 1])


def test_make_receiver_facing_up_is_a_value_error():
    with pytest.raises(ValueError, match="parallel"):
        api.make_receiver("r", [0, 0, 1], direction=[0, 0, 1])


def test_make_acoustic_object_from_a_mesh_and_from_a_polyline():
    material = AcousticMaterial("wall", [0.2] * 7)
    obj = call("make_acoustic_object", box_mesh(), material, "box")
    assert isinstance(obj, AcousticObject) and obj.role == "boundary" and obj.name == "box"
    assert obj.acoustic_geometry.number_of_faces() == 6 and obj.material.name == "wall"
    line = call("make_acoustic_object", Polyline([[0, 0, 0], [1, 0, 0], [1, 1, 0]]), material, None, "obstacle")
    assert isinstance(line.acoustic_geometry, Polyline) and line.role == "obstacle"


def test_make_acoustic_object_rejects_other_geometry_and_roles():
    material = AcousticMaterial("wall", [0.2] * 7)
    with pytest.raises(TypeError, match="Unsupported geometry type"):
        api.make_acoustic_object(Frame.worldXY(), material)
    with pytest.raises(ValueError):
        api.make_acoustic_object(box_mesh(), material, role="ceiling")


def test_make_scene_rejects_a_foreign_item_naming_it():
    with pytest.raises(TypeError, match=r"objects\[0\] is a Source"):
        api.make_scene([Source("s", 0, 0, 1)], [], [])
    with pytest.raises(TypeError, match=r"receivers\[1\] is a Source"):
        api.make_scene([], [], [Receiver("r", 0, 0, 1), Source("s", 0, 0, 1)])


def test_make_scene_round_trips_through_compas_pb():
    objects = AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=AcousticMaterial("wall", [0.2] * 7))
    scene = call("make_scene", objects, [Source("src", 1.5, 1.5, 1.6)], [Receiver("rec", 5, 3, 1.5)], "room", 44100)
    assert isinstance(scene, Scene) and scene.name == "room" and scene.sampling_rate == 44100
    assert len(scene.acoustic_objects) == 6 and [s.name for s in scene.sources] == ["src"]


def test_make_scene_keeps_no_name_as_none_and_validates_the_rate():
    assert call("make_scene", [], [], []).name is None
    with pytest.raises(ValueError, match="sampling_rate"):
        api.make_scene([], [], [], sampling_rate=-1)


def test_room_measures_are_the_simulations_volume_and_area():
    material = AcousticMaterial("wall", [0.2] * 7)
    closed = Scene("room")
    closed.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=material))
    measures = call("room_measures", closed)
    assert measures["volume"] == pytest.approx(105.0) and measures["area"] == pytest.approx(142.0)
    open_ = Scene("floor")
    open_.add_acoustic_objects([AcousticObject(Mesh.from_vertices_and_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]]), material)])
    measures = call("room_measures", open_)
    assert measures["volume"] is None and measures["area"] == pytest.approx(1.0)
    assert call("room_measures", Scene("empty")) == {"volume": None, "area": None}


def test_check_scene_reports_closedness_edges_and_faces():
    closed = call("check_scene", closed_scene())
    assert closed["is_closed"] and closed["open_edges"] == [] and closed["face_count"] == 6
    assert closed["volume"] == pytest.approx(105.0) and closed["too_many_faces"] is False
    open_ = call("check_scene", scene_missing_one_wall())
    assert not open_["is_closed"] and len(open_["open_edges"]) == 4 and all(len(e) == 6 for e in open_["open_edges"])
    # an open room keeps the area of its surfaces, so the Scene strip's area does not jump when it closes
    assert open_["volume"] is None and open_["area"] == pytest.approx(142.0 - 35.0)
    empty = call("check_scene", Scene("empty"))
    assert empty == {"volume": None, "area": None, "is_closed": False, "has_boundary": False, "open_edges": [], "face_count": 0, "drawn_face_count": 0, "too_many_faces": False}


def test_simulate_leaves_the_face_count_warning_to_the_scene_component(monkeypatch):
    # the Simulate components show the run's warnings; the Scene component already warns about the face count
    monkeypatch.setattr("compas_acoustics.room.check.FACE_COUNT_LIMIT", 5)
    scene = closed_scene_with_pair()
    scene.add_receiver(Receiver("far", 20.0, 20.0, 1.5))
    result = api.simulate(scene, "mono", {"image_source_order": 1, "ray_tracing": False})
    assert "Receiver 'far' is outside the room and will not be simulated." in result["warnings"]
    assert not any("simulations will be slow" in message for message in result["warnings"])


# ---------------------------------------------------------------------------
# Analysis, auralise, play, stop
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

import compas_acoustics  # noqa: E402
from compas_acoustics import ImpulseResponse  # noqa: E402
from compas_acoustics.pb.types import Audio  # noqa: E402

VIOLA = str(Path(compas_acoustics.__file__).parent / "anechoic_soundfiles_library" / "viola.wav")


def decay(channels=1, seconds=0.6, rt=0.5, rate=48000, seed=0, level=1.0, source=None, receiver=None, sound_file=None):
    """An exponentially decaying noise response with a direct sound, its source's sound ``sound_file``."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    envelope = np.exp(-6.9 * np.arange(n) / rate / rt)
    raw = rng.normal(size=(n, channels)) * envelope[:, None] * 0.1
    raw[100] = 1.0
    raw *= level
    source = source or Source("src", 1, 1, 1.5)
    source._sound_file = sound_file
    return ImpulseResponse("ir", source, receiver or Receiver("rec", 4, 3, 1.5), raw if channels > 1 else raw[:, 0], rate, generation={"method": "test"})


def test_analysis_gives_every_parameter_with_its_units_and_the_two_curves():
    result = call("analysis", [decay()])
    assert len(result["analyses"]) == 1
    analysis = result["analyses"][0]
    names = [p["name"] for p in analysis["parameters"]]
    # STI and G are left out where they cannot be computed (pyrato < 1.0; G needs the simulation's level), LF
    # for a response that is not ambisonic, LFC always
    optional = ("STI", "G", "SPL", "LF", "LFC")
    assert [n for n in api.PARAMETERS if n not in optional] == [n for n in names if n not in optional]
    assert "LF" not in names and "LFC" not in names
    assert list(api.PARAMETERS)[-2:] == ["LF", "LFC"]
    assert api.PARAMETERS["LF"] == ("Lateral Energy Fraction (LF)", "Frequency (Hz)", "Fraction (0-1)")
    t30 = next(p for p in analysis["parameters"] if p["name"] == "T30")
    assert t30["title"] == "Reverberation Time (T30)" and t30["x_unit"] == "Frequency (Hz)" and t30["y_unit"] == "Time (s)"
    assert t30["x_scale"] == "bands" and len(t30["values"]) == 1 and len(t30["values"][0]) == len(t30["frequencies"])
    assert isinstance(t30["overall"], float)
    time, frequency = analysis["time"], analysis["frequency"]
    assert time["x_scale"] == "linear" and time["y_unit"] == "Level (dB)" and time["channels"] == []
    assert frequency["x_scale"] == "log" and frequency["frequencies"][0] >= 20 and frequency["frequencies"][-1] <= 20000
    assert len(time["values"][0]) == len(time["frequencies"])
    assert isinstance(result["warnings"], list)


def test_analysis_of_several_responses_gives_one_analysis_each_in_order():
    first, second = decay(rt=0.3), decay(rt=0.9, seed=1)
    result = call("analysis", [first, second])
    t30 = [next(p for p in a["parameters"] if p["name"] == "T30")["overall"] for a in result["analyses"]]
    assert len(t30) == 2 and t30[0] < t30[1]
    assert call("analysis", [second, first])["analyses"][0]["parameters"] == result["analyses"][1]["parameters"]


def test_analysis_of_a_binaural_response_plots_both_ears():
    time = call("analysis", [decay(channels=2)])["analyses"][0]["time"]
    assert time["channels"] == ["left", "right"] and len(time["values"]) == 2
    assert time["title"] == "Impulse Response (left, right)"


def test_analysis_of_several_channels_notes_the_first_channel_instead_of_warning():
    result = call("analysis", [decay(channels=2)])
    note = "Impulse response has 2 channels; analysing channel 0 only."
    assert result["notes"] == [note]
    assert note not in result["warnings"]


def test_analysis_of_an_ambisonic_response_plots_w():
    frequency = call("analysis", [decay(channels=4)])["analyses"][0]["frequency"]
    assert frequency["channels"] == ["W"] and len(frequency["values"]) == 1


def test_analysis_leaves_lfc_out_and_keeps_lf_for_an_ambisonic_response():
    ir = decay(channels=4)
    ambisonic = ImpulseResponse("ir", ir.source, ir.receiver, ir.ir, ir.sampling_rate, generation={"method": "test"}, ambisonic_order=1, normalization="sn3d", channel_order="acn")
    names = [p["name"] for p in call("analysis", [ambisonic])["analyses"][0]["parameters"]]
    assert "LF" in names and "LFC" not in names


def test_analysis_linear_time_scale_ends_60_db_down():
    db = call("analysis", [decay(seconds=2.0)], "db")["analyses"][0]["time"]
    linear = call("analysis", [decay(seconds=2.0)], time_scale="linear")["analyses"][0]["time"]
    assert linear["y_unit"] == "Amplitude" and len(linear["frequencies"]) < len(db["frequencies"])


def test_analysis_rejects_an_unknown_time_scale():
    with pytest.raises(ValueError, match="db.*linear"):
        api.analysis([decay()], "log")


def two_sources_one_receiver(**kwargs):
    receiver = Receiver("rec", 4, 3, 1.5)
    return [decay(source=Source("a", 1, 1, 1.5), receiver=receiver, level=1.0, **kwargs), decay(source=Source("b", 2, 1, 1.5), receiver=receiver, level=0.25, seed=1, **kwargs)]


@pytest.fixture
def sound(tmp_path):
    path = tmp_path / "noise.wav"
    sf.write(path, np.random.default_rng(3).normal(size=int(0.2 * 48000)) * 0.1, 48000)
    return str(path)


def test_auralise_relative_gain_comes_from_every_connected_pair(sound):
    irs = two_sources_one_receiver()
    one = call("auralise", irs, sound, [1], ["0_1"])
    assert len(one["signals"]) == 1
    signal = one["signals"][0]
    assert signal["label"] == "0_1"
    assert isinstance(signal["audio"], Audio) and signal["audio"].format == "mono" and signal["audio"].sampling_rate == 48000
    both = call("auralise", irs, sound, [0, 1], ["0_0", "0_1"])
    np.testing.assert_array_equal(one["signals"][0]["audio"].samples, both["signals"][1]["audio"].samples)
    assert one["peak_dbfs"] < -1.5
    assert both["peak_dbfs"] == pytest.approx(-1.0, abs=0.05)


def test_auralise_individual_peaks_each_chosen_at_minus_one(sound):
    result = call("auralise", two_sources_one_receiver(), sound, [1], ["0_1"], "individual")
    assert np.max(np.abs(result["signals"][0]["audio"].samples)) == pytest.approx(10 ** (-1 / 20), rel=1e-3)


def test_auralise_none_leaves_the_convolution_as_it_is(sound):
    irs = two_sources_one_receiver()
    result = call("auralise", irs, sound, [1], ["0_1"], "none")
    np.testing.assert_array_equal(result["signals"][0]["audio"].samples, Auraliser([irs[1]], anechoic_sounds=[sound]).convolve())


@pytest.mark.parametrize("name", ["female_speech", "male_speech", "viola", "guitar", "castanets"])
def test_auralise_takes_a_bundled_sound_by_its_name(name):
    irs = two_sources_one_receiver()
    named = call("auralise", irs, name, [0], ["0_0"])
    path = call("auralise", irs, str(Path(VIOLA).with_name(name + ".wav")), [0], ["0_0"])
    np.testing.assert_array_equal(named["signals"][0]["audio"].samples, path["signals"][0]["audio"].samples)
    assert named["peak_dbfs"] == path["peak_dbfs"]


def test_auralise_refuses_a_missing_sound_file(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        api.auralise(two_sources_one_receiver(), str(tmp_path / "nowhere.wav"), [0], ["0_0"])
    with pytest.raises(ValueError, match="^The sound file Viola does not exist. Bundled sounds: female_speech, male_speech, viola, guitar, castanets.$"):
        api.auralise(two_sources_one_receiver(), "Viola", [0], ["0_0"])


def test_auralise_refuses_an_unknown_level(sound):
    with pytest.raises(ValueError, match="relative"):
        api.auralise(two_sources_one_receiver(), sound, [0], ["0_0"], "loud")


def test_auralise_takes_the_sound_of_a_source_that_has_one(sound):
    irs = two_sources_one_receiver()
    irs[1] = decay(source=Source("b", 2, 1, 1.5), receiver=irs[1].receiver, level=0.25, seed=1, sound_file=VIOLA)
    result = call("auralise", irs, sound, [0, 1], ["0_0", "0_1"], "none")
    np.testing.assert_array_equal(result["signals"][0]["audio"].samples, Auraliser([irs[0]], anechoic_sounds=[sound]).convolve())
    np.testing.assert_array_equal(result["signals"][1]["audio"].samples, Auraliser([irs[1]], anechoic_sounds=[VIOLA]).convolve())


def test_auralise_needs_no_sound_when_every_chosen_source_has_one():
    irs = two_sources_one_receiver()
    irs[1] = decay(source=Source("b", 2, 1, 1.5), receiver=irs[1].receiver, level=0.25, seed=1, sound_file=VIOLA)
    result = call("auralise", irs, None, [1], ["0_1"], "individual")
    assert [s["label"] for s in result["signals"]] == ["0_1"]
    # the relative gain leaves out a connected response with no sound at all
    relative = call("auralise", irs, None, [1], ["0_1"])
    assert relative["peak_dbfs"] == pytest.approx(-1.0, abs=0.05)


def test_auralise_relative_gain_convolves_each_connected_response_with_its_own_sound(sound):
    irs = two_sources_one_receiver()
    irs[0] = decay(source=Source("a", 1, 1, 1.5), receiver=irs[0].receiver, level=1.0, sound_file=VIOLA)
    alone = call("auralise", irs, sound, [1], ["0_1"], "none")["signals"][0]["audio"].samples
    relative = call("auralise", irs, sound, [1], ["0_1"])["signals"][0]["audio"].samples
    loudest = max(np.max(np.abs(Auraliser([irs[0]], anechoic_sounds=[VIOLA]).convolve())), np.max(np.abs(alone)))
    np.testing.assert_allclose(relative, alone * 10 ** (-1 / 20) / loudest, rtol=1e-6)


def test_auralise_without_a_sound_names_the_response_that_has_none():
    with pytest.raises(ValueError, match="^No sound to auralise 0_1: its source 'b' has no sound and Auralise has none.$"):
        api.auralise(two_sources_one_receiver(), None, [1], ["0_1"])


def test_auralise_saves_the_chosen_under_their_labels(sound, tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    call("auralise", two_sources_one_receiver(), sound, [1], ["0_1"], save_folder=str(folder), save_name="take")
    assert [p.name for p in folder.glob("*.wav")] == ["take_mic_0_1.wav"]
    call("auralise", two_sources_one_receiver(), sound, [0], ["0_0"], save_folder=str(folder))
    assert (folder / "convolved_sound_mic_0_0.wav").exists()


def two_sounding_sources_one_receiver(sound):
    receiver = Receiver("rec", 4, 3, 1.5)
    return [
        decay(source=Source("a", 1, 1, 1.5), receiver=receiver, level=1.0, sound_file=sound),
        decay(source=Source("b", 2, 1, 1.5), receiver=receiver, level=0.25, seed=1, sound_file=VIOLA),
    ]


def test_auralise_mixes_the_sources_of_a_group(sound):
    irs = two_sounding_sources_one_receiver(sound)
    result = call("auralise", irs, None, [[0, 1]], ["0"], "none")
    assert [s["label"] for s in result["signals"]] == ["0"]
    np.testing.assert_array_equal(result["signals"][0]["audio"].samples, Auraliser(irs, anechoic_sounds=[sound, VIOLA]).convolve())
    # the mix lasts as long as the longer sound's convolution
    assert result["signals"][0]["audio"].samples.shape[0] == max(Auraliser([ir], anechoic_sounds=[s]).convolve().shape[0] for ir, s in zip(irs, [sound, VIOLA]))


def test_auralise_a_bare_index_is_a_group_of_one(sound):
    irs = two_sources_one_receiver()
    one = call("auralise", irs, sound, [1], ["0_1"])["signals"][0]["audio"].samples
    np.testing.assert_array_equal(one, call("auralise", irs, sound, [[1]], ["0_1"])["signals"][0]["audio"].samples)


def test_auralise_mix_needs_the_sound_of_every_source(sound):
    with pytest.raises(ValueError, match="^To mix the sources at receiver 'rec', each needs its own sound on its Source's Anechoic sound dropdown: source 'a', 'b' have none.$"):
        api.auralise(two_sources_one_receiver(), sound, [[0, 1]], ["0"])
    irs = two_sounding_sources_one_receiver(sound)
    irs[1].source._sound_file = None
    with pytest.raises(ValueError, match="source 'b' has none.$"):
        api.auralise(irs, sound, [[0, 1]], ["0"])


def test_auralise_relative_gain_of_mixes_comes_from_every_receivers_mix(sound):
    near, far = Receiver("near", 1.5, 1, 1.5), Receiver("far", 4, 3, 1.5)
    a, b = Source("a", 1, 1, 1.5), Source("b", 2, 1, 1.5)
    irs = [
        decay(source=a, receiver=near, level=1.0, sound_file=sound),
        decay(source=b, receiver=near, level=1.0, seed=1, sound_file=VIOLA),
        decay(source=a, receiver=far, level=0.2, seed=2, sound_file=sound),
        decay(source=b, receiver=far, level=0.2, seed=3, sound_file=VIOLA),
    ]
    reference = [[0, 1], [2, 3]]
    far_only = call("auralise", irs, None, [[2, 3]], ["1"], reference=reference)
    both = call("auralise", irs, None, reference, ["0", "1"], reference=reference)
    np.testing.assert_array_equal(far_only["signals"][0]["audio"].samples, both["signals"][1]["audio"].samples)
    assert both["peak_dbfs"] == pytest.approx(-1.0, abs=0.05)
    assert far_only["peak_dbfs"] < -1.5


def test_auralise_saves_a_mix_under_its_receiver(sound, tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    call("auralise", two_sounding_sources_one_receiver(sound), None, [[0, 1]], ["0"], save_folder=str(folder), save_name="take")
    assert [p.name for p in folder.glob("*.wav")] == ["take_mic_0.wav"]


def test_save_impulse_responses_saves_the_chosen_under_their_labels(tmp_path):
    result = call("save_impulse_responses", two_sources_one_receiver(), [0, 1], ["0_0", "0_1"], str(tmp_path), save_name="rir")
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == ["rir_mic_0_0.wav", "rir_mic_0_1.wav"]
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["rir_mic_0_0.json", "rir_mic_0_1.json"]
    assert sorted(result["files"]) == sorted(str(p) for p in tmp_path.glob("*.wav"))
    call("save_impulse_responses", two_sources_one_receiver(), [1], ["0_1"], str(tmp_path))
    assert (tmp_path / "impulse_response_mic_0_1.wav").exists()


def test_save_impulse_responses_relative_gain_from_every_connected_response(tmp_path):
    call("save_impulse_responses", two_sources_one_receiver(), [1], ["0_1"], str(tmp_path), save_name="rir")
    written = sf.read(tmp_path / "rir_mic_0_1.wav")[0]
    assert np.max(np.abs(written)) == pytest.approx(0.25 * 10 ** (-1 / 20), rel=1e-6)
    assert (tmp_path / "rir_mic_0_1.json").exists()


@pytest.mark.parametrize("level, peaks", [("relative", [10 ** (-1 / 20), 0.25 * 10 ** (-1 / 20)]), ("individual", [10 ** (-1 / 20)] * 2), ("none", [1.0, 0.25])])
def test_save_impulse_responses_follows_the_level(tmp_path, level, peaks):
    irs = two_sources_one_receiver()
    call("save_impulse_responses", irs, [0, 1], ["0_0", "0_1"], str(tmp_path), level, "rir")
    written = [sf.read(tmp_path / f"rir_mic_0_{j}.wav")[0] for j in range(2)]
    assert [np.max(np.abs(w)) for w in written] == pytest.approx(peaks, rel=1e-6)
    for j, ir in enumerate(irs):
        np.testing.assert_allclose(ImpulseResponse.from_wav(tmp_path / f"rir_mic_0_{j}.wav").denormalized(), ir.denormalized(), atol=1e-6)


def test_save_impulse_responses_refuses_an_unknown_level(tmp_path):
    with pytest.raises(ValueError, match="relative"):
        api.save_impulse_responses(two_sources_one_receiver(), [0], ["0_0"], str(tmp_path), "loud")


def test_export_simulation_writes_the_bundle_and_maps_objects_to_their_external_ids(tmp_path):
    scene = closed_scene_with_pair()
    ir = decay(source=scene.sources[0], receiver=scene.receivers[0])
    first = str(scene.acoustic_objects[0].guid)
    result = call("export_simulation", scene, [ir], str(tmp_path / "closed"), external_ids={first: "rhino-id"})
    assert result["path"] == str(tmp_path / "closed.zip") and result["responses"] == 1
    manifest = json.loads((tmp_path / "closed" / "simulation.json").read_text(encoding="utf-8"))
    assert manifest["objects"][0]["external_id"] == "rhino-id"
    (response,) = manifest["responses"]
    assert response["source_id"] == str(scene.sources[0].guid) and response["receiver_id"] == str(scene.receivers[0].guid)


def test_export_simulation_without_responses_or_archive(tmp_path):
    result = call("export_simulation", closed_scene_with_pair(), [], str(tmp_path / "closed"), archive=False)
    assert result["path"] == str(tmp_path / "closed") and result["responses"] == 0
    assert not (tmp_path / "closed.zip").exists()


def test_play_refuses_a_missing_file():
    with pytest.raises(ValueError, match="does not exist"):
        api.play("/nowhere/sound.wav")


def test_play_refuses_more_than_two_channels():
    with pytest.raises(ValueError, match="4-channel ambisonic signal cannot be played"):
        api.play(Audio(np.zeros((10, 4)), 48000, "ambisonic"))


def test_play_and_stop_reach_the_player(monkeypatch):
    calls = []

    class Player:
        duration = 0.0

        def play(self, sound, sampling_rate=None, normalize=True, gain_db=0.0, start=0.0):
            calls.append(("play", type(sound).__name__, sampling_rate, normalize))

        def stop(self):
            calls.append(("stop",))

    monkeypatch.setattr(api, "_PLAYER", Player())
    call("play", Audio(np.zeros((10, 2)), 44100, "binaural"), False)
    call("play", VIOLA)
    call("stop")
    assert calls == [("play", "ndarray", 44100, False), ("play", "str", None, True), ("stop",)]


# ---------------------------------------------------------------------------
# Rays and reflections
# ---------------------------------------------------------------------------

from compas_acoustics import RayField  # noqa: E402
from compas_acoustics import SpecularReflections  # noqa: E402


def shoebox(source=(1.5, 1.5, 1.6), sources=1):
    scene = Scene("room")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=AcousticMaterial("wall", [0.2] * 7, [0.3] * 7)))
    for i in range(sources):
        scene.add_source(Source(f"s{i}", source[0] + i, source[1], source[2]))
    scene.add_receiver(Receiver("rec", 5, 3, 1.5))
    return scene


def test_ray_field_traces_and_truncates():
    result = call("ray_field", shoebox(), n_rays=50, max_order=4, order=2)
    field, shown = result["field"], result["shown"]
    assert isinstance(field, RayField) and isinstance(shown, RayField)
    assert len(field.rays) == len(shown.rays) == 50
    assert all(len(ray.points) <= 3 for ray in shown.rays) and any(len(ray.points) > 3 for ray in field.rays)
    assert isinstance(result["seed"], int)
    assert call("ray_field", shoebox(), n_rays=5, seed=7)["seed"] == 7


def test_ray_field_scatters_with_a_seed_and_traces_one_source():
    result = call("ray_field", shoebox(sources=2), source_index=1, n_rays=20, max_order=3, scattering=True, seed=3)
    assert result["field"].scattered_rays
    assert {ray.source_index for ray in result["field"].rays} == {1}


def test_ray_field_emits_into_a_cone():
    result = call("ray_field", shoebox(), n_rays=30, max_order=1, direction=[1, 0, 0], angle=20)
    for ray in result["field"].rays:
        assert ray.direction[0] > 0.9


def test_ray_field_warns_for_a_source_index_out_of_range():
    with pytest.raises(ValueError, match=r"No source at index 3; the scene has 1 source\(s\), 0 to 0\."):
        api.ray_field(shoebox(), source_index=3)


def test_ray_field_warns_outside_the_room():
    assert call("ray_field", shoebox(source=(20, 1, 1)), n_rays=5, max_order=1)["warnings"]


def test_specular_reflections_first_order_of_every_pair():
    result = call("specular_reflections", shoebox())
    assert isinstance(result["reflections"], SpecularReflections)
    assert len(result["reflections"].paths) == 6
    assert result["counts"] == [[1, 6]]
    assert all(len(path.points) == 3 and path.travel_time > 0 for path in result["reflections"].paths)


def test_specular_reflections_pick_orders_and_leave_out_negative_ones():
    result = call("specular_reflections", shoebox(), [2, -1, 0, 2])
    assert {path.order for path in result["reflections"].paths} == {0, 2}
    assert "Orders below 0 are left out: -1." in result["warnings"]


def test_specular_reflections_warn_for_an_index_out_of_range():
    result = call("specular_reflections", shoebox(), [1], receiver_index=4)
    assert "No receiver at index 4; the scene has 1 receiver(s), 0 to 0." in result["warnings"]


# ---------------------------------------------------------------------------
# Playback control
# ---------------------------------------------------------------------------


class FakePlayer:
    def __init__(self):
        self.calls = []
        self.playing, self.paused, self.position, self.duration = False, False, 0.0, 0.0

    def play(self, sound, sampling_rate=None, normalize=True, gain_db=0.0, start=0.0):
        self.calls.append(("play", type(sound).__name__, sampling_rate, normalize, gain_db, start))
        self.playing, self.position = True, start
        self.duration = 2.0

    def pause(self):
        self.calls.append(("pause",))
        self.playing, self.paused = False, True

    def resume(self):
        self.calls.append(("resume",))
        self.playing, self.paused = True, False

    def stop(self):
        self.calls.append(("stop",))
        self.playing, self.paused, self.position = False, False, 0.0


def test_play_takes_gain_and_start(monkeypatch):
    player = FakePlayer()
    monkeypatch.setattr(api, "_PLAYER", player)
    call("play", Audio(np.zeros((10, 2)), 44100, "binaural"), gain_db=-6.0, start=0.25)
    assert player.calls == [("play", "ndarray", 44100, True, -6.0, 0.25)]


def test_pause_resume_stop_and_status_reach_the_player(monkeypatch):
    player = FakePlayer()
    monkeypatch.setattr(api, "_PLAYER", player)
    call("play", Audio(np.zeros((10, 2)), 44100, "binaural"))
    call("pause")
    assert call("playback_status") == {"playing": False, "position": 0.0}
    call("resume")
    call("stop")
    assert [c[0] for c in player.calls] == ["play", "pause", "resume", "stop"]


def test_sound_samples_reads_a_file_as_audio(tmp_path):
    import soundfile as sf

    path = tmp_path / "s.wav"
    sf.write(str(path), np.full((20, 2), 0.25), 8000)
    audio = call("sound_samples", str(path))
    assert isinstance(audio, Audio) and audio.format == "binaural" and audio.sampling_rate == 8000
    assert audio.samples.shape == (20, 2) and np.allclose(audio.samples, 0.25, atol=1e-4)
    with pytest.raises(ValueError, match="does not exist"):
        api.sound_samples(str(tmp_path / "none.wav"))


@pytest.mark.parametrize("name", ["female_speech", "male_speech", "viola", "guitar", "castanets"])
def test_make_source_takes_a_bundled_sound_by_its_name(name):
    source = call("make_source", "s", [0, 0, 0], sound_file=name)
    assert source.sound_file == str(Path(VIOLA).with_name(name + ".wav"))


def test_make_source_takes_a_sound_file_and_refuses_a_missing_one(tmp_path):
    assert call("make_source", "s", [0, 0, 0], None, None, VIOLA).sound_file == VIOLA
    assert call("make_source", "s", [0, 0, 0]).sound_file is None
    assert call("make_source", "s", [0, 0, 0], sound_file="").sound_file is None
    with pytest.raises(ValueError, match="does not exist"):
        api.make_source("s", [0, 0, 0], sound_file=str(tmp_path / "nowhere.wav"))


def test_make_source_takes_the_level_at_1_m():
    assert call("make_source", "s", [0, 0, 0], spl=[65.0]).spl == [65.0] * 7
    assert call("make_source", "s", [0, 0, 0], spl=list(range(60, 67))).spl == [60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0]
    assert call("make_source", "s", [0, 0, 0]).spl == Source("x", 0, 0, 0).spl


def _map_scene():
    from compas_acoustics import AcousticMaterial, AcousticObjectsLibrary, Scene

    scene = Scene("map")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=AcousticMaterial("m", 0.3, 0.1)))
    source = Source("s", 1.5, 1.5, 1.6)
    source.spl = 80.0
    scene.add_source(source)
    return scene


def test_energy_map_gives_levels_per_point_without_frames():
    import math

    result = call("energy_map", _map_scene(), [[4, 3, 1.2], [3, 2, 1.2], [100, 0, 0]])
    assert len(result["spl_a"]) == 3 and len(result["spl"]) == 3 and len(result["spl"][0]) == 7
    assert math.isnan(result["spl_a"][2]) and all(math.isnan(v) for v in result["spl"][2])
    assert 60 < result["spl_a"][0] < 90
    assert set(result) == {"spl", "spl_a", "n_rays", "warnings"}
    assert any("1 of 3 points" in w for w in result["warnings"])


def test_energy_map_fixes_its_rays_seed_and_image_source_order():
    from compas_acoustics.energy_map import map_rays
    from compas_acoustics.room.geometry import RoomGeometry
    from compas_acoustics.room.raytracing import default_duration

    assert "energy_map" in api.__all__
    scene = _map_scene()
    result = call("energy_map", scene, [[4, 3, 1.2]])
    geometry = RoomGeometry.from_scene(scene)
    assert result["n_rays"] == map_rays(geometry.volume, default_duration(geometry, True))
    # the same map every run: a map has no setting to tune but its grid
    assert "seed" not in result
    assert result["spl_a"] == call("energy_map", scene, [[4, 3, 1.2]])["spl_a"]
    for fixed in ("n_rays", "image_source_order", "seed"):
        with pytest.raises(TypeError):
            api.energy_map(scene, [[4, 3, 1.2]], **{fixed: 1})


def test_energy_map_rejects_a_source_index_out_of_range():
    with pytest.raises(ValueError, match=r"No source at index 5; the scene has 1 source\(s\), 0 to 0\."):
        api.energy_map(_map_scene(), [[4, 3, 1.2]], source_index=5)


# ---------------------------------------------------------------------------
# The coefficient lab (Grasshopper chain C, Task 3)
# ---------------------------------------------------------------------------


def _flat_quad(size=1.0):
    return Mesh.from_vertices_and_faces([[0, 0, 0], [size, 0, 0], [size, size, 0], [0, size, 0]], [[0, 1, 2, 3]])


def _lab_disc():
    from lab_shapes import flat_tile

    return call("make_scattering_sample", flat_tile(), mode="disc", diameter=0.4)


def test_the_lab_functions_are_listed():
    for name in ("make_scattering_sample", "run_scattering_lab", "polar_balloon"):
        assert name in api.__all__


def test_make_scattering_sample_as_drawn_and_disc():
    from lab_shapes import sine_tile

    from compas_acoustics.lab import ScatteringSample

    drawn = call("make_scattering_sample", _flat_quad(), name="drawn")
    assert isinstance(drawn, ScatteringSample) and drawn.mode == "as_drawn" and drawn.name == "drawn"
    assert drawn.diameter == pytest.approx(2**0.5)
    disc = call("make_scattering_sample", sine_tile(0.1, 0.01), mode="disc", diameter=0.4, period=[0.1, 0.05], baseplate=0.02, symmetry="rotational")
    assert disc.mode == "disc" and disc.diameter == 0.4 and disc.period == (0.1, 0.05) and disc.baseplate == 0.02 and disc.symmetry == "rotational"
    assert disc.sample.number_of_faces() > 0


def test_a_disc_without_a_diameter_is_refused():
    with pytest.raises(ValueError, match="disc mode needs a 'diameter'"):
        api.make_scattering_sample(_flat_quad(), mode="disc")


@pytest.mark.parametrize("diameter", [0, float("nan")])
def test_a_disc_with_a_diameter_that_is_not_positive_is_refused(diameter):
    from lab_shapes import flat_tile

    with pytest.raises(ValueError, match="'diameter' must be greater than 0, not"):
        call("make_scattering_sample", flat_tile(), mode="disc", diameter=diameter)


def test_an_unknown_sample_mode_is_refused():
    with pytest.raises(ValueError, match="mode is 'as_drawn' or 'disc', not 'tiled'"):
        api.make_scattering_sample(_flat_quad(), mode="tiled")


@needs_raycaster
def test_the_facts_of_a_run_are_notes_and_not_warnings():
    from compas_acoustics.lab import ScatteringResult
    from compas_acoustics.lab.scattering import _HEURISTIC

    out = call("run_scattering_lab", _lab_disc(), method="geometric", preset="survey", settings={"n_rays": 500})
    assert isinstance(out["result"], ScatteringResult) and out["result"].method == "geometric"
    assert len(out["scattering_coefficients"]) == 7
    assert out["octave_bands"] == [125, 250, 500, 1000, 2000, 4000]
    assert not any("heuristic: s_max" in w for w in out["warnings"])
    # the heuristic and the 8000 Hz octave an 'iso' run does not simulate state what the run is: no fault
    assert _HEURISTIC in out["notes"] and any(n.startswith("8000 Hz is not simulated") for n in out["notes"])
    assert not set(out["notes"]) & set(out["warnings"])
    extended = call("run_scattering_lab", _lab_disc(), method="geometric", preset="survey", band_range="extended", settings={"n_rays": 500})
    assert extended["octave_bands"][-1] == 8000
    assert any("outside ISO 17497" in n for n in extended["notes"]) and not any("ISO" in w for w in extended["warnings"])


@needs_raycaster
def test_the_lab_leaves_out_the_samples_own_warnings():
    from lab_shapes import sine_tile

    deep = call("make_scattering_sample", sine_tile(0.1, 0.05), mode="disc", diameter=0.4)
    assert deep.warnings  # deeper than d/16: the Scattering Sample shows it
    out = call("run_scattering_lab", deep, method="geometric", preset="survey", settings={"n_rays": 500})
    assert not set(deep.warnings) & set(out["warnings"] + out["notes"])


def test_split_notes_sorts_by_the_templates_and_drops_what_is_news_only_before_a_run():
    from compas_acoustics.lab.scattering import _FILLED_TOP
    from compas_acoustics.lab.scattering import _LOST
    from compas_acoustics.lab.scattering import _SLOW
    from compas_acoustics.lab.scattering import DURATION_TEMPLATES
    from compas_acoustics.lab.scattering import NOTE_TEMPLATES

    filled, lost, slow = _FILLED_TOP.format(g=4000), _LOST.format(percent=3.2, bounces=20), _SLOW.format(method="kirchhoff", time="2.0 h")
    assert api._split_notes([lost, filled, slow], NOTE_TEMPLATES, DURATION_TEMPLATES) == ([lost], [filled])
    # a template matches its own messages only, not one that only starts like them
    longer = filled + ", and more"
    assert api._split_notes([longer], NOTE_TEMPLATES) == ([longer], [])


def test_an_unknown_band_range_is_refused():
    with pytest.raises(ValueError, match="'iso' or 'extended'"):
        api.run_scattering_lab(_lab_disc(), band_range="narrow")


def test_without_trimesh_the_lab_names_kirchhoff(monkeypatch):
    monkeypatch.setitem(sys.modules, "trimesh", None)
    # a ValueError, because the service answers that with its message and an ImportError with a traceback
    with pytest.raises(ValueError, match="or use kirchhoff"):
        api.run_scattering_lab(_lab_disc(), preset="survey", settings={"n_rays": 100})


def _geometric_result():
    return call("run_scattering_lab", _lab_disc(), preset="survey", settings={"n_rays": 4000})["result"]


@needs_raycaster
def test_polar_balloon_of_a_flat_disc_points_its_peak_to_the_specular_direction():
    result = _geometric_result()
    preview = 1 if len(result.polar_source_indices) > 1 else 0
    index = result.polar_source_indices[preview]
    colatitude, azimuth = np.radians(result.source_colatitude[index]), np.radians(result.source_azimuth[index])
    source = np.array([np.sin(colatitude) * np.cos(azimuth), np.sin(colatitude) * np.sin(azimuth), np.cos(colatitude)])
    mirror = np.array([-source[0], -source[1], source[2]])
    balloon = call("polar_balloon", result, preview=preview, octave=1000, body="reference")
    mesh = balloon["mesh"]
    vertices = np.array(mesh.vertices_attributes("xyz"))
    faces = [mesh.face_vertices(f) for f in mesh.faces()]
    assert len(balloon["levels"]) == len(vertices) == len(result.receiver_directions)
    assert all(0 <= i < len(vertices) for face in faces for i in face)
    peak = vertices[np.argmax(np.linalg.norm(vertices, axis=1))]
    angle = np.degrees(np.arccos(np.clip(peak @ mirror / np.linalg.norm(peak), -1, 1)))
    assert angle <= 10.0
    assert np.allclose(balloon["source"], source * 1.2)
    assert balloon["label"] == "θ {:g}°, φ {:g}°, 1000 Hz, reference".format(result.source_colatitude[index], result.source_azimuth[index])
    # the faces point outward, and none uses the pole point added to close the hull: seen on the unit directions the
    # vertices move along: that check does not depend on the shape of the spike (the centroid of the vertices holds here
    # too, but it is only meaningful for a roughly round balloon)
    directions = vertices / np.linalg.norm(vertices, axis=1)[:, np.newaxis]
    for face in faces:
        a, b, c = directions[face[:3]]
        assert np.cross(b - a, c - a) @ (a + b + c) > 0


def _balloon_geometry(balloon):
    mesh = balloon["mesh"]
    vertices = np.array(mesh.vertices_attributes("xyz"))
    faces = np.array([mesh.face_vertices(f)[:3] for f in mesh.faces()])
    return vertices, faces


@needs_raycaster
def test_a_dense_balloon_is_a_valid_mesh_and_its_radius_is_linear_in_the_level_between_the_floor_and_0_dB():
    import copy
    from scipy.spatial import cKDTree

    result = copy.deepcopy(_geometric_result())
    directions = np.asarray(result.receiver_directions, dtype=float)
    # from +3 dB at the pole to -60 dB at the horizon: cells above 0 dB, between the floor and 0 dB and below the floor
    smooth = 3.0 - 63.0 * (1 - directions[:, 2]) ** 1.3 - 2.0 * directions[:, 0] ** 2
    result.polar_sample_db[0, result.octave_bands.index(1000)] = smooth

    for radius, floor_db in ((1.0, -30.0), (2.0, -40.0)):
        balloon = call("polar_balloon", result, preview=0, octave=1000, radius=radius, floor_db=floor_db)
        vertices, faces = _balloon_geometry(balloon)
        levels = np.array(balloon["levels"])
        assert np.allclose(levels, smooth, atol=0.051)  # the wire keeps a tenth of a dB
        assert (levels > 0).any() and (levels < floor_db).any() and ((levels > floor_db) & (levels < 0)).sum() >= 10
        radii = np.linalg.norm(vertices, axis=1)
        # 3 % at and below the floor, linear between, the radius at 0 dB and above (the levels are the ones the tool
        # returned)
        expected = radius * (0.03 + 0.97 * np.clip(1 - levels / floor_db, 0.0, 1.0))
        assert np.allclose(radii, expected, atol=2e-3 * radius)
        assert radii.max() == pytest.approx(radius, abs=1e-9)
        assert radii.min() == pytest.approx(0.03 * radius, abs=1e-9)
        order = np.argsort(levels)
        assert np.all(np.diff(radii[order]) >= -1e-12)
        # the mesh is valid: distinct vertices, faces with an area
        assert cKDTree(vertices).query(vertices, k=2)[0][:, 1].min() > 1e-6
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2).min() > 1e-12

    # the faces of a smooth balloon (a mild level field) point away from its centre
    result.polar_sample_db[0, result.octave_bands.index(1000)] = -25.0 * (1 - directions[:, 2]) - 3.0 * directions[:, 0] ** 2
    vertices, faces = _balloon_geometry(call("polar_balloon", result, preview=0, octave=1000))
    centre = vertices.mean(axis=0)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    assert np.all(np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c - 3 * centre) > 0)


@needs_raycaster
def test_polar_balloon_refuses_an_octave_that_was_not_simulated():
    result = _geometric_result()
    with pytest.raises(ValueError, match="8000"):
        api.polar_balloon(result, octave=8000)
    with pytest.raises(ValueError, match="'sample' or 'reference'"):
        api.polar_balloon(result, body="both")
    with pytest.raises(ValueError, match="preview"):
        api.polar_balloon(result, preview=len(result.polar_source_indices))
    for radius in (0, float("nan")):
        with pytest.raises(ValueError, match="radius is a positive length, not"):
            call("polar_balloon", result, radius=radius)
    with pytest.raises(ValueError, match="floor_db is a negative level in dB, not"):
        call("polar_balloon", result, floor_db=0)


# ---------------------------------------------------------------------------
# The coefficient lab: the orientation of the object (final review, I1)
# ---------------------------------------------------------------------------


def _closed_box(x=1.2, y=0.8, z=0.3):
    from compas.geometry import Box

    return Mesh.from_shape(Box(x, y, z, Frame([x / 2, y / 2, z / 2], [1, 0, 0], [0, 1, 0])))


def _on_the_wall(mesh):
    """``mesh`` turned 90 degrees about X and moved: what lay on the floor now stands on a wall at y = 4, facing -y, and
    the frame of that wall."""
    from compas.geometry import Rotation
    from compas.geometry import Translation

    turn = Rotation.from_axis_and_angle([1, 0, 0], np.pi / 2, point=[0, 0, 0]).concatenated(Translation.from_vector([2, 4, 1.0]))
    return mesh.transformed(turn), Frame([2, 4, 1.0], [1, 0, 0], [0, 0, 1])


def _wavy_panel(n=13):
    """An open relief panel, 0.6 m square, z = 0.04 sin(2 pi x / 0.2)."""
    xs = np.linspace(-0.3, 0.3, n)
    vertices = [[xs[i], xs[j], 0.04 * np.sin(2 * np.pi * xs[i] / 0.2)] for j in range(n) for i in range(n)]
    faces = [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i] for j in range(n - 1) for i in range(n - 1)]
    return Mesh.from_vertices_and_faces(vertices, faces)


def test_a_frame_crosses_the_wire_to_the_worker():
    frame = Frame([2, 4, 1.0], [1, 0, 0], [0, 0, 1])
    sample = call("make_scattering_sample", _on_the_wall(_closed_box())[0], frame=frame)
    assert sample.diameter == pytest.approx(np.hypot(1.2, 0.8))


@needs_raycaster
def test_a_box_on_a_wall_is_the_box_on_the_floor_when_its_frame_is_given():
    floor = call("make_scattering_sample", _closed_box())
    wall_mesh, frame = _on_the_wall(_closed_box())
    wall = call("make_scattering_sample", wall_mesh, frame=frame)
    assert wall.diameter == pytest.approx(floor.diameter)
    assert wall.structural_depth == pytest.approx(floor.structural_depth)
    results = [api.run_scattering_lab(s, "geometric", preset="survey", settings={"n_rays": 2000}) for s in (floor, wall)]
    assert results[1]["scattering_coefficients"] == pytest.approx(results[0]["scattering_coefficients"], abs=1e-3)


def test_the_reference_is_turned_with_the_mesh():
    from lab_shapes import bumped_box

    from compas.geometry import Rotation
    from compas.geometry import Translation

    turn = Rotation.from_axis_and_angle([1, 0, 0], np.pi / 2, point=[0, 0, 0]).concatenated(Translation.from_vector([2, 4, 1.0]))
    frame = Frame([2, 4, 1.0], [1, 0, 0], [0, 0, 1])
    floor = api.make_scattering_sample(bumped_box(), reference=bumped_box(bump=0))
    wall = api.make_scattering_sample(bumped_box().transformed(turn), reference=bumped_box(bump=0).transformed(turn), frame=frame)
    assert wall.reference_kind == floor.reference_kind == "proxy"
    assert wall.structural_depth == pytest.approx(floor.structural_depth)


def test_a_disc_tile_is_turned_with_its_frame():
    from lab_shapes import sine_tile

    tile = sine_tile(0.1, 0.01)
    wall_tile, frame = _on_the_wall(tile)
    floor = api.make_scattering_sample(tile, mode="disc", diameter=0.4, period=[0.1, 0.05])
    wall = api.make_scattering_sample(wall_tile, mode="disc", diameter=0.4, period=[0.1, 0.05], frame=frame)
    assert wall.structural_depth == pytest.approx(floor.structural_depth)


def test_the_world_xy_frame_changes_nothing():
    plain_sample = api.make_scattering_sample(_closed_box())
    framed = api.make_scattering_sample(_closed_box(), frame=Frame.worldXY())
    assert framed.diameter == plain_sample.diameter and framed.structural_depth == plain_sample.structural_depth
    assert framed.sample.number_of_faces() == plain_sample.sample.number_of_faces()


def test_a_frame_that_is_not_a_frame_is_a_readable_error():
    with pytest.raises(ValueError, match="frame"):
        api.make_scattering_sample(_closed_box(), frame=[0, 0, 1])


def test_a_relief_lying_on_the_wrong_plane_is_told_to_lie_on_xy():
    wall_mesh, frame = _on_the_wall(_wavy_panel())
    with pytest.raises(ValueError, match="the footprint has no area: lay the object on the XY plane"):
        api.make_scattering_sample(wall_mesh)
    # given its plane it is a sample as any other
    assert api.make_scattering_sample(wall_mesh, frame=frame).diameter == pytest.approx(api.make_scattering_sample(_wavy_panel()).diameter)


@needs_raycaster
def test_polar_balloon_takes_a_held_result_by_its_guid():
    result = _geometric_result()  # run_scattering_lab holds the result it made
    by_guid = api.polar_balloon(str(result.guid), preview=1, octave=1000)
    assert by_guid["label"] == api.polar_balloon(result, preview=1, octave=1000)["label"]
    assert len(by_guid["levels"]) == len(result.receiver_directions)


def test_a_guid_the_worker_does_not_hold_asks_for_the_result_itself():
    # the plugin's LabRequests.NotHeld starts the same: it then sends the result
    assert api.NOT_HELD == "result not held:"
    with pytest.raises(ValueError, match="^result not held: 00000000-"):
        api.polar_balloon("00000000-0000-4000-8000-000000000000")


@needs_raycaster
def test_the_worker_lets_the_least_recently_used_results_go_beyond_its_budget(monkeypatch):
    first, second = _geometric_result(), _geometric_result()
    monkeypatch.setattr(api, "_HELD_BYTES", api._polar_bytes(first) + api._polar_bytes(second) // 2)
    api._hold(first)
    api._hold(second)  # over the budget: the first goes
    with pytest.raises(ValueError, match=api.NOT_HELD):
        api.polar_balloon(str(first.guid))
    assert api.polar_balloon(str(second.guid))["mesh"] is not None
    api.polar_balloon(first)  # sent again, it is held again
    assert api.polar_balloon(str(first.guid))["mesh"] is not None


def _fixture_result():
    import base64

    return pb_load_bts(base64.b64decode((Path(__file__).parent / "pb_fixtures" / "scattering_result.b64").read_text()))


def _centre_of_a_run(monkeypatch, sample):
    import compas_acoustics.lab

    made = _fixture_result()
    monkeypatch.setattr(compas_acoustics.lab, "measure_scattering", lambda *args, **kwargs: made)
    return call("run_scattering_lab", sample, preset="survey")["result"].generation["sample_centre"]


def test_a_run_records_the_centre_of_a_sample_off_the_origin(monkeypatch):
    from compas.geometry import Translation

    box = call("make_scattering_sample", _closed_box().transformed(Translation.from_vector([3, 1, 0])))
    # the footprint's centroid in x and y, the top in z (the box's bottom is moved to z = -baseplate)
    assert _centre_of_a_run(monkeypatch, box) == pytest.approx([3.6, 1.4, 0.29])
    panel = call("make_scattering_sample", _wavy_panel().transformed(Translation.from_vector([2, 3, 0.5])))
    assert _centre_of_a_run(monkeypatch, panel) == pytest.approx([2.0, 3.0, 0.08])


def test_a_run_records_the_centre_of_a_sample_given_its_plane_where_the_sample_is_drawn(monkeypatch):
    from compas.geometry import Transformation

    # the box of the floor at x 3 to 4.2, y 1 to 1.8, put on a wall at y = 4 facing -y
    frame = Frame([2, 4, 1.0], [1, 0, 0], [0, 0, 1])
    floor_box = _closed_box().transformed(Transformation.from_frame_to_frame(Frame.worldXY(), Frame([3, 1, 0], [1, 0, 0], [0, 1, 0])))
    wall = call("make_scattering_sample", floor_box.transformed(Transformation.from_frame_to_frame(Frame.worldXY(), frame)), frame=frame)
    # drawn, as the lab measures it, on the world XY plane where it lay before it was put on the wall
    assert _centre_of_a_run(monkeypatch, wall) == pytest.approx([3.6, 1.4, 0.29])


def test_polar_balloon_gives_the_centre_its_result_records():
    result = _fixture_result()
    assert call("polar_balloon", result, preview=0, octave=result.octave_bands[0])["centre"] is None
    result.generation["sample_centre"] = [1.0, 2.0, 0.3]
    assert call("polar_balloon", result, preview=0, octave=result.octave_bands[0])["centre"] == [1.0, 2.0, 0.3]


def _box_at_3_1_with_a_bottom_corner_at(z):
    from compas.geometry import Translation

    box = _closed_box().transformed(Translation.from_vector([3, 1, 0]))
    corner = next(v for v in box.vertices() if box.vertex_attribute(v, "z") == 0)
    box.vertex_attribute(corner, "z", z)
    return box


@pytest.mark.parametrize("z", [1e-8, -1e-8, -5e-7])
def test_the_centre_takes_a_bottom_as_flat_as_the_lab_does(monkeypatch, z):
    sample = call("make_scattering_sample", _box_at_3_1_with_a_bottom_corner_at(z))
    centre = _centre_of_a_run(monkeypatch, sample)
    assert centre[:2] == pytest.approx([3.6, 1.4], abs=1e-6)
    assert centre[2] == pytest.approx(0.29 - min(z, 0.0), abs=1e-9)


def test_a_centre_that_cannot_be_found_never_costs_the_run(monkeypatch):
    import compas_acoustics.lab

    def broken(sample):
        raise ZeroDivisionError("Weights sum to zero")

    made = _fixture_result()
    monkeypatch.setattr(compas_acoustics.lab, "measure_scattering", lambda *args, **kwargs: made)
    monkeypatch.setattr(api, "_sample_centre", broken)
    out = call("run_scattering_lab", call("make_scattering_sample", _closed_box()), preset="survey")
    assert out["result"].guid == made.guid and "sample_centre" not in out["result"].generation
    assert out["scattering_coefficients"] == made.scattering_coefficients


def test_auralise_relative_names_the_connected_pairs_it_leaves_out_of_the_gain():
    irs = two_sources_one_receiver()
    irs[1] = decay(source=Source("b", 2, 1, 1.5), receiver=irs[1].receiver, level=0.25, seed=1, sound_file=VIOLA)
    result = call("auralise", irs, None, [1], ["0_1"])
    assert "Left out of the relative level, no sound on their Source or on Auralise: source 'a' to receiver 'rec'." in result["warnings"]
    irs[0] = decay(source=Source("a", 1, 1, 1.5), receiver=irs[0].receiver, sound_file=VIOLA)
    assert not [w for w in call("auralise", irs, None, [1], ["0_1"])["warnings"] if w.startswith("Left out")]


def test_a_sources_missing_sound_file_says_to_choose_it_again_on_the_source(tmp_path):
    missing = str(tmp_path / "moved.wav")
    with pytest.raises(ValueError, match=r"^The sound file .*moved\.wav does not exist\. .*Choose it again on the Source's Anechoic sound dropdown\.$"):
        api.make_source("s", [0, 0, 0], sound_file=missing)
    irs = two_sources_one_receiver()
    irs[0].source._sound_file = missing  # a file moved since the source was made
    with pytest.raises(ValueError, match=r"Choose it again on the Source's Anechoic sound dropdown\.$"):
        api.auralise(irs, None, [0], ["0_0"])
    # Auralise's own sound keeps its wording
    with pytest.raises(ValueError, match=r"^The sound file .*moved\.wav does not exist\. Bundled sounds: [a-z_, ]+\.$"):
        api.auralise(two_sources_one_receiver(), missing, [0], ["0_0"])
