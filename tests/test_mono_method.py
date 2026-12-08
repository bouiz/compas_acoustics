import threading
import warnings

import numpy as np
import pyroomacoustics as pra
import pytest
from compas.datastructures import Mesh

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObject
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.simulation_methods import Mono
from compas_acoustics.simulation_methods import SimulationContext
from compas_acoustics.room.raytracing import default_duration
from compas_acoustics.room.raytracing import image_source_rirs
from compas_acoustics.room.raytracing import ray_traced_run
from compas_acoustics.room.diffuse import DiffuseFieldWarning
from compas_acoustics.room.geometry import RoomGeometry

FS = 48000
SOURCE = np.array([1.5, 1.5, 1.6])
RECEIVER = np.array([5.0, 3.0, 1.5])
WALL = AcousticMaterial("wall", 0.2, 0.1)
SMOOTH = AcousticMaterial("smooth", 0.2, [0.0] * 7)


def scene_of(materials=WALL, leaves=6):
    scene = Scene("test")
    room = AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=materials)
    scene.add_acoustic_objects(room[:leaves])
    return scene


def geometry(materials=WALL):
    return RoomGeometry.from_scene(scene_of(materials))


def traced(g, sources=(SOURCE,), receivers=(RECEIVER,), **kwargs):
    kwargs.setdefault("n_rays", 2000)
    kwargs.setdefault("duration", 0.5)
    return ray_traced_run(
        g,
        [pra.SoundSource(np.asarray(s, dtype=float)) for s in sources],
        np.array(receivers, dtype=float).T,
        FS,
        **kwargs,
    ).responses


def test_one_response_per_microphone_and_source():
    rirs = traced(geometry(), sources=(SOURCE, [5.5, 1.0, 2.0]), receivers=(RECEIVER, [2.0, 4.0, 1.2]))
    assert len(rirs) == 2
    assert all(len(row) == 2 for row in rirs)
    assert all(r.shape == (24000,) for row in rirs for r in row)


def test_the_default_length_comes_from_eyring():
    g = geometry()
    expected = default_duration(g, air_absorption=True)
    assert 0.5 <= expected <= 12.0
    ((rir,),) = traced(g, duration=None, n_rays=500)
    assert rir.shape == (round(expected * FS),)


def test_an_open_room_gets_the_fixed_default():
    with pytest.warns(UserWarning):
        g = RoomGeometry.from_scene(scene_of(leaves=5))
    assert default_duration(g, air_absorption=True) == 10.0


def test_a_long_predicted_rt_warns_that_the_run_will_be_slow():
    # alpha 0.01 everywhere: a reverberation chamber, RT about 12 s at 125 Hz, the response capped at 12 s
    chamber = AcousticMaterial("chamber", 0.01, 0.1)
    with pytest.warns(UserWarning, match=r"Predicted reverberation time [0-9.]+ s at [0-9.]+ Hz") as caught:
        assert default_duration(geometry(chamber), air_absorption=True) == 12.0
    assert "absorption" in str(caught[0].message) and "duration" in str(caught[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default_duration(geometry(), air_absorption=True)


def test_a_fully_absorbing_surface_has_a_finite_default():
    window = AcousticMaterial("window", 1.0, 0.1)
    materials = {"floor": WALL, "ceiling": window, "left_wall": WALL, "right_wall": WALL, "front_wall": WALL, "back_wall": WALL}
    assert 0.5 <= default_duration(geometry(materials), air_absorption=True) <= 12.0


def uniform(scattering=0.15):
    """A 5 x 4 x 3 m shoebox with alpha 0.15 and the given scattering on every surface."""
    material = AcousticMaterial("uniform", 0.15, [scattering] * 7)
    scene = Scene("uniform")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(5, 4, 3, materials=material))
    return RoomGeometry.from_scene(scene)


def traced_uniform(g, **kwargs):
    kwargs.setdefault("n_rays", 2000)
    kwargs.setdefault("duration", 0.6)
    kwargs.setdefault("air_absorption", False)
    return traced(g, sources=([1.2, 1.0, 1.3],), receivers=([3.5, 2.8, 1.6],), **kwargs)[0][0]


def test_ray_tracing_is_stochastic_across_seeds():
    """Different seeds are different draws of the same room."""
    a = traced_uniform(uniform(), max_order=6, seed=1)
    b = traced_uniform(uniform(), max_order=6, seed=2)
    assert not np.array_equal(a, b)
    assert np.isclose(np.sum(a**2), np.sum(b**2), rtol=0.25)


def test_the_duration_must_be_positive():
    with pytest.raises(ValueError, match="duration"):
        traced_uniform(uniform(), duration=0.0)


def test_there_is_a_tail_beyond_the_image_source_order():
    """The ray tracer gives energy past the end of a low image-source order."""
    rir = traced_uniform(uniform(), max_order=4, duration=0.8)
    assert np.sum(rir[int(0.4 * FS) :] ** 2) > 0.0


def test_a_material_without_scattering_ray_traces_with_the_default():
    ((rir,),) = traced(geometry(AcousticMaterial("bare", 0.2)), seed=1)
    assert np.all(np.isfinite(rir)) and np.sum(rir**2) > 0.0


def simulator(receiver=None, materials=WALL, leaves=6):
    scene = scene_of(materials, leaves)
    scene.add_source(Source("src", *SOURCE))
    scene.add_receiver(receiver or Receiver("rec", *RECEIVER))
    return scene


def test_ray_tracing_returns_mono_responses_at_48_khz():
    scene = simulator()
    rirs = scene.simulate(Mono(image_source_order=2, ray_tracing=True, n_rays=2000, seed=1, duration=0.5))
    (ir,) = rirs.values()
    assert ir.ir.shape == (24000,)
    expected = {"method": "mono", "scale": "package", "ray_tracing": True, "air_absorption": True, "image_source_order": 2}
    assert expected.items() <= ir.generation.items()
    assert ir.sampling_rate == FS
    assert scene.impulse_responses("data") == rirs
    assert scene.get_impulse_response(ir.source, ir.receiver) is ir


def test_a_vertical_receiver_still_ray_traces():
    scene = simulator(receiver=Receiver("rec", *RECEIVER, direction=[0, 0, 1]))
    assert len(scene.simulate(Mono(image_source_order=1, ray_tracing=True, n_rays=500, duration=0.2))) == 1


def test_an_open_scene_still_ray_traces():
    with pytest.warns(UserWarning):
        scene = simulator(leaves=5)
        rirs = scene.simulate(Mono(image_source_order=1, ray_tracing=True, n_rays=500, duration=0.2))
    assert all(np.all(np.isfinite(ir.ir)) for ir in rirs.values())


# ---------------------------------------------------------- the method --
@pytest.mark.parametrize("ray_tracing", [False, True])
def test_both_modes_meet_the_contract(assert_meets_contract, ray_tracing):
    scene = simulator()
    options = {"n_rays": 2000, "duration": 0.4, "seed": 1} if ray_tracing else {}
    method = Mono(image_source_order=2, ray_tracing=ray_tracing, **options)
    assert_meets_contract(scene.simulate(method), SimulationContext.from_scene(scene), method)


def test_ism_and_ray_tracing_share_the_direct_sound():
    scene = simulator()
    (ism,) = scene.simulate(Mono(image_source_order=2, air_absorption=False, ray_tracing=False)).values()
    (traced,) = scene.simulate(Mono(image_source_order=2, air_absorption=False, ray_tracing=True, n_rays=2000, duration=0.4, seed=1)).values()
    n = ism.direct_sound_index()
    assert n == traced.direct_sound_index()
    a, b = ism.denormalized(), traced.denormalized()
    assert np.argmax(np.abs(a[: n + 50])) == np.argmax(np.abs(b[: n + 50])) == n
    # the ray tracer adds its noise from t = 0
    assert b[n] == pytest.approx(a[n], rel=0.1)


def test_ray_tracing_settings_without_ray_tracing_raise():
    with pytest.raises(ValueError, match="n_rays"):
        Mono(ray_tracing=False, n_rays=1000)
    with pytest.raises(ValueError, match="duration"):
        Mono(ray_tracing=False, duration=0.5)
    Mono(ray_tracing=False, n_rays=None)  # the default, given explicitly, is fine


def test_image_sources_need_no_scattering():
    scene = simulator(materials=AcousticMaterial("bare", 0.2))
    assert len(scene.simulate(Mono(image_source_order=2, ray_tracing=False))) == 1


def test_default_duration_follows_the_predicted_rt():
    from compas_acoustics.room.diffuse import predicted_rt

    g = geometry()
    rt = float(np.max(predicted_rt(g, air_absorption=True, warn=False)))
    # 1.5 times the longest Eyring RT within 0.5 to 12 s
    assert default_duration(g, air_absorption=True) == pytest.approx(np.clip(1.5 * rt, 0.5, 12.0))
    assert default_duration(g, air_absorption=True, factor=2.5) == pytest.approx(np.clip(2.5 * rt, 0.5, 12.0))


def test_a_source_outside_the_room_warns_and_prints_nothing(capsys):
    scene = simulator()
    scene.add_source(Source("outside", 9.0, 1.5, 1.6))
    with pytest.warns(UserWarning, match="outside"):
        rirs = scene.simulate(Mono(image_source_order=1, ray_tracing=True, n_rays=500, duration=0.2))
    assert len(rirs) == 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("seconds, message", [(30.0, None), (30.1, "tens of seconds"), (120.0, "tens of seconds"), (120.1, "minutes"), (3600.0, "minutes"), (3600.1, "hours")])
def test_the_search_warns_above_30_seconds_and_names_minutes_and_hours(monkeypatch, seconds, message):
    from types import SimpleNamespace

    from compas_acoustics.simulation_methods import base

    monkeypatch.setattr(base, "image_source_search_seconds", lambda n_faces, order, n_receivers: seconds)
    geometry = SimpleNamespace(faces=range(19))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        base._warn_if_the_search_is_slow(geometry, 6, 4)
    if message is None:
        assert caught == []
    else:
        (warning,) = caught
        assert f"may take {message} or more" in str(warning.message)
        assert "about 10x per order, and with the number of receivers, here 4" in str(warning.message)


def test_the_search_estimate_grows_with_the_faces_the_order_and_the_receivers():
    from compas_acoustics.simulation_methods.base import image_source_search_seconds as seconds

    assert seconds(190, 3, 4) == pytest.approx(4 * seconds(190, 3))
    assert seconds(190, 3) == pytest.approx(100 * seconds(190, 2))
    assert seconds(380, 2) == pytest.approx(8 * seconds(190, 2))


def test_a_slow_image_source_search_warns_before_it_starts(monkeypatch):
    from compas.datastructures import Mesh
    from compas.geometry import Box
    from compas.geometry import Frame

    from compas_acoustics import AcousticObject
    from compas_acoustics.simulation_methods import Mono as Method

    scene = simulator()
    for i in range(3):
        scene.add_acoustic_object(AcousticObject(Mesh.from_shape(Box(0.8, 0.8, 1.0, Frame([2.0 + 1.5 * i, 4.0, 0.5]))), WALL, name=f"box{i}", role="obstacle"))
    monkeypatch.setattr("compas_acoustics.simulation_methods.pra.image_source_rirs", lambda *a, **k: pytest.fail("searched"))
    with pytest.warns(UserWarning, match="image source search over 42 faces up to order 7 may take minutes"), pytest.raises(pytest.fail.Exception):
        scene.simulate(Method(image_source_order=7, ray_tracing=False))


def test_ray_tracing_runs_in_the_medium():
    from compas_acoustics import AirConditions

    g = geometry(SMOOTH)
    ((cold,),) = traced(g, air=AirConditions(temperature=0.0), seed=42)
    ((default,),) = traced(g, seed=42)
    assert not np.allclose(cold, default)


def test_the_default_duration_follows_the_medium():
    from compas_acoustics import AirConditions

    g = geometry()
    assert default_duration(g, air_absorption=True, air=None) == default_duration(g, air_absorption=True)
    dry = default_duration(g, air_absorption=True, air=AirConditions(humidity=10.0))
    assert dry != default_duration(g, air_absorption=True)


def test_a_response_shorter_than_its_reverberation_time_warns():
    """The buffer comes from Eyring; a response cut shorter than its decay warns."""
    scene = simulator()
    with pytest.warns(UserWarning, match="less than 2/3 of their reverberation time"):
        scene.simulate(Mono(duration=0.15, n_rays=2000, seed=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DiffuseFieldWarning)
        scene.simulate(Mono(n_rays=2000, seed=1))


HARD = AcousticMaterial("hard", 0.02, 0.1)
SOFT = AcousticMaterial("soft", 0.9, 0.1)
# hard walls between an absorbing floor and ceiling: the horizontal decay outlasts Eyring's prediction
OUTRUNS_EYRING = {"floor": SOFT, "ceiling": SOFT, "left_wall": HARD, "right_wall": HARD, "front_wall": HARD, "back_wall": HARD}
IN_THE_CORNER = Receiver("rec", 6.0, 1.0, 1.5)


def test_the_default_ray_count_follows_the_room_volume():
    """Vorlaender (2020, Eq. 11.20) on the hybrid's directions, at least MIN_RAYS: small rooms keep the floor."""
    from compas_acoustics.room.raytracing import MIN_RAYS
    from compas_acoustics.room.raytracing import _traced_room
    from compas_acoustics.room.raytracing import default_rays

    assert Mono().n_rays is None
    counts = []
    for size in ((7, 5, 3), (30, 20, 10)):
        scene = Scene("rays")
        scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(*size, materials=WALL))
        g = RoomGeometry.from_scene(scene)
        room, _, _ = _traced_room(g, [pra.SoundSource(SOURCE)], RECEIVER.reshape(3, 1), FS, None, 1, 0.5, None, 0.5, 1e-7, True, 1, None)
        assert room.rt_args["n_rays"] == default_rays(room.get_volume(), 0.5, room.c)
        counts.append(room.rt_args["n_rays"])
    assert counts[0] == MIN_RAYS < counts[1]


def test_a_default_duration_lengthens_until_the_response_holds_its_decay():
    from compas_acoustics.analyser import Analyser

    scene = simulator(IN_THE_CORNER, OUTRUNS_EYRING)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DiffuseFieldWarning)
        (ir,) = scene.simulate(Mono(n_rays=2000, seed=1)).values()
    length = ir.ir.shape[0] / FS
    assert length > default_duration(RoomGeometry.from_scene(scene), air_absorption=True)
    assert length >= 2.0 / 3.0 * np.nanmax(np.asarray(Analyser(ir).reverberation_times()["T30"], dtype=float))


def test_a_lengthened_run_searches_once_and_is_the_run_at_its_length(monkeypatch):
    import compas_acoustics.simulation_methods.pra as module

    runs, searches = [], []
    run, search = module.ray_traced_run, pra.Room.image_source_model
    monkeypatch.setattr(module, "ray_traced_run", lambda *args, **kwargs: runs.append((args, kwargs)) or run(*args, **kwargs))
    monkeypatch.setattr(pra.Room, "image_source_model", lambda room: searches.append(room) or search(room))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiffuseFieldWarning)
        (ir,) = simulator(IN_THE_CORNER, OUTRUNS_EYRING).simulate(Mono(n_rays=2000, seed=1, normalize=False)).values()
    assert len(runs) > 1
    assert len(searches) == 1
    args, kwargs = runs[-1]
    ((alone,),) = run(*args, **dict(kwargs, searched=None)).responses
    assert np.array_equal(ir.ir, alone)


@pytest.mark.parametrize("order", [0, 3])
def test_a_run_that_takes_over_a_search_is_the_run_that_searches(monkeypatch, order):
    """Bit for bit, although the search draws from the generator the tail's noise is drawn from. A panel hides the
    first source from both microphones: at order 0 the search finds it no image."""
    scene = scene_of()
    panel = Mesh.from_vertices_and_faces([[3.5, 1.5, 0.3], [3.5, 3.5, 0.3], [3.5, 3.5, 2.4], [3.5, 1.5, 2.4]], [[0, 1, 2, 3]])
    scene.add_acoustic_object(AcousticObject(panel, WALL, name="panel", role="obstacle"))
    g = RoomGeometry.from_scene(scene)
    mics = np.array([[5.5, 2.4, 1.2], [6.0, 2.8, 1.5]]).T

    def run(duration, **kwargs):
        sources = [pra.SoundSource(np.array(position)) for position in ([1.5, 2.5, 1.5], [2.5, 4.6, 1.6])]
        return ray_traced_run(g, sources, mics, FS, max_order=order, duration=duration, n_rays=2000, seed=3, directions=[np.eye(3), -np.eye(3)], **kwargs)

    alone, shorter = run(0.6), run(0.4)
    monkeypatch.setattr(pra.Room, "image_source_model", lambda room: pytest.fail("searched again"))
    taken = run(0.6, searched=shorter.room)
    assert bool(alone.room.visibility[0].any()) == (order > 0)
    assert alone.room.visibility[1].any()
    for m in range(2):
        for s in range(2):
            assert np.array_equal(taken.responses[m][s], alone.responses[m][s])
            assert np.array_equal(taken.histograms[m][s].energy, alone.histograms[m][s].energy)
    for found, expected in zip(taken.room.sources, alone.room.sources):
        for name in ("images", "orders", "walls", "damping", "directions"):
            assert np.array_equal(getattr(found, name), getattr(expected, name))
    for found, expected in zip(taken.room.visibility, alone.room.visibility):
        assert np.array_equal(found, expected)


@pytest.mark.parametrize("meanwhile", ["another run", "an inside test"])
def test_a_run_is_the_run_alone_whatever_another_thread_does_meanwhile(monkeypatch, meanwhile):
    """pyroomacoustics seeds and draws process-wide. The run stops before its noise is drawn, for as long as the other
    thread needs: for another run, or to ask a room whether a point is inside, which draws too."""
    import compas_acoustics.room.raytracing as module

    def responses(scene):
        return [ir.ir for ir in scene.simulate(Mono(n_rays=2000, duration=0.5, seed=1)).values()]

    scene, other = simulator(), simulator(Receiver("rec", 2.0, 4.0, 1.2))
    room = geometry().to_pra(FS, 1)
    alone = responses(scene), responses(other)
    stopped, done, got = threading.Event(), threading.Event(), []
    compose = module._pair_responses

    def stopping_once(searched):
        if not stopped.is_set():
            stopped.set()
            done.wait(1.0)
        return compose(searched)

    def meanwhile_run():
        stopped.wait()
        got.append(responses(other) if meanwhile == "another run" else room.is_inside(RECEIVER))
        done.set()

    monkeypatch.setattr(module, "_pair_responses", stopping_once)
    thread = threading.Thread(target=meanwhile_run)
    thread.start()
    mine = responses(scene)
    thread.join()
    assert np.array_equal(mine, alone[0])
    assert meanwhile == "an inside test" or np.array_equal(got[0], alone[1])


def test_a_given_duration_is_kept_and_warns_when_it_cuts_the_decay():
    scene = simulator(IN_THE_CORNER, OUTRUNS_EYRING)
    with pytest.warns(UserWarning, match="less than 2/3 of their reverberation time"):
        (ir,) = scene.simulate(Mono(n_rays=2000, seed=1, duration=0.5)).values()
    assert ir.ir.shape[0] == round(0.5 * FS)


def _decay_response(reverberation_time, seconds, seed=0, fs=48000):
    from compas_acoustics import ImpulseResponse
    from compas_acoustics import Receiver
    from compas_acoustics import Source

    t = np.arange(int(seconds * fs)) / fs
    ir = np.random.default_rng(seed).standard_normal(t.size) * 10 ** (-3 * t / reverberation_time)
    return ImpulseResponse("r", Source("s", 0, 0, 0), Receiver("m", 1, 1, 1), ir, fs, normalized=False)


def test_a_response_of_two_thirds_of_its_reverberation_time_is_long_enough():
    """T30's fit ends 35 dB down, at 0.58 of the reverberation time: 0.76 of it passes, 0.6 warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        Mono._warn_if_cut_short(*Mono._length_and_rt({"k": _decay_response(2.5, 1.9)}, 48000), lengthened=False)
    with pytest.warns(UserWarning, match="less than 2/3 of their reverberation time"):
        Mono._warn_if_cut_short(*Mono._length_and_rt({"k": _decay_response(2.5, 1.5)}, 48000), lengthened=False)


def test_the_image_source_backend_is_what_the_method_returns_without_ray_tracing():
    """Both pyroomacoustics paths live side by side in room.raytracing; the method only wraps them."""
    from compas_acoustics.room.pra import source_to_pra

    scene = Scene("is")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(7, 5, 3, materials=WALL))
    scene.add_source(Source("s", *SOURCE))
    scene.add_receiver(Receiver("r", *RECEIVER))
    (ir,) = scene.simulate(Mono(image_source_order=2, ray_tracing=False, normalize=False)).values()
    context = SimulationContext.from_scene(scene)
    ((raw,),) = image_source_rirs(context.geometry, [source_to_pra(s) for s in context.sources], RECEIVER.reshape(3, 1), FS, max_order=2, air_absorption=True)
    np.testing.assert_array_equal(raw, ir.denormalized())
