import warnings

import numpy as np
import pytest
from compas.data import json_dumps
from compas.data import json_loads

from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import EnergyMap
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.defaults import Defaults

A_WEIGHTS = [-16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1]


def shoebox(dims, alpha, scattering, sources, spl=80.0):
    scene = Scene("map")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(*dims, materials=AcousticMaterial("m", alpha, scattering)))
    for i, position in enumerate(sources):
        source = Source(f"s{i}", *position)
        source.spl = spl
        scene.add_source(source)
    return scene


def test_the_rays_give_every_point_its_target_of_hits_within_a_floor_and_a_cap():
    import math

    from compas_acoustics.energy_map import map_rays

    c = Defaults().DEFAULT_SPEED_OF_SOUND
    # Vorlaender (2008) Eq. 11.12 over the response length: a ray of length cT crosses a sphere of radius 0.5 m
    # cT pi r^2 / V times
    assert map_rays(12000.0, 5.0) == math.ceil(16000 * 12000.0 / (math.pi * 0.25 * c * 5.0))
    assert map_rays(105.0, 0.8) == 20000
    assert map_rays(1e6, 1.0) == 250000


def test_the_rays_are_traced_to_one_receiver_per_metre_cell_of_the_map():
    from compas_acoustics import energy_map

    traced = []
    real = energy_map._ray_energy

    def spy(geometry, sources, mics, *args, **kwargs):
        traced.append(len(mics))
        return real(geometry, sources, mics, *args, **kwargs)

    scene = shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)])
    # a 0.25 m grid over 4 by 3 m: 16 by 12 points, 4 by 3 cells of 1 m
    points = [[1.0 + 0.25 * i + 0.125, 1.0 + 0.25 * j + 0.125, 1.2] for i in range(16) for j in range(12)]
    energy_map._ray_energy = spy
    try:
        m = EnergyMap.from_scene(scene, points, n_rays=2000, seed=1)
    finally:
        energy_map._ray_energy = real
    assert traced == [12]
    assert np.isfinite(m.spl_a()).all()


def test_the_ray_energy_is_the_receivers_at_a_receiver_and_weighted_between():
    from compas_acoustics.energy_map import _interpolate

    receivers = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    energy = np.array([[[1.0]], [[3.0]]])
    out = _interpolate(receivers, energy, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    assert out[:, 0, 0] == pytest.approx([1.0, 2.0, 3.0])


def test_points_a_metre_or_more_apart_are_each_their_own_receiver():
    from compas_acoustics.energy_map import _ray_receivers

    points = np.array([[0.5, 0.5, 1.2], [1.5, 0.5, 1.2], [2.5, 0.5, 1.2]])
    assert _ray_receivers(points, 1.0).tolist() == points.tolist()


def test_direct_sound_alone_gives_the_free_field_level():
    scene = shoebox((20.0, 20.0, 10.0), 0.99, 0.0, [(10.0, 10.0, 5.0)])
    m = EnergyMap.from_scene(scene, [[12.0, 10.0, 5.0]], n_rays=2000, air_absorption=False)
    assert m.spl()[0] == pytest.approx([80 - 6.02] * 7, abs=0.3)


def test_at_44100_hz_the_map_takes_the_tracers_bins_and_the_image_sources_land_on_them():
    import math

    scene = shoebox((30.0, 12.0, 12.0), 0.99, 0.0, [(8.0, 6.0, 6.0)])
    scene.sampling_rate = 44100
    tracer_bin = 176 / 44100
    # 9.98 bins of 4 ms: bin 9 on a 4 ms grid, bin 10 on the tracer's
    travel = 9.98 * 0.004
    distance = travel * Defaults().DEFAULT_SPEED_OF_SOUND
    m = EnergyMap.from_scene(scene, [[8.0 + distance, 6.0, 6.0]], n_rays=2000, duration=0.5, air_absorption=False)
    assert m.bin_size == tracer_bin
    assert m.energy.shape[2] == math.ceil(0.5 / tracer_bin)
    assert int(travel / 0.004) != int(travel / tracer_bin)
    assert np.argmax(m.energy[0, 3]) == int(travel / tracer_bin)


def test_the_late_level_matches_the_pyroomacoustics_response_at_the_same_point():
    from compas_acoustics import Mono

    source, point = (1.5, 1.5, 1.6), (4.0, 3.0, 1.2)
    scene = shoebox((6.0, 5.0, 3.0), 0.1, 0.1, [source])
    m = EnergyMap.from_scene(scene, [point], n_rays=20000, air_absorption=False, seed=0)
    scene.add_receiver(Receiver("r", *point))
    (ir,) = scene.simulate(Mono(ray_tracing=True, image_source_order=1, air_absorption=False, seed=0)).values()
    start = ir.direct_sound_index() + int(0.08 * ir.sampling_rate)
    # a flat material: the response's broadband energy is each band's; package scale to SPL as Source.spl defines it
    expected = 80.0 + 20 * np.log10(4 * np.pi) + 10 * np.log10(np.sum(np.asarray(ir.denormalized(), float)[start:] ** 2))
    distance = np.linalg.norm(np.subtract(point, source))
    first = int(np.ceil((distance / Defaults().DEFAULT_SPEED_OF_SOUND + 0.08) / m.bin_size))
    assert 10 * np.log10(np.sum(m.energy[0, 3, first:])) == pytest.approx(expected, abs=1.0)


def test_points_outside_the_room_are_nan_and_warn():
    scene = shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)])
    with pytest.warns(UserWarning, match="1 of 3 points"):
        m = EnergyMap.from_scene(scene, [[3, 2, 1], [4, 3, 1.2], [100, 0, 0]], n_rays=1000)
    assert list(m.inside) == [True, True, False]
    assert np.all(np.isnan(m.spl()[2])) and np.isnan(m.spl_a()[2])
    assert np.all(np.isfinite(m.spl()[:2]))


def test_two_sources_add_incoherently():
    one = EnergyMap.from_scene(shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)]), [[4, 3, 1.2]], n_rays=4000, seed=1)
    two = EnergyMap.from_scene(shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)] * 2), [[4, 3, 1.2]], n_rays=4000, seed=1)
    # the two maps trace independent rays: the tolerance covers their Monte Carlo spread
    assert two.spl() == pytest.approx(one.spl() + 10 * np.log10(2), abs=0.25)


def test_one_source_of_several():
    scene = shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6), (5.0, 4.0, 1.6)])
    both = EnergyMap.from_scene(scene, [[3, 2.5, 1.2]], n_rays=4000, seed=1)
    first = EnergyMap.from_scene(scene, [[3, 2.5, 1.2]], source_index=0, n_rays=4000, seed=1)
    assert np.all(first.spl() < both.spl())


def test_spl_a_is_the_a_weighted_total_of_the_bands():
    m = EnergyMap.from_scene(shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)]), [[4, 3, 1.2]], n_rays=2000)
    expected = 10 * np.log10(np.sum(10 ** ((m.spl()[0] + A_WEIGHTS) / 10)))
    assert m.spl_a()[0] == pytest.approx(expected, abs=1e-6)


def test_frames_sum_to_the_steady_state_level():
    m = EnergyMap.from_scene(shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)]), [[4, 3, 1.2]], n_rays=2000)
    times, levels = m.frames()
    assert levels.shape == (1, times.size) and times[1] - times[0] == pytest.approx(3 * m.bin_size)
    assert m.frames(0.010)[0][1] == pytest.approx(3 * m.bin_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        total = 10 * np.log10(np.nansum(10 ** (levels / 10), axis=1))
    assert total == pytest.approx(10 * np.log10(np.sum(10 ** (m.spl() / 10), axis=1)), abs=0.01)


def test_the_map_round_trips_through_json():
    with pytest.warns(UserWarning, match="1 of 2 points"):
        m = EnergyMap.from_scene(shoebox((6.0, 5.0, 3.0), 0.3, 0.1, [(1.5, 1.5, 1.6)]), [[4, 3, 1.2], [100, 0, 0]], n_rays=1000)
    back = json_loads(json_dumps(m))
    assert isinstance(back, EnergyMap)
    assert np.allclose(back.spl(), m.spl(), equal_nan=True) and list(back.inside) == list(m.inside)


def settings_scene():
    return shoebox((9.0, 7.0, 3.5), 0.15, 0.1, [(1.5, 1.5, 1.6)])


SETTINGS_POINTS = [[7.5, 5.5, 1.2], [4.0, 3.0, 1.2]]


def settings_map(**kwargs):
    return EnergyMap.from_scene(settings_scene(), SETTINGS_POINTS, n_rays=3000, duration=0.5, seed=1, **kwargs)


def test_the_default_settings_are_the_tracers_and_the_default_air():
    """What the map was traced with before it took them: the same map, bit for bit."""
    from compas_acoustics.room.air import AirConditions

    default = settings_map()
    given = settings_map(air=AirConditions(), energy_threshold=1e-7, receiver_radius=0.5, n_jobs=None)
    assert np.array_equal(given.energy, default.energy) and given.bin_size == default.bin_size


def test_the_settings_reach_the_duration_the_rays_and_the_image_sources(monkeypatch):
    from compas_acoustics.room import raytracing
    from compas_acoustics.room.air import AirConditions
    from compas_acoustics.room.geometry import RoomGeometry

    durations, traces, rooms = [], [], []
    duration, trace, to_pra = raytracing.default_duration, raytracing.directional_histograms, RoomGeometry.to_pra
    monkeypatch.setattr(raytracing, "default_duration", lambda *args, **kwargs: durations.append(kwargs) or duration(*args, **kwargs))
    monkeypatch.setattr(raytracing, "directional_histograms", lambda *args, **kwargs: traces.append(kwargs) or trace(*args, **kwargs))

    def built(geometry, *args, **kwargs):
        # the image sources' room is the one built without air absorption
        if kwargs.get("air_absorption") is False:
            rooms.append(kwargs)
        return to_pra(geometry, *args, **kwargs)

    monkeypatch.setattr(RoomGeometry, "to_pra", built)
    air = AirConditions(temperature=10.0, humidity=30.0)
    EnergyMap.from_scene(settings_scene(), SETTINGS_POINTS, n_rays=1000, seed=1, air=air, energy_threshold=1e-5, receiver_radius=0.3, n_jobs=1)
    assert durations == [{"air": air}]
    (traced,) = traces
    assert (traced["air"], traced["energy_threshold"], traced["receiver_radius"], traced["n_jobs"]) == (air, 1e-5, 0.3, 1)
    assert [room["air"] for room in rooms] == [air]

    del durations[:], traces[:], rooms[:]
    EnergyMap.from_scene(settings_scene(), SETTINGS_POINTS, n_rays=1000, seed=1)
    (traced,) = traces
    assert durations == [{"air": None}] and [room["air"] for room in rooms] == [None]
    assert (traced["air"], traced["energy_threshold"], traced["receiver_radius"], traced["n_jobs"]) == (None, 1e-7, 0.5, None)


def test_colder_air_delays_the_direct_sound_and_drier_air_absorbs_more_of_it():
    from compas_acoustics.room.air import AirConditions

    # no surface reflects and no ray is logged before the first reflection: the direct sound alone
    scene = shoebox((40.0, 8.0, 6.0), 1.0, 0.0, [(1.0, 4.0, 3.0)])
    point = [[38.0, 4.0, 3.0]]

    def direct(air):
        m = EnergyMap.from_scene(scene, point, n_rays=1000, duration=0.5, seed=1, air=air)
        energy = m.energy[0]
        return int(np.argmax(energy.sum(axis=0))), energy.sum(axis=1)

    default_bin, default_energy = direct(None)
    cold_bin, _ = direct(AirConditions(temperature=0.0))
    # 37 m at 343.4 and at 331.5 m/s: 107.7 and 111.6 ms, in bins of 4 ms
    assert (default_bin, cold_bin) == (26, 27)
    _, dry_energy = direct(AirConditions(humidity=10.0))
    # at 8 kHz over 37 m; at 125 Hz the air takes next to nothing in either
    assert dry_energy[-1] < 0.7 * default_energy[-1] and dry_energy[0] == pytest.approx(default_energy[0], rel=0.02)


def test_a_higher_energy_threshold_stops_the_rays_sooner():
    # walls of absorption 0.15: a ray is down to half after five reflections
    default, stopped = settings_map(), settings_map(energy_threshold=0.5)
    late = slice(default.energy.shape[2] // 2, None)
    assert default.energy[:, :, late].sum() > 0.0
    assert stopped.energy[:, :, late].sum() < 0.01 * default.energy[:, :, late].sum()
    # the image sources and the first reflections' rays are there as before
    assert stopped.energy[:, :, :5].sum() == pytest.approx(default.energy[:, :, :5].sum(), rel=0.2)


def test_a_smaller_receiver_is_hit_by_fewer_rays():
    """A hundredth of the cross-section: far fewer bins hold energy, and each hit weighs more, so the total stays."""
    default, small = settings_map(ray_spacing=None), settings_map(ray_spacing=None, receiver_radius=0.05)
    assert np.count_nonzero(small.energy) < 0.5 * np.count_nonzero(default.energy)
    assert 0.5 * default.energy.sum() < small.energy.sum() < 2.0 * default.energy.sum()


def test_the_map_does_not_depend_on_n_jobs_and_refuses_a_wrong_one(monkeypatch):
    from compas_acoustics.room import processes
    from compas_acoustics.room import raytracing

    default = settings_map()
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process started"))
    # what is left after the first part would go to processes however short it is
    monkeypatch.setattr(raytracing, "_PROCESS_SECONDS", -1.0)
    assert np.array_equal(settings_map(n_jobs=1).energy, default.energy)
    with pytest.raises(ValueError, match="n_jobs must be None or an int of 1 or more"):
        settings_map(n_jobs=0)
