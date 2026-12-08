"""``tail="target"``: a given reverberation time per octave band, the surfaces at its Eyring absorption."""

from dataclasses import replace

import numpy as np
import pytest
from compas_pb import pb_dump_bts
from compas_pb import pb_load_bts

from _rooms import box_room
from _rooms import pair
from compas_acoustics import AcousticMaterial
from compas_acoustics import AcousticObjectsLibrary
from compas_acoustics import Receiver
from compas_acoustics import Scene
from compas_acoustics import Source
from compas_acoustics.hybrid.bands import BANDS
from compas_acoustics.hybrid.bands import N_BANDS
from compas_acoustics.hybrid.target import RoomTarget
from compas_acoustics.room.air import AirConditions
from compas_acoustics.room.diffuse import eyring_absorption
from compas_acoustics.room.diffuse import predicted_rt
from compas_acoustics.room.geometry import SurfaceMaterial
from compas_acoustics.simulation_methods import Ambisonics
from compas_acoustics.simulation_methods import Binaural
from compas_acoustics.simulation_methods import Mono

FS = 48000
WALL = AcousticMaterial("wall", 0.2, 0.1)
FAST = dict(image_source_order=2, duration=0.5)
PER_BAND = [1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 0.9, 0.7]


def make(materials=WALL):
    scene = Scene("test")
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(10, 8, 4, materials=materials))
    scene.add_source(Source("src", 2.0, 4.0, 1.5))
    scene.add_receiver(Receiver("rec", 8.0, 4.0, 1.5))
    return scene


def box(alpha=0.2):
    return box_room((10.0, 8.0, 4.0), SurfaceMaterial("wall", np.full(N_BANDS, float(alpha))))


def uniform(geometry, alpha):
    return replace(geometry, materials={name: replace(m, absorption=alpha) for name, m in geometry.materials.items()})


@pytest.mark.parametrize("rt", [1.2, PER_BAND])
@pytest.mark.parametrize("air_absorption", [True, False])
def test_eyring_absorption_round_trip(rt, air_absorption):
    air = AirConditions()
    geometry = box()
    target = np.broadcast_to(np.asarray(rt, dtype=float), (N_BANDS,))
    alpha = eyring_absorption(geometry, target, air_absorption=air_absorption, air=air)
    predicted = predicted_rt(uniform(geometry, alpha), model="eyring", air_absorption=air_absorption, air=air, warn=False)
    np.testing.assert_allclose(predicted, target, rtol=0, atol=1e-9)


def test_from_rt_is_from_room_of_the_uniform_room():
    spec = pair(box(), np.array([2.0, 4.0, 1.5]), np.array([8.0, 4.0, 1.5]), speed_of_sound=AirConditions().speed_of_sound)
    rt = np.array(PER_BAND)
    target = RoomTarget.from_rt(spec, rt)
    alpha = eyring_absorption(spec.geometry, rt, air_absorption=spec.air_absorption, air=spec.air)
    expected = RoomTarget.from_room(replace(spec, geometry=uniform(spec.geometry, alpha)))
    assert target.rt.shape == (N_BANDS, 1) and np.array_equal(target.rt[:, 0], rt)
    np.testing.assert_allclose(expected.rt[:, 0], rt, rtol=0, atol=1e-9)


def test_eyring_absorption_needs_a_closed_room():
    with pytest.raises(ValueError, match="closed room"):
        eyring_absorption(replace(box(), is_closed=False), 1.2)


def test_target_tail_t30_within_5_percent():
    scene = make()
    # the mean over seeds: one response's T30 is one draw of the network
    t30 = []
    for seed in range(1, 9):
        (ir,) = scene.simulate(Ambisonics(tail="target", target_rt=1.2, sh_order=1, seed=seed)).values()
        t30.append(RoomTarget.from_rir(ir.denormalized()[:, 0], FS, decay_db=30).rt[:, 0])
    t30 = np.mean(t30, axis=0)
    bands = (BANDS >= 250) & (BANDS <= 4000)
    assert np.all(np.abs(t30[bands] / 1.2 - 1.0) < 0.05), dict(zip(BANDS[bands].tolist(), t30[bands].tolist()))


def test_target_without_target_rt_raises():
    with pytest.raises(ValueError, match="target_rt"):
        Binaural(tail="target")


@pytest.mark.parametrize("tail", ["ray_tracing", "eyring", "sabine"])
def test_target_rt_with_another_tail_raises(tail):
    with pytest.raises(ValueError, match="target_rt"):
        Ambisonics(tail=tail, target_rt=1.2)


def test_target_rt_without_a_tail_selects_the_target_tail():
    method = Binaural(target_rt=1.2)
    assert method.tail == "target" and not method.late_envelope
    with pytest.raises(ValueError, match="reference and target_rt"):
        Binaural(reference="mono", target_rt=1.2)


def test_target_rt_with_a_reference_tail_raises():
    with pytest.raises(ValueError, match="target_rt"):
        Ambisonics(reference="mono", tail="reference", target_rt=1.2)


def test_reference_with_target_raises():
    with pytest.raises(ValueError, match="takes no reference"):
        Binaural(reference="mono", tail="target", target_rt=1.2)


def test_target_with_late_envelope_or_slopes_raises():
    with pytest.raises(ValueError, match="late_envelope"):
        Ambisonics(tail="target", target_rt=1.2, late_envelope="omni")
    with pytest.raises(ValueError, match="n_slopes"):
        Ambisonics(tail="target", target_rt=1.2, n_slopes=2)
    with pytest.raises(ValueError, match="n_rays"):
        Ambisonics(tail="target", target_rt=1.2, n_rays=1000)
    assert not Ambisonics(tail="target", target_rt=1.2).late_envelope


def test_target_rt_scalar_equals_per_band():
    assert np.array_equal(Ambisonics(tail="target", target_rt=1.2).target_rt, np.full(N_BANDS, 1.2))
    assert np.array_equal(Binaural(tail="target", target_rt=PER_BAND).target_rt, np.array(PER_BAND))
    scene = make()
    (scalar,) = scene.simulate(Ambisonics(tail="target", target_rt=1.2, **FAST)).values()
    (per_band,) = scene.simulate(Ambisonics(tail="target", target_rt=[1.2] * N_BANDS, **FAST)).values()
    assert np.array_equal(scalar.denormalized(), per_band.denormalized())


@pytest.mark.parametrize("count", [7, 10])
def test_target_rt_of_the_wrong_length_raises(count):
    with pytest.raises(ValueError, match="8"):
        Ambisonics(tail="target", target_rt=[1.0] * count)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
def test_non_positive_target_rt_raises(value):
    with pytest.raises(ValueError, match="target_rt"):
        Ambisonics(tail="target", target_rt=value)


def test_infeasible_target_names_the_band_and_range():
    with pytest.raises(ValueError, match=r"62.5 Hz.*feasible"):
        eyring_absorption(box(), np.full(N_BANDS, 0.01))
    with pytest.raises(ValueError, match=r"8000 Hz.*feasible"):
        eyring_absorption(box(), np.full(N_BANDS, 1000.0))
    with pytest.raises(ValueError, match=r"with the air's absorption: .*8000 Hz"):
        eyring_absorption(box(), np.full(N_BANDS, 1000.0))
    with pytest.raises(ValueError, match=r"by Eyring: 62.5 Hz"):
        eyring_absorption(box(), np.full(N_BANDS, 0.01), air_absorption=False)
    with pytest.raises(ValueError, match=r"feasible"):
        make().simulate(Ambisonics(tail="target", target_rt=1000.0, **FAST))


def test_the_response_follows_the_target_and_not_the_models_absorption():
    method = dict(tail="target", target_rt=PER_BAND, seed=1, **FAST)
    (ir,) = make().simulate(Ambisonics(**method)).values()
    (other,) = make(AcousticMaterial("wall", 0.6, 0.1)).simulate(Ambisonics(**method)).values()
    assert np.array_equal(ir.denormalized(), other.denormalized())


def test_target_generation_carries_the_target_rt():
    (ir,) = make().simulate(Binaural(tail="target", target_rt=PER_BAND, **FAST)).values()
    assert ir.generation["tail"] == "target"
    assert ir.generation["target_rt"] == PER_BAND


def test_eyring_generation_is_unchanged():
    (ir,) = make().simulate(Ambisonics(tail="eyring", **FAST)).values()
    assert "target_rt" not in ir.generation


def test_target_rt_survives_the_pb_round_trip():
    (ir,) = make().simulate(Binaural(tail="target", target_rt=1.2, **FAST)).values()
    loaded = pb_load_bts(pb_dump_bts(ir))
    assert loaded.generation["target_rt"] == ir.generation["target_rt"]


def test_target_runs_with_a_fully_absorbing_surface():
    window = AcousticMaterial("window", 1.0, 0.05)
    materials = {"floor": WALL, "ceiling": window, "left_wall": WALL, "right_wall": WALL, "front_wall": WALL, "back_wall": WALL}
    (ir,) = make(materials).simulate(Ambisonics(tail="target", target_rt=1.2, **FAST)).values()
    assert np.all(np.isfinite(ir.ir))


def test_target_takes_no_simulation(monkeypatch):
    scene = make()
    monkeypatch.setattr(Mono, "compute", lambda *a, **k: pytest.fail("ran a reference"))
    monkeypatch.setattr(Mono, "_run", lambda *a, **k: pytest.fail("ran a reference"))
    hybrid = Ambisonics(tail="target", target_rt=1.2, **FAST)
    (ir,) = scene.simulate(hybrid).values()
    assert hybrid.reference_rirs is None
    assert ir.generation["air_absorption"] is True
