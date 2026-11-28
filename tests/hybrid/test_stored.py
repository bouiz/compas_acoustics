"""Responses of an energy map's points rendered from what the map kept (compas_acoustics.hybrid.stored)."""

import numpy as np
import pytest

pytest.importorskip("pyFDN")
pytest.importorskip("spharpy")

from compas_acoustics import AcousticMaterial  # noqa: E402
from compas_acoustics import AcousticObjectsLibrary  # noqa: E402
from compas_acoustics import Ambisonics  # noqa: E402
from compas_acoustics import EnergyMap  # noqa: E402
from compas_acoustics import Mono  # noqa: E402
from compas_acoustics import Receiver  # noqa: E402
from compas_acoustics import Scene  # noqa: E402
from compas_acoustics import Source  # noqa: E402
from compas_acoustics.hybrid.stored import decay_rt  # noqa: E402

POINT = [4.2, 3.1, 1.2]
ORDER, RAYS, SEED = 3, 8000, 7


def room(directivity="omnidirectional"):
    scene = Scene("stored", sampling_rate=48000)
    scene.add_acoustic_objects(AcousticObjectsLibrary.shoebox_room(6.0, 5.0, 3.0, materials=AcousticMaterial("m", 0.2, 0.3)))
    scene.add_source(Source("s0", 1.5, 1.5, 1.6, directivity=directivity))
    return scene


def method_response(directivity):
    scene = room(directivity)
    scene.add_receiver(Receiver("r0", *POINT))
    reference = Mono(image_source_order=ORDER, ray_tracing=True, n_rays=RAYS, seed=SEED, normalize=False)
    method = Ambisonics(sh_order=1, image_source_order=ORDER, reference=reference, seed=SEED, normalize=False, late_field="moments")
    ir = next(iter(scene.simulate(method).values()))
    return np.asarray(ir.denormalized()), scene.receivers[0].rotation


@pytest.mark.parametrize("directivity", ["omnidirectional", "cardioid"])
def test_a_stored_point_renders_the_methods_own_response(directivity):
    expected, rotation = method_response(directivity)
    m = EnergyMap.from_scene(room(directivity), [POINT], n_rays=RAYS, image_source_order=ORDER, seed=SEED, ray_spacing=None, responses_sh_order=1, receiver_rotation=rotation)
    rir = m.responses.render(0, 0, seed=SEED).rir
    n = min(len(rir), len(expected))
    # the same rays and images; only the decay target, fitted to bins rather than to the reference's response, differs
    assert rir.shape[1] == 4
    assert np.max(np.abs(rir[:n] - expected[:n])) < 1e-4 * np.max(np.abs(expected))


def test_the_map_itself_is_unchanged_by_keeping_responses():
    plain = EnergyMap.from_scene(room(), [POINT, [2.0, 4.0, 1.5]], n_rays=RAYS, image_source_order=2, seed=SEED)
    kept = EnergyMap.from_scene(room(), [POINT, [2.0, 4.0, 1.5]], n_rays=RAYS, image_source_order=2, seed=SEED, responses_sh_order=0)
    assert np.array_equal(plain.energy, kept.energy) and plain.responses is None
    assert kept.responses.render(1, 0, seed=SEED).rir.shape[1] == 1


def test_a_point_outside_the_room_has_no_response():
    with pytest.warns(UserWarning, match="1 of 2 points"):
        m = EnergyMap.from_scene(room(), [POINT, [100.0, 0.0, 0.0]], n_rays=2000, responses_sh_order=1)
    assert m.responses.images[1][0] is None and np.isnan(m.responses.target_rt[1]).all()
    with pytest.raises(ValueError, match="outside the room"):
        m.responses.render(1, 0)


def test_the_decay_fit_reads_an_exponential_decay_and_falls_back_without_one():
    bin_size, rt = 0.004, 0.8
    t = (np.arange(500) + 0.5) * bin_size
    energy = np.vstack([np.exp(-13.8155 * t / rt), np.zeros_like(t)])
    assert decay_rt(energy, bin_size, np.array([9.0, 9.0])) == pytest.approx([rt, 9.0], rel=1e-3)
