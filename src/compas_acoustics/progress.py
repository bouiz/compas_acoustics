"""Follow and stop a long computation from Python: a simulation, an energy map, a ray field.

The computations report their stages as they go (:func:`compas_acoustics.worker.jobs.progress`), which the worker
sends to Grasshopper. Inside :func:`reporting` every report of the calling thread also calls a function of yours
with ``(stage, done, of)``; raise from it, for instance :class:`Cancelled`, to stop the computation at that point.
Reports are per thread, so an application that runs several simulations in threads follows each one on its own.
Outside the block nothing changes. With ``reporting(callback, detail=True)`` the callback also gets finer counts:
the parts of the rays traced and the sources searched, and the steps of the hybrid's pairs (see
:func:`compas_acoustics.worker.jobs.detail`).

Examples
--------
>>> import compas_acoustics as ca
>>> from compas_acoustics.progress import reporting
>>> scene = ca.Scene("office")
>>> wall = ca.AcousticMaterial("wall", 0.2, 0.1)
>>> scene.add_acoustic_objects(ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=wall))
>>> scene.add_source(ca.Source("talker", 1.5, 1.5, 1.6))
>>> scene.add_receiver(ca.Receiver("listener", 4.0, 3.0, 1.2))
>>> reports = []
>>> with reporting(lambda stage, done, of: reports.append((stage, done, of))):
...     responses = scene.simulate(ca.Mono(image_source_order=1, ray_tracing=False))
>>> reports
[('simulating', None, None), ('simulating', 0, 1)]
"""

from compas_acoustics.worker.jobs import Cancelled
from compas_acoustics.worker.jobs import reporting

__all__ = ["Cancelled", "reporting"]
