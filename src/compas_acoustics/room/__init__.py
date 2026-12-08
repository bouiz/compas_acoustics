"""The room a simulation runs in: its geometry (:mod:`.geometry`), air (:mod:`.air`), diffuse-field
prediction (:mod:`.diffuse`), the scene as pyroomacoustics objects (:mod:`.pra`), the image source,
ray tracing and directional histogram runs (:mod:`.raytracing`), and the checks of a scene before a simulation
(:mod:`.checks`)."""

from .air import AirConditions
from .checks import SceneCheckWarning
from .checks import SceneIssue
from .checks import check_scene
from .geometry import RoomGeometry

__all__ = ["AirConditions", "RoomGeometry", "check_scene", "SceneIssue", "SceneCheckWarning"]
