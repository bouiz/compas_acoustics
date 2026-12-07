"""The image source search of a room, source by source, and one taken over from elsewhere: a lengthened run's from the
run before, or a source's from a process of its own (:mod:`~compas_acoustics.room.processes`). The search of one source
depends on no other source and on no random number.
"""

from __future__ import annotations

__all__ = ["search_source", "searched_sources", "take_search"]


def searched_sources(room) -> list:
    """What pyroomacoustics' ``Room.image_source_model`` found, per source: ``(its attributes, its visibility)``."""
    names = ("images", "orders", "orders_xyz", "directions", "walls", "damping", "generators")
    return [({name: getattr(source, name) for name in names if hasattr(source, name)}, visible) for source, visible in zip(room.sources, room.visibility)]


def search_source(room, index: int) -> tuple:
    """Searches the image sources of source ``index`` of ``room`` alone, as pyroomacoustics' ``Room.image_source_model``
    does for every source in turn, and returns what it found (:func:`searched_sources`). A cancelled job does not
    start it."""
    from compas_acoustics.worker import jobs

    jobs.check()
    sources = room.sources
    room.sources = [sources[index]]
    try:
        room.image_source_model()
        return searched_sources(room)[0]
    finally:
        room.sources = sources


def take_search(room, found, searched_here=()) -> None:
    """Gives ``room`` the search ``found`` (:func:`searched_sources`) of the same room with the same sources and
    microphones, as ``Room.image_source_model`` leaves it: its results and the state of the random generator.

    The search asks, for every source it finds an image of, whether each microphone is inside the room, a test
    that draws from the generator the tail's noise is drawn from later. The same questions are asked here, so that the
    noise is the one of a run that searches, but not for the sources ``room`` searched itself (``searched_here``,
    their indices; :func:`search_source`), which asked them then: the questions are the same for every source, so
    their order between the sources changes nothing.
    """
    for index, (source, (attributes, _)) in enumerate(zip(room.sources, found)):
        if index in searched_here:
            continue
        for name, value in attributes.items():
            setattr(source, name, value)
        # the search gives the orders per axis only to a source it finds an image of
        if "orders_xyz" in attributes:
            for mic in room.mic_array.R.T:
                room.is_inside(mic)
    room.visibility = [visible for _, visible in found]
    room.simulator_state["ism_done"] = True
