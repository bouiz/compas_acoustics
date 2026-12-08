import logging
from typing import Iterable
from typing import Union

from compas.data import Data
from compas.datastructures import Graph

from compas_acoustics.defaults import Defaults
from compas_acoustics.defaults import _PackageDtype
from compas_acoustics.ir import ImpulseResponse
from compas_acoustics.receiver import Receiver
from compas_acoustics.source import Source

__all__ = ["Scene"]

_log = logging.getLogger(__name__)


class Scene(_PackageDtype, Data):
    """A room: its surfaces with their materials, sources, receivers, and the impulse responses simulated for them.

    Parameters
    ----------
    name : str
    description : str, optional
    sampling_rate : int, optional
        Of every simulation; default 48000.

    Examples
    --------
    >>> import compas_acoustics as ca
    >>> scene = ca.Scene("office")
    >>> room = ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=ca.AcousticMaterial("wall", 0.2, 0.1))
    >>> scene.add_acoustic_objects(room)
    >>> scene.add_source(ca.Source("talker", 1.5, 1.5, 1.6))
    >>> scene.add_receiver(ca.Receiver("listener", 4.0, 3.0, 1.2))
    >>> len(scene.acoustic_objects), len(scene.sources), len(scene.receivers)
    (6, 1, 1)
    >>> scene.sampling_rate
    48000
    """

    def __init__(self, name: str, description: str = "", sampling_rate: int = None):
        super().__init__()
        self.name = name
        self.description = description
        self._acoustic_objects = []
        self._sources = []
        self._receivers = []
        self.ir_graph = Graph()
        self.sampling_rate = Defaults().SAMPLING_RATE if sampling_rate is None else sampling_rate

    @property
    def sampling_rate(self) -> int:
        """The sample rate :meth:`simulate` runs every method at."""
        return self._sampling_rate

    @sampling_rate.setter
    def sampling_rate(self, sampling_rate: int):
        if sampling_rate <= 0 or int(sampling_rate) != sampling_rate:
            raise ValueError(f"sampling_rate must be a positive whole number of hertz, got {sampling_rate!r}")
        self._sampling_rate = int(sampling_rate)

    @property
    def __data__(self):
        # The IR graph is not serialised: responses travel as WAV files (ImpulseResponse.to_wav)
        return {
            "name": self.name,
            "description": self.description,
            "sampling_rate": self.sampling_rate,
            "acoustic_objects": self.acoustic_objects,
            "sources": self._sources,
            "receivers": self._receivers,
        }

    @classmethod
    def __from_data__(cls, data):
        scene = cls(data["name"], data["description"], data.get("sampling_rate"))
        scene.add_acoustic_objects(data["acoustic_objects"])
        for source in data["sources"]:
            scene.add_source(source)
        for receiver in data["receivers"]:
            scene.add_receiver(receiver)
        return scene

    @property
    def acoustic_objects(self):
        return self._acoustic_objects

    @property
    def sources(self):
        """The scene's sources, then those attached to its acoustic objects."""
        return self._sources + [source for acoustic_object in self.acoustic_objects for source in acoustic_object.sources]

    @property
    def receivers(self):
        return self._receivers

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, name: str):
        self._name = name

    @property
    def scene_materials(self):
        """The unique acoustic materials used in the scene, keyed by material name."""
        materials = {}
        for acoustic_object in self.acoustic_objects:
            material = acoustic_object.material
            if material is not None:
                materials[material.name] = material
        return materials

    def add_acoustic_object(self, acoustic_object):
        self._acoustic_objects.append(acoustic_object)
        for source in acoustic_object.sources:
            self._register_ir_graph_node(source)

    def add_acoustic_objects(self, acoustic_objects: list):
        for acoustic_object in acoustic_objects:
            self.add_acoustic_object(acoustic_object)

    def add_source(self, source):
        self._sources.append(source)
        self._register_ir_graph_node(source)

    def add_receiver(self, receiver):
        self._receivers.append(receiver)
        self._register_ir_graph_node(receiver)

    def _register_ir_graph_node(self, node_data: Union[Source, Receiver]) -> None:
        if isinstance(node_data, Receiver):
            node_type = "receiver"
        elif isinstance(node_data, Source):
            node_type = "source"
        else:
            raise ValueError("node_data must be an instance of Receiver or Source")

        node_key = str(node_data.guid)
        if not self.ir_graph.has_node(node_key):
            self.ir_graph.add_node(node_key, attr_dict={"type": node_type, "data": node_data})

    def add_impulse_response(self, source: Source, receiver: Receiver, ir: ImpulseResponse, attribute: str = "data") -> None:
        """Store ``ir`` on the source-receiver edge under ``attribute``: a method's name, or ``'data'``, the latest mono
        response."""
        source_key = str(source.guid)
        receiver_key = str(receiver.guid)

        if not self.ir_graph.has_node(source_key):
            raise ValueError(f"Source '{source.name}' is not registered in the IR graph.")
        if not self.ir_graph.has_node(receiver_key):
            raise ValueError(f"Receiver '{receiver.name}' is not registered in the IR graph.")

        source_attrs = self.ir_graph.node_attributes(source_key)
        receiver_attrs = self.ir_graph.node_attributes(receiver_key)
        if source_attrs.get("type") != "source":
            raise ValueError(f"Node '{source.name}' is not a source.")
        if receiver_attrs.get("type") != "receiver":
            raise ValueError(f"Node '{receiver.name}' is not a receiver.")

        edge = (source_key, receiver_key)
        if self.ir_graph.has_edge(edge):
            self.ir_graph.edge_attribute(edge, attribute, ir)
        else:
            self.ir_graph.add_edge(source_key, receiver_key, attr_dict={attribute: ir})

    def populate_ir_graph(self, impulse_responses: Union[dict, Iterable[ImpulseResponse]], attribute: str = "data") -> None:
        """Replace every response stored under ``attribute``; other attributes are kept."""
        for edge in list(self.ir_graph.edges()):
            self.ir_graph.unset_edge_attribute(edge, attribute)
            if not self.ir_graph.edge_attributes(edge):
                self.ir_graph.delete_edge(edge)

        for ir in impulse_responses.values() if isinstance(impulse_responses, dict) else impulse_responses:
            self.add_impulse_response(ir.source, ir.receiver, ir, attribute=attribute)

    def get_impulse_response(self, source: Source, receiver: Receiver, attribute: str = "data") -> ImpulseResponse:
        source_key = str(source.guid)
        receiver_key = str(receiver.guid)

        if not self.ir_graph.has_node(source_key):
            raise KeyError(f"Source '{source.name}' is not registered in the IR graph.")
        if not self.ir_graph.has_node(receiver_key):
            raise KeyError(f"Receiver '{receiver.name}' is not registered in the IR graph.")
        if not self.ir_graph.has_edge((source_key, receiver_key)):
            raise KeyError(f"No impulse response found for source '{source.name}' and receiver '{receiver.name}'.")
        ir = self.ir_graph.edge_attribute((source_key, receiver_key), attribute)
        if ir is None:
            raise KeyError(f"No '{attribute}' impulse response for source '{source.name}' and receiver '{receiver.name}'.")
        return ir

    def impulse_responses(self, attribute: str = "data") -> dict:
        """Every response stored under ``attribute``, keyed ``'<receiver guid>_<source guid>'``."""
        out = {}
        for edge in self.ir_graph.edges():
            ir = self.ir_graph.edge_attribute(edge, attribute)
            if ir is not None:
                out[f"{ir.receiver.guid}_{ir.source.guid}"] = ir
        return out

    def simulate(self, method, check: bool = False) -> dict:
        """Run a simulation method at :attr:`sampling_rate` and store its responses on the IR graph under its name.

        A mono method's responses also go under ``'data'``, the default of :meth:`impulse_responses`.

        Parameters
        ----------
        method : :class:`~compas_acoustics.simulation_methods.SimulationMethod`
            E.g. ``Mono(ray_tracing=True)``, ``Binaural()`` or ``Ambisonics()``.
        check : bool, optional
            First check the scene's room with :func:`~compas_acoustics.room.checks.check_scene`, which gives each
            problem it finds as a :class:`~compas_acoustics.room.checks.SceneCheckWarning`; the responses are the same.

        Returns
        -------
        Dict[str, ImpulseResponse]
            One per source-receiver pair inside the room, keyed ``'<receiver guid>_<source guid>'``.
        """
        from compas_acoustics.simulation_methods import SimulationContext

        context = SimulationContext.from_scene(self)
        if check:
            from compas_acoustics.room.checks import check_scene

            check_scene(self, geometry=context.geometry)
        _log.info("Running %s at %s Hz on %d sources and %d receivers", method.name, context.sampling_rate, len(context.sources), len(context.receivers))
        rirs = method.compute(context)
        self.populate_ir_graph(rirs, attribute=method.name)
        if method.output == "mono":
            self.populate_ir_graph(rirs, attribute="data")
        return rirs
