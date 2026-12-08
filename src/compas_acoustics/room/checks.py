"""Checks of a scene before a simulation: every problem found is reported, nothing is changed.

:func:`check_scene` reads the scene's :class:`~compas_acoustics.room.geometry.RoomGeometry`, the room a simulation
runs in, and returns one :class:`SceneIssue` per kind of problem, with its locations: points, polylines and indices
into ``RoomGeometry.faces``. It complements the warnings :meth:`RoomGeometry.from_scene
<compas_acoustics.room.geometry.RoomGeometry.from_scene>` and :meth:`Scene.simulate
<compas_acoustics.scene.Scene.simulate>` already give (units, collapsed faces, mergeable coplanar faces, a boundary
that does not close, sources and receivers outside the room, a slow image source search), which name a problem
once; the checks list every place it occurs.

The checks that always run read the faces once and cast no rays: ``open_edges``, ``non_manifold_edges``,
``duplicate_faces``, ``inconsistent_winding``, ``isolated_faces`` and ``near_surface``. ``thorough=True`` adds those
that trace rays from the sources and receivers: ``separate_air_volumes``, ``unreached_faces``, ``leaks`` and
``blocked_direct_path``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from compas_acoustics.room.geometry import RoomGeometry
from compas_acoustics.room.geometry import _fan_triangles
from compas_acoustics.room.geometry import _split_at_t_junctions
from compas_acoustics.room.geometry import _t_junction_tolerance

__all__ = ["check_scene", "SceneIssue", "SceneCheckWarning", "CHECKS", "THOROUGH_CHECKS"]

#: The kinds of issue :func:`check_scene` always looks for, in the order it reports them
CHECKS = ("open_edges", "non_manifold_edges", "duplicate_faces", "inconsistent_winding", "isolated_faces", "near_surface")

#: The kinds ``thorough=True`` adds, which trace rays
THOROUGH_CHECKS = ("separate_air_volumes", "unreached_faces", "leaks", "blocked_direct_path")

# Places a message names before it says "and N more"
_LISTED = 5

# The ray walk of the thorough checks: reflections per ray, ray-triangle tests in all, rays per seed
_BOUNCES = 12
_RAY_TEST_BUDGET = 2e8
_RAYS_PER_SEED = (128, 2048)
# Points of each walk a seed's visibility is tested against
_VISIBILITY_POINTS = 256
# A face is reported unreached only when a walk spread evenly over the area would have hit it this many times
_EXPECTED_HITS = 30.0
# Share of a source's rays that leave the room before it is reported as leaking, and leak points kept
_LEAK_SHARE = 0.01
_LEAK_POINTS = 200
# Rays tested against every triangle at once (bounds the rays x triangles buffers)
_RAY_TESTS_PER_CHUNK = 4e5


class SceneCheckWarning(UserWarning):
    """The warning :func:`check_scene` gives for each issue it finds (``warn=True``)."""


@dataclass(frozen=True)
class SceneIssue:
    """One kind of problem found by :func:`check_scene`, with every place it occurs.

    Attributes
    ----------
    kind : str
        One of :data:`CHECKS` or :data:`THOROUGH_CHECKS`.
    severity : str
        ``'warning'``, a problem that changes the results, or ``'info'``, something to look at that may be intended.
    message : str
        What was found, where, and what it does to a simulation.
    count : int
        How many: gaps, edges, faces, points or source-receiver pairs, as the message says.
    points : tuple
        Locations as ``(x, y, z)``.
    polylines : tuple
        Outlines and edges as sequences of ``(x, y, z)``.
    face_ids : tuple
        Indices into ``RoomGeometry.faces``; an obstacle face is given by its front copy.
    """

    kind: str
    severity: str
    message: str
    count: int
    points: Tuple[Tuple[float, float, float], ...] = ()
    polylines: Tuple[Tuple[Tuple[float, float, float], ...], ...] = ()
    face_ids: Tuple[int, ...] = ()

    def to_dict(self) -> dict:
        """The issue as plain dicts, lists, strings and numbers."""
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "count": int(self.count),
            "points": [list(p) for p in self.points],
            "polylines": [[list(p) for p in line] for line in self.polylines],
            "face_ids": list(self.face_ids),
        }


def check_scene(scene, *, min_distance: float = 0.1, thorough: bool = False, warn: bool = True, geometry: Optional[RoomGeometry] = None) -> List[SceneIssue]:
    """The problems of ``scene`` a simulation would run into, one :class:`SceneIssue` per kind found.

    Nothing in the scene or its geometry is changed. Always checked, from the faces alone:

    * ``open_edges``: boundary edges that belong to one face only, grouped into gaps, with their length;
    * ``non_manifold_edges``: boundary edges shared by more than two faces;
    * ``duplicate_faces``: faces with the same corners as another face;
    * ``inconsistent_winding``: faces of a boundary that does not close wound against their neighbours (a closed
      boundary is wound outward by :class:`RoomGeometry` itself);
    * ``isolated_faces``: pieces of the boundary that do not close a volume and share no edge or corner with its
      largest piece, such as a free-standing panel given the boundary role;
    * ``near_surface``: sources and receivers in the room closer than ``min_distance`` to a surface.

    With ``thorough``, rays traced from the sources and receivers in the room, reflected diffusely, also find:

    * ``separate_air_volumes``: a source and a receiver no ray connects through the air;
    * ``unreached_faces``: exposed faces no ray reaches, among those large enough for a hit to be expected;
    * ``leaks``: sources whose rays leave a boundary that does not close;
    * ``blocked_direct_path``: a surface between a source and a receiver.

    Edges are compared segment by segment, split where a vertex of another face lies on them, as
    :class:`RoomGeometry` does, so a seam between a large face and two small ones is closed. The topology checks read
    the faces of role ``'boundary'``; obstacles are two-sided and may be open.

    Parameters
    ----------
    scene : :class:`~compas_acoustics.scene.Scene`
    min_distance : float, optional
        In metres, for ``near_surface``.
    thorough : bool, optional
        Also run the checks that trace rays, which take longer on large rooms. They are seeded, so the same
        scene gives the same issues.
    warn : bool, optional
        Also give each issue as a :class:`SceneCheckWarning`.
    geometry : :class:`~compas_acoustics.room.geometry.RoomGeometry`, optional
        The scene's room if already built, as :meth:`Scene.simulate <compas_acoustics.scene.Scene.simulate>` has
        it; by default :meth:`RoomGeometry.from_scene`, whose own warnings are given as in a simulation.

    Returns
    -------
    List[SceneIssue]
        In the order of :data:`CHECKS` and then :data:`THOROUGH_CHECKS`; empty when nothing was found.

    Examples
    --------
    >>> import compas_acoustics as ca
    >>> from compas_acoustics.room.checks import check_scene
    >>> scene = ca.Scene("office")
    >>> wall = ca.AcousticMaterial("wall", 0.2, 0.1)
    >>> scene.add_acoustic_objects(ca.AcousticObjectsLibrary.shoebox_room(6, 5, 3, materials=wall))
    >>> scene.add_source(ca.Source("talker", 1.5, 1.5, 1.6))
    >>> scene.add_receiver(ca.Receiver("listener", 4.0, 3.0, 0.05))
    >>> [issue.kind for issue in check_scene(scene, warn=False)]
    ['near_surface']
    """
    if min_distance < 0.0:
        raise ValueError(f"min_distance must be 0 or more metres, got {min_distance!r}")
    if geometry is None:
        geometry = RoomGeometry.from_scene(scene)
    drawn = _Drawn(geometry)
    sources = [(f"Source '{s.name}'", np.asarray(s.position, dtype=float).reshape(3)) for s in scene.sources]
    receivers = [(f"Receiver '{r.name}'", np.asarray(r.position, dtype=float).reshape(3)) for r in scene.receivers]
    # points outside the room are Scene.simulate's warning, and are not simulated
    sources = [(label, p) for label, p in sources if geometry.is_inside(p)]
    receivers = [(label, p) for label, p in receivers if geometry.is_inside(p)]

    edges = _BoundaryEdges(drawn)
    isolated = _isolated_faces(drawn, edges)
    issues = [
        # an isolated piece's open edges are its own issue: they are not reported again as gaps
        _open_edges(drawn, edges, set(isolated.face_ids) if isolated else set()),
        _non_manifold_edges(drawn, edges),
        _duplicate_faces(drawn),
        _inconsistent_winding(drawn, edges, geometry.is_closed),
        isolated,
        _near_surface(drawn, sources + receivers, float(min_distance)),
    ]
    if thorough:
        issues += _thorough_checks(drawn, geometry, sources, receivers)
    issues = [issue for issue in issues if issue is not None]
    if warn:
        for issue in issues:
            warnings.warn(issue.message, SceneCheckWarning, stacklevel=2)
    return issues


# =============================================================================
# The drawn faces and the boundary's edges
# =============================================================================


class _Drawn:
    """The faces of a :class:`RoomGeometry` as drawn: the boundary's, then each obstacle face once, over the welded
    vertices without the obstacle copies; ``ids`` are their indices into ``RoomGeometry.faces``."""

    def __init__(self, geometry: RoomGeometry):
        n_boundary = sum(1 for role in geometry.face_roles if role == "boundary")
        self.vertices = geometry._drawn_vertices
        self.faces = [tuple(f) for f in geometry.faces[:n_boundary]] + [tuple(f) for f in geometry.obstacle_faces]
        self.n_boundary = n_boundary
        self.ids = list(range(n_boundary)) + [n_boundary + k for k in range(len(geometry.obstacle_faces))]
        self.names = [geometry.face_names[i] for i in self.ids]
        # each duplicate face (same corners as an earlier face) points to the first; the others to themselves
        first: Dict[Tuple[int, ...], int] = {}
        self.original = [first.setdefault(tuple(sorted(set(f))), i) for i, f in enumerate(self.faces)]

    @cached_property
    def areas(self) -> np.ndarray:
        """The area of each face: half the length of the sum of its fan triangles' cross products (Newell)."""
        triangles, owner = _triangles_of(self)
        crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        sums = np.zeros((len(self.faces), 3))
        np.add.at(sums, owner, crosses)
        return 0.5 * np.linalg.norm(sums, axis=1)

    def point(self, index: int) -> Tuple[float, float, float]:
        return tuple(float(x) for x in self.vertices[index])

    def outline(self, face: int) -> Tuple[Tuple[float, float, float], ...]:
        corners = list(self.faces[face])
        return tuple(self.point(v) for v in corners + corners[:1])

    def objects(self, faces: Sequence[int]) -> str:
        """The objects ``faces`` belong to, as a message names them."""
        return _listed([f"'{name}'" for name in dict.fromkeys(self.names[f] for f in faces)])


class _BoundaryEdges:
    """The boundary faces' sides as segments split at T-junctions, as ``RoomGeometry`` splits them, and the faces
    that use each; a duplicate face counts once, through the first face with its corners.

    ``segments`` (n, 3): face, start and end vertex, in the face's winding; ``edge`` (n,): the undirected edge each
    segment lies on, an index into ``pairs`` (m, 2), sorted vertex pairs, and ``users`` (m,): how many faces use it.
    """

    def __init__(self, drawn: _Drawn):
        faces = [i for i in range(drawn.n_boundary) if drawn.original[i] == i]
        vertices = drawn.vertices
        sides = [(i, a, b) for i in faces for a, b in zip(drawn.faces[i], drawn.faces[i][1:] + drawn.faces[i][:1])]
        sides = np.asarray(sides, dtype=int).reshape(-1, 3)
        segments = [sides]
        if len(sides):
            # only vertices within a side's ball can lie on it, so only sides with a third vertex there can split
            start, end = vertices[sides[:, 1]], vertices[sides[:, 2]]
            radii = 0.5 * np.linalg.norm(end - start, axis=1) + 2.0 * _t_junction_tolerance(vertices)
            tree = cKDTree(vertices)
            crowded = np.flatnonzero(tree.query_ball_point(0.5 * (start + end), radii, return_length=True) > 2)
            split = []
            for k in crowded.tolist():
                i, a, b = sides[k].tolist()
                candidates = np.sort(np.asarray(tree.query_ball_point(0.5 * (start[k] + end[k]), radii[k]), dtype=int))
                chain = _split_at_t_junctions(vertices, a, b, candidates)
                split += [(i, p, q) for p, q in zip(chain[:-1], chain[1:])]
            # the sides each in their place, those split replaced by their segments
            keep = np.ones(len(sides), dtype=bool)
            keep[crowded] = False
            segments = [sides[keep], np.asarray(split, dtype=int).reshape(-1, 3)]
        self.segments = np.vstack(segments)
        keys = np.sort(self.segments[:, 1:], axis=1)
        self.pairs, inverse, self.users = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        self.pairs = self.pairs.reshape(-1, 2)
        self.edge = inverse.reshape(-1)
        self.faces = faces
        self.vertices = vertices

    def length(self, edges) -> float:
        pairs = self.pairs[np.asarray(edges, dtype=int)]
        return float(np.linalg.norm(self.vertices[pairs[:, 1]] - self.vertices[pairs[:, 0]], axis=1).sum())

    def components(self, edges, n_vertices: int) -> List[np.ndarray]:
        """``edges`` (indices into ``pairs``) grouped by the vertices they share."""
        edges = np.asarray(edges, dtype=int)
        if len(edges) == 0:
            return []
        pairs = self.pairs[edges]
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_vertices, n_vertices))
        _, labels = connected_components(graph, directed=False)
        groups: Dict[int, List[int]] = {}
        for edge, label in zip(edges.tolist(), labels[pairs[:, 0]].tolist()):
            groups.setdefault(label, []).append(edge)
        return [np.asarray(group) for group in groups.values()]


def _n(count: int, singular: str, plural: Optional[str] = None) -> str:
    """``count`` and the noun: '1 edge', '2 edges'."""
    return f"{count} {singular if count == 1 else plural or singular + 's'}"


def _listed(items: Sequence[str]) -> str:
    shown = ", ".join(items[:_LISTED])
    return shown + (f" and {len(items) - _LISTED} more" if len(items) > _LISTED else "")


def _chains(pairs: np.ndarray) -> List[List[int]]:
    """Edges ``(m, 2)`` as polylines of vertices: open runs from their ends, then closed loops."""
    adjacency: Dict[int, List[Tuple[int, int]]] = {}
    for k, (a, b) in enumerate(pairs.tolist()):
        adjacency.setdefault(a, []).append((b, k))
        adjacency.setdefault(b, []).append((a, k))
    used = [False] * len(pairs)
    ends = [v for v, near in adjacency.items() if len(near) % 2 == 1]
    chains = []
    for start in ends + list(adjacency):
        while any(not used[k] for _, k in adjacency[start]):
            chain = [start]
            vertex = start
            while True:
                step = next(((w, k) for w, k in adjacency[vertex] if not used[k]), None)
                if step is None:
                    break
                used[step[1]] = True
                vertex = step[0]
                chain.append(vertex)
            chains.append(chain)
    return chains


# =============================================================================
# The checks that always run
# =============================================================================


def _open_edges(drawn: _Drawn, edges: _BoundaryEdges, skipped: set) -> Optional[SceneIssue]:
    single = np.flatnonzero(edges.users == 1)
    # the boundary faces' ids are their indices into drawn.faces
    single = np.setdiff1d(single, edges.edge[np.isin(edges.segments[:, 0], list(skipped))])
    if len(single) == 0:
        return None
    gaps = sorted(edges.components(single, len(drawn.vertices)), key=edges.length, reverse=True)
    lengths = [edges.length(gap) for gap in gaps]
    polylines = []
    for gap in gaps:
        polylines += [tuple(drawn.point(v) for v in chain) for chain in _chains(edges.pairs[gap])]
    centres = [tuple(float(x) for x in drawn.vertices[np.unique(edges.pairs[gap])].mean(axis=0)) for gap in gaps]
    faces = sorted({int(f) for f in edges.segments[np.isin(edges.edge, single), 0]})
    where = _listed([f"{length:.2f} m around ({x:.2f}, {y:.2f}, {z:.2f})" for length, (x, y, z) in zip(lengths, centres)])
    message = (
        f"Open edges: {_n(len(single), 'edge')} of the boundary used by one face only, in {_n(len(gaps), 'gap')}, "
        f"{sum(lengths):.2f} m in all: {where}. Sound leaves the room through them; faces that should meet there must "
        "share the edge, to within 1 mm."
    )
    return SceneIssue("open_edges", "warning", message, len(gaps), tuple(centres), tuple(polylines), tuple(drawn.ids[f] for f in faces))


def _non_manifold_edges(drawn: _Drawn, edges: _BoundaryEdges) -> Optional[SceneIssue]:
    many = np.flatnonzero(edges.users > 2)
    if len(many) == 0:
        return None
    faces = sorted({int(f) for f in edges.segments[np.isin(edges.edge, many), 0]})
    polylines = tuple(tuple(drawn.point(v) for v in chain) for chain in _chains(edges.pairs[many]))
    message = (
        f"Non-manifold edges: {_n(len(many), 'edge')} of the boundary, {edges.length(many):.2f} m in all, each shared by "
        f"more than two faces (up to {int(edges.users[many].max())}), of {drawn.objects(faces)}, as where two rooms share "
        "a wall or one surface runs into another. The boundary has no inside and outside there, so it cannot be wound "
        "outward."
    )
    points = tuple(tuple(float(x) for x in drawn.vertices[pair].mean(axis=0)) for pair in edges.pairs[many])
    return SceneIssue("non_manifold_edges", "warning", message, len(many), points, polylines, tuple(drawn.ids[f] for f in faces))


def _duplicate_faces(drawn: _Drawn) -> Optional[SceneIssue]:
    repeated = [i for i, first in enumerate(drawn.original) if first != i]
    if not repeated:
        return None
    pairs = _listed([f"'{drawn.names[i]}' repeats '{drawn.names[drawn.original[i]]}'" for i in repeated])
    message = (
        f"Duplicate faces: {_n(len(repeated), 'face')} with the same corners as another face ({pairs}). The surface is in the scene twice and reflects twice; remove one of each."
    )
    points = tuple(tuple(float(x) for x in drawn.vertices[list(drawn.faces[i])].mean(axis=0)) for i in repeated)
    polylines = tuple(drawn.outline(i) for i in repeated)
    return SceneIssue("duplicate_faces", "warning", message, len(repeated), points, polylines, tuple(drawn.ids[i] for i in repeated))


def _inconsistent_winding(drawn: _Drawn, edges: _BoundaryEdges, is_closed: bool) -> Optional[SceneIssue]:
    # a closed boundary is wound outward by RoomGeometry; an open one is kept as drawn
    if is_closed or not edges.faces:
        return None
    shared = np.flatnonzero(edges.users == 2)
    order = np.argsort(edges.edge, kind="stable")
    by_edge = edges.segments[order]
    edge_of = edges.edge[order]
    first = np.searchsorted(edge_of, shared)
    a, b = by_edge[first], by_edge[first + 1]
    # neighbours agree when they run along their common edge in opposite directions
    same_direction = a[:, 1] == b[:, 1]
    neighbours: Dict[int, List[Tuple[int, bool]]] = {}
    for fa, fb, same in zip(a[:, 0].tolist(), b[:, 0].tolist(), same_direction.tolist()):
        if fa != fb:
            neighbours.setdefault(fa, []).append((fb, same))
            neighbours.setdefault(fb, []).append((fa, same))
    flip: Dict[int, bool] = {}
    against: List[int] = []
    unorientable = 0
    for root in edges.faces:
        if root in flip:
            continue
        flip[root] = False
        component, queue, conflict = [root], [root], False
        while queue:
            face = queue.pop()
            for other, same in neighbours.get(face, ()):
                required = flip[face] != same
                if other not in flip:
                    flip[other] = required
                    component.append(other)
                    queue.append(other)
                elif flip[other] != required:
                    conflict = True
        flipped = [f for f in component if flip[f]]
        if conflict:
            unorientable += 1
            against += component
        elif flipped:
            # the smaller side is the one drawn the wrong way
            against += flipped if 2 * len(flipped) <= len(component) else [f for f in component if not flip[f]]
    if not against:
        return None
    against = sorted(against)
    message = (
        f"Inconsistent winding: {_n(len(against), 'face')} of the boundary, of {drawn.objects(against)}, wound against the "
        "faces sharing their edges. The boundary does not close, so its faces keep the winding they were drawn with, and "
        "reflections off the back of these may be missed; draw them the other way round."
    )
    if unorientable:
        message += f" Of these, {_n(unorientable, 'connected surface')} cannot be wound consistently at all, like a Moebius strip."
    points = tuple(tuple(float(x) for x in drawn.vertices[list(drawn.faces[i])].mean(axis=0)) for i in against)
    return SceneIssue("inconsistent_winding", "warning", message, len(against), points, tuple(drawn.outline(i) for i in against), tuple(drawn.ids[i] for i in against))


def _isolated_faces(drawn: _Drawn, edges: _BoundaryEdges) -> Optional[SceneIssue]:
    if len(edges.faces) < 2:
        return None
    # faces touch through a corner or a T-junction, the vertices of their split segments: a graph of the faces,
    # then the vertices, each face linked to its vertices
    k, n = len(edges.faces), len(drawn.vertices)
    face_index = {f: i for i, f in enumerate(edges.faces)}
    rows = np.array([face_index[f] for f in edges.segments[:, 0].tolist()], dtype=int)
    graph = coo_matrix((np.ones(len(rows)), (rows, k + edges.segments[:, 1])), shape=(k + n, k + n))
    labels = connected_components(graph, directed=False)[1][:k]
    pieces = np.unique(labels)
    if len(pieces) < 2:
        return None
    not_closing = np.isin(edges.edge, np.flatnonzero(edges.users != 2))
    open_piece = set(labels[rows[not_closing]].tolist())
    areas = {label: float(drawn.areas[[edges.faces[i] for i in np.flatnonzero(labels == label)]].sum()) for label in pieces.tolist()}
    largest = max(areas, key=areas.get)
    isolated = [label for label in pieces.tolist() if label != largest and label in open_piece]
    if not isolated:
        return None
    faces = sorted(edges.faces[i] for i in np.flatnonzero(np.isin(labels, isolated)))
    message = (
        f"Isolated faces: {_n(len(faces), 'face')} of the boundary, of {drawn.objects(faces)}, in {_n(len(isolated), 'piece')} "
        "closing no volume and sharing no edge or corner with the rest of the boundary. A surface that stands free in the "
        "room reflects from both sides only as an obstacle: give it role='obstacle'."
    )
    points = tuple(tuple(float(x) for x in drawn.vertices[list(drawn.faces[i])].mean(axis=0)) for i in faces)
    return SceneIssue("isolated_faces", "warning", message, len(faces), points, tuple(drawn.outline(i) for i in faces), tuple(drawn.ids[i] for i in faces))


def _near_surface(drawn: _Drawn, points, min_distance: float) -> Optional[SceneIssue]:
    if not points or min_distance <= 0.0:
        return None
    triangles, owner = _triangles_of(drawn)
    lows, highs = triangles.min(axis=1), triangles.max(axis=1)
    near = []
    for label, point in points:
        # only triangles whose box comes within min_distance can be that close
        candidates = np.flatnonzero(np.all((lows - min_distance <= point) & (point <= highs + min_distance), axis=1))
        if len(candidates) == 0:
            continue
        distances = _point_triangle_distances(triangles[candidates], point)
        nearest = int(np.argmin(distances))
        if distances[nearest] < min_distance:
            near.append((label, point, float(distances[nearest]), int(owner[candidates[nearest]])))
    if not near:
        return None
    listed = _listed([f"{label} {distance:.3f} m from '{drawn.names[face]}'" for label, _, distance, face in near])
    message = (
        f"Near a surface: {_n(len(near), 'source or receiver', 'sources and receivers')} closer than {min_distance:g} m to "
        f"a surface: {listed}. A reflection off that surface arrives almost with the direct sound, and the ray tracer's "
        "receiver sphere may cross it; move them further into the room if this is not intended."
    )
    faces = tuple(dict.fromkeys(drawn.ids[face] for *_, face in near))
    return SceneIssue("near_surface", "warning", message, len(near), tuple(tuple(float(x) for x in p) for _, p, _, _ in near), (), faces)


def _triangles_of(drawn: _Drawn) -> Tuple[np.ndarray, np.ndarray]:
    """Fan triangles ``(n, 3, 3)`` of every drawn face, and the drawn face of each."""
    triangles = _fan_triangles(drawn.vertices, drawn.faces)
    owner = np.repeat(np.arange(len(drawn.faces)), [len(f) - 2 for f in drawn.faces])
    return triangles, owner


def _point_triangle_distances(triangles: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Distance from ``point`` to each triangle ``(n, 3, 3)``: the closest point on a triangle, Ericson, Real-Time
    Collision Detection (2005), 5.1.5, vectorised over the triangles."""
    a = triangles[:, 0]
    ab = triangles[:, 1] - a
    ac = triangles[:, 2] - a
    ap = point - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = ap - ab
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = ap - ac
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denominator = va + vb + vc
    safe = np.where(np.abs(denominator) > 0.0, denominator, 1.0)
    closest = a + ab * (vb / safe)[:, None] + ac * (vc / safe)[:, None]

    def on_edge(mask, start, direction, numerator, denominator):
        t = np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0.0), 0.0, 1.0)
        closest[mask] = (start + direction * t[:, None])[mask]

    # the edge regions BC, AC and AB, then the corners; later ones win
    on_edge((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), a + ab, ac - ab, d4 - d3, (d4 - d3) + (d5 - d6))
    on_edge((vb <= 0) & (d2 >= 0) & (d6 <= 0), a, ac, d2, d2 - d6)
    on_edge((vc <= 0) & (d1 >= 0) & (d3 <= 0), a, ab, d1, d1 - d3)
    for mask, corner in (((d6 >= 0) & (d5 <= d6), a + ac), ((d3 >= 0) & (d4 <= d3), a + ab), ((d1 <= 0) & (d2 <= 0), a)):
        closest[mask] = corner[mask]
    return np.linalg.norm(closest - point, axis=1)


# =============================================================================
# The thorough checks: rays from the sources and receivers
# =============================================================================


class _Rays:
    """The drawn triangles for ray casting: first hits by Moeller and Trumbore (1997), in chunks of rays."""

    def __init__(self, triangles: np.ndarray, owner: np.ndarray):
        self.v0 = triangles[:, 0]
        self.e1 = triangles[:, 1] - self.v0
        self.e2 = triangles[:, 2] - self.v0
        self.owner = owner
        normals = np.cross(self.e1, self.e2)
        self.normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

    def _t(self, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """(rays, triangles) distances along each ray to each triangle it crosses, inf where it misses."""
        p = np.cross(directions[:, None, :], self.e2[None, :, :])
        determinant = np.einsum("fk,rfk->rf", self.e1, p)
        valid = np.abs(determinant) > 1e-12
        inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=valid)
        s = origins[:, None, :] - self.v0[None, :, :]
        u = np.einsum("rfk,rfk->rf", s, p) * inverse
        q = np.cross(s, self.e1[None, :, :])
        v = np.einsum("rk,rfk->rf", directions, q) * inverse
        t = np.einsum("fk,rfk->rf", self.e2, q) * inverse
        hit = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0)
        return np.where(hit, t, np.inf)

    def first_hits(self, origins: np.ndarray, directions: np.ndarray, start: float) -> Tuple[np.ndarray, np.ndarray]:
        """``(t, triangle)`` of each ray's first hit beyond ``start``; ``(inf, -1)`` where it hits nothing."""
        t_out = np.full(len(origins), np.inf)
        hit_out = np.full(len(origins), -1)
        chunk = max(1, int(_RAY_TESTS_PER_CHUNK // max(len(self.v0), 1)))
        for k in range(0, len(origins), chunk):
            t = self._t(origins[k : k + chunk], directions[k : k + chunk])
            t[t <= start] = np.inf
            nearest = np.argmin(t, axis=1)
            best = t[np.arange(len(nearest)), nearest]
            t_out[k : k + chunk] = best
            hit_out[k : k + chunk] = np.where(np.isfinite(best), nearest, -1)
        return t_out, hit_out

    def sees(self, point: np.ndarray, targets: np.ndarray, margin: float) -> bool:
        """Whether a segment from ``point`` to one of ``targets`` (k, 3) crosses no triangle more than ``margin``
        metres from its ends."""
        directions = targets - point
        lengths = np.linalg.norm(directions, axis=1)
        chunk = max(1, int(_RAY_TESTS_PER_CHUNK // max(len(self.v0), 1)))
        for k in range(0, len(targets), chunk):
            t = self._t(np.repeat(point[None, :], len(directions[k : k + chunk]), axis=0), directions[k : k + chunk])
            end = margin / np.maximum(lengths[k : k + chunk], 1e-300)
            blocked = np.any((t > end[:, None]) & (t < 1.0 - end[:, None]), axis=1)
            if not blocked.all():
                return True
        return False

    def crossed(self, a: np.ndarray, b: np.ndarray, margin: float) -> np.ndarray:
        """Triangles the segment ``a -> b`` crosses more than ``margin`` metres from either end."""
        length = float(np.linalg.norm(b - a))
        if length <= 2.0 * margin:
            return np.zeros(0, dtype=int)
        t = self._t(a[None, :], (b - a)[None, :])[0]
        return np.flatnonzero((t > margin / length) & (t < 1.0 - margin / length))


def _cosine_directions(normals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lambert (cosine-weighted) directions about each unit normal."""
    u1, u2 = rng.random(len(normals)), rng.random(len(normals))
    r, phi = np.sqrt(u1), 2.0 * np.pi * u2
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(normals, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normals, t1)
    return (r * np.cos(phi))[:, None] * t1 + (r * np.sin(phi))[:, None] * t2 + np.sqrt(1.0 - u1)[:, None] * normals


@dataclass
class _Walk:
    reached: np.ndarray  # (k, 3) the seed and points its rays reached, just off the surfaces on the air's side
    hits: np.ndarray  # (faces,) hits per drawn face
    escaped: int  # rays that hit nothing within the walk
    leaks: np.ndarray  # (k, 3) surface points rays left the room from


def _walk(rays: _Rays, n_faces: int, seed: np.ndarray, n_rays: int, rng: np.random.Generator, nudge: float) -> _Walk:
    """Rays from ``seed`` in every direction, each reflected diffusely ``_BOUNCES`` times."""
    directions = rng.normal(size=(n_rays, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origins = np.repeat(seed[None, :], n_rays, axis=0)
    hits = np.zeros(n_faces, dtype=int)
    escaped, leaks, reached = 0, [], [seed[None, :]]
    for bounce in range(_BOUNCES + 1):
        t, triangle = rays.first_hits(origins, directions, 0.0)
        missed = triangle < 0
        escaped += int(missed.sum())
        if bounce > 0 and missed.any():
            leaks.append(origins[missed])
        keep = ~missed
        if not keep.any():
            break
        origins, directions, t, triangle = origins[keep], directions[keep], t[keep], triangle[keep]
        face = rays.owner[triangle]
        normals = rays.normals[triangle]
        front = np.einsum("ij,ij->i", directions, normals) < 0.0
        np.add.at(hits, face, 1)
        towards = np.where(front[:, None], normals, -normals)
        origins = origins + t[:, None] * directions + nudge * towards
        reached.append(origins)
        if bounce == _BOUNCES:
            break
        directions = _cosine_directions(towards, rng)
    reached = np.vstack(reached)
    # an even sample, the seed first
    reached = reached[np.unique(np.linspace(0, len(reached) - 1, _VISIBILITY_POINTS).astype(int))]
    return _Walk(reached, hits, escaped, np.vstack(leaks) if leaks else np.zeros((0, 3)))


def _thorough_checks(drawn: _Drawn, geometry: RoomGeometry, sources, receivers) -> List[Optional[SceneIssue]]:
    triangles, owner = _triangles_of(drawn)
    rays = _Rays(triangles, owner)
    extent = float(np.ptp(drawn.vertices, axis=0).max())
    seeds = sources + receivers
    walks: List[_Walk] = []
    n_rays = 0
    if seeds:
        n_rays = int(np.clip(_RAY_TEST_BUDGET / (len(triangles) * (_BOUNCES + 1) * len(seeds)), *_RAYS_PER_SEED))
        rng = np.random.default_rng(0)
        walks = [_walk(rays, len(drawn.faces), point, n_rays, rng, 1e-6 * extent) for _, point in seeds]
    return [
        _separate_air_volumes(rays, sources, receivers, walks, n_rays, 1e-7 * extent),
        _unreached_faces(drawn, geometry, walks, n_rays),
        _leaks(drawn, sources, walks, n_rays),
        _blocked_direct_path(drawn, rays, sources, receivers, extent),
    ]


def _separate_air_volumes(rays: _Rays, sources, receivers, walks: List[_Walk], n_rays: int, margin: float) -> Optional[SceneIssue]:
    if not sources or not receivers:
        return None
    seeds = sources + receivers
    # two seeds share their air when one sees a point the other's rays reached; a face may span two volumes, so
    # reaching the same face is not enough
    parent = list(range(len(walks)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(walks)):
        for j in range(i + 1, len(walks)):
            if root(i) != root(j) and (rays.sees(seeds[j][1], walks[i].reached, margin) or rays.sees(seeds[i][1], walks[j].reached, margin)):
                parent[root(i)] = root(j)
    apart = [(s, r) for s in range(len(sources)) for r in range(len(receivers)) if root(s) != root(len(sources) + r)]
    if not apart:
        return None
    listed = _listed([f"{sources[s][0]} and {receivers[r][0].lower()}" for s, r in apart])
    message = (
        f"Separate air volumes: {_n(len(apart), 'source-receiver pair')} in separate air volumes: {listed}. In each, "
        f"neither sees any of the points {n_rays} rays from the other reached, each reflected up to {_BOUNCES} times. "
        "Their responses hold no sound; an obstacle or a boundary surface may close off part of the room."
    )
    polylines = tuple((tuple(map(float, sources[s][1])), tuple(map(float, receivers[r][1]))) for s, r in apart)
    return SceneIssue("separate_air_volumes", "warning", message, len(apart), (), polylines, ())


def _unreached_faces(drawn: _Drawn, geometry: RoomGeometry, walks: List[_Walk], n_rays: int) -> Optional[SceneIssue]:
    if not walks:
        return None
    exposed = set(geometry._exposed_faces)
    n_boundary, n_obstacles = drawn.n_boundary, len(geometry.obstacle_faces)
    # an obstacle face is exposed if either copy is: the back copies follow the front ones
    is_exposed = [i in exposed for i in range(n_boundary)]
    is_exposed += [(n_boundary + k) in exposed or (n_boundary + n_obstacles + k) in exposed for k in range(n_obstacles)]
    hits = np.sum([walk.hits for walk in walks], axis=0)
    candidates = np.flatnonzero(is_exposed)
    # the hits each face would get if the walk spread evenly over the exposed area
    expected = hits.sum() * drawn.areas / max(float(drawn.areas[candidates].sum()), 1e-300)
    unreached = [int(i) for i in candidates if hits[i] == 0 and expected[i] >= _EXPECTED_HITS and drawn.original[i] == i]
    if not unreached:
        return None
    message = (
        f"Unreached faces: {_n(len(unreached), 'face')} exposed to the air, of {drawn.objects(unreached)}, reached by none of the {int(hits.sum())} "
        f"ray hits from the sources and receivers, where about {_EXPECTED_HITS:g} or more were expected: they may face "
        "a part of the room no source or receiver is in, or the inside of a closed object."
    )
    points = tuple(tuple(float(x) for x in drawn.vertices[list(drawn.faces[i])].mean(axis=0)) for i in unreached)
    return SceneIssue("unreached_faces", "info", message, len(unreached), points, tuple(drawn.outline(i) for i in unreached), tuple(drawn.ids[i] for i in unreached))


def _leaks(drawn: _Drawn, sources, walks: List[_Walk], n_rays: int) -> Optional[SceneIssue]:
    # without boundary faces every ray leaves: an open field, as RoomGeometry warns
    if drawn.n_boundary == 0 or not sources:
        return None
    leaking = [(k, walks[k].escaped / n_rays) for k in range(len(sources)) if walks[k].escaped / n_rays >= _LEAK_SHARE]
    if not leaking:
        return None
    points = np.vstack([walks[k].leaks for k, _ in leaking])
    if len(points) > _LEAK_POINTS:
        points = points[np.linspace(0, len(points) - 1, _LEAK_POINTS).astype(int)]
    listed = _listed([f"{sources[k][0]} {100.0 * share:.1f} %" for k, share in leaking])
    message = (
        f"Leaks: {_n(len(leaking), 'source')} losing sound out of the room; of their rays, each reflected up to {_BOUNCES} "
        f"times, these shares hit nothing: {listed}. The points are where rays left from a surface."
    )
    return SceneIssue("leaks", "warning", message, len(leaking), tuple(tuple(float(x) for x in p) for p in points), (), ())


def _blocked_direct_path(drawn: _Drawn, rays: _Rays, sources, receivers, extent: float) -> Optional[SceneIssue]:
    blocked = []
    for label_s, s in sources:
        for label_r, r in receivers:
            crossed = rays.crossed(s, r, 1e-6 * extent)
            if len(crossed):
                faces = sorted({int(f) for f in rays.owner[crossed]})
                blocked.append((label_s, label_r, s, r, faces))
    if not blocked:
        return None
    listed = _listed([f"{ls} to {lr.lower()} by {drawn.objects(faces)}" for ls, lr, _, _, faces in blocked])
    message = f"Blocked direct path: {_n(len(blocked), 'source-receiver pair')} with a surface between them, so no direct sound: {listed}."
    polylines = tuple((tuple(map(float, s)), tuple(map(float, r))) for _, _, s, r, _ in blocked)
    faces = tuple(dict.fromkeys(drawn.ids[f] for *_, fs in blocked for f in fs))
    return SceneIssue("blocked_direct_path", "info", message, len(blocked), (), polylines, faces)
