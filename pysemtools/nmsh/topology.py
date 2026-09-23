"""
Topological operations on the vertex ids of a hexahedral mesh.

The functions in this module work on the (nelv, 8) array of global point ids
stored in a ``.nmsh`` file. They de-duplicate points, apply Neko's periodic
merges, count unique faces and edges and build the element dual graph used
by the partitioners. Everything is vectorised numpy and sort based, so the
memory footprint scales with the number of element corners.
"""

import numpy as np

from ..io.nmsh import FACE_VERTICES, EDGE_VERTICES, NmshFormatError, ZONE_PERIODIC

__all__ = [
    "deduplicate_points",
    "periodic_min_merge",
    "periodic_replace_merge",
    "compress_ids",
    "face_multiplicity",
    "count_edges",
    "skin",
    "dual_graph",
]


def deduplicate_points(xyz):
    """
    Assign a global id to each distinct corner coordinate.

    Ids are 1-based and follow the order of first appearance. Coordinates are
    compared bit-exactly as float64 triples, which matches the point table of
    Neko's ``.re2`` reader.

    Parameters
    ----------
    xyz : ndarray
        Corner coordinates, shape (nelv, 8, 3), float64.

    Returns
    -------
    vid : ndarray
        Point ids, shape (nelv, 8), int32.
    n_unique : int
        Number of distinct points.

    Notes
    -----
    The corners are viewed as 24-byte keys and sorted, so the transient
    memory cost is roughly 45 bytes per corner.
    """
    n8 = xyz.shape[0] * 8
    flat = np.ascontiguousarray(xyz, dtype=np.float64).reshape(n8, 3)
    keys = flat.view([("", "V24")]).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    rank = np.empty(first.size, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    vid = (rank[inverse] + 1).reshape(-1, 8)
    if first.size > np.iinfo(np.int32).max:
        raise NmshFormatError(
            "More than 2**31 unique points, the .nmsh format stores 32-bit point ids"
        )
    return vid.astype(np.int32), int(first.size)


def periodic_min_merge(vidx, zones, pos_of_elid):
    """
    Merge periodic points by taking the minimum of the own and the stored id.

    Every corner named by a periodic zone record takes
    ``min(own id, stored global id)``, applied over the whole set at once.
    This is the merge used by the partitioners to build a periodic dual graph.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8), int64.
    zones : ndarray
        Zone records of dtype :data:`pysemtools.io.nmsh.ZONE_DT`,
        already validated.
    pos_of_elid : ndarray
        Map from element id to record position, see
        :meth:`pysemtools.datatypes.nmsh.NmshMesh.element_positions`.

    Returns
    -------
    ndarray
        Merged point ids, shape (nelv, 8).
    """
    z5 = zones[zones["t"] == ZONE_PERIODIC]
    if not z5.size:
        return vidx
    nelv = vidx.shape[0]
    uniq = np.unique(vidx)
    merge = uniq.copy()
    pos = pos_of_elid[z5["e"].astype(np.int64)]
    slots = FACE_VERTICES[z5["f"].astype(np.int64) - 1]
    raw = vidx[pos[:, None], slots]
    ridx = np.searchsorted(uniq, raw.ravel())
    np.minimum.at(merge, ridx, z5["g"].astype(np.int64).ravel())
    return merge[np.searchsorted(uniq, vidx.ravel())].reshape(nelv, 8)


def periodic_replace_merge(vidx, zones, pos_of_elid):
    """
    Merge periodic points by replacing them with the stored global ids.

    Corner ``k`` of a periodic facet takes the stored ``g[k]`` directly, with
    the last record winning. This is what Neko's ``apply_periodic_facet``
    does when reading the mesh, so it reproduces the sizes Neko reports.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8), int64.
    zones : ndarray
        Zone records of dtype :data:`pysemtools.io.nmsh.ZONE_DT`,
        already validated.
    pos_of_elid : ndarray
        Map from element id to record position.

    Returns
    -------
    ndarray
        Merged point ids, shape (nelv, 8).
    """
    z5 = zones[zones["t"] == ZONE_PERIODIC]
    if not z5.size:
        return vidx
    nelv = vidx.shape[0]
    remap = {}
    for rec in z5:
        pos = pos_of_elid[int(rec["e"])]
        slots = FACE_VERTICES[int(rec["f"]) - 1]
        for k in range(4):
            remap[int(vidx[pos, slots[k]])] = int(rec["g"][k])
    keys = np.fromiter(remap.keys(), dtype=np.int64, count=len(remap))
    vals = np.fromiter(remap.values(), dtype=np.int64, count=len(remap))
    order = np.argsort(keys)
    keys, vals = keys[order], vals[order]
    idx = np.searchsorted(keys, vidx.ravel())
    idx[idx >= keys.size] = 0
    hit = keys[idx] == vidx.ravel()
    out = vidx.ravel().copy()
    out[hit] = vals[idx[hit]]
    return out.reshape(nelv, 8)


def compress_ids(vidx):
    """
    Compress arbitrary point ids to dense 0-based ids.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8).

    Returns
    -------
    ndarray
        Dense ids ``0..n-1`` in sorted-id order, same shape, int64.
    """
    _, cell = np.unique(vidx.ravel(), return_inverse=True)
    return cell.reshape(vidx.shape).astype(np.int64)


def _pack_faces(vidx):
    """Canonical 16-byte key per (element, facet): the sorted corner ids packed in two uint64."""
    f = vidx[:, FACE_VERTICES].reshape(-1, 4).astype(np.uint64)
    f.sort(axis=1)
    keys = np.empty((f.shape[0], 2), dtype=np.uint64)
    keys[:, 0] = (f[:, 0] << np.uint64(32)) | f[:, 1]
    keys[:, 1] = (f[:, 2] << np.uint64(32)) | f[:, 3]
    return keys


def face_multiplicity(vidx):
    """
    Count how many times the face of each (element, facet) pair occurs in the mesh.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8).

    Returns
    -------
    counts : ndarray
        Multiplicity of each facet, shape (nelv, 6). A value of 1 marks an
        external face.
    n_unique : int
        Number of unique faces in the mesh.
    """
    keys = _pack_faces(vidx).view([("", "V16")]).ravel()
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return counts[inverse].reshape(-1, 6), int(counts.size)


def count_edges(vidx):
    """
    Count the unique edges of the mesh.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8).

    Returns
    -------
    int
        Number of unique edges.
    """
    e = vidx[:, EDGE_VERTICES].reshape(-1, 2).astype(np.uint64)
    lo = np.minimum(e[:, 0], e[:, 1])
    hi = np.maximum(e[:, 0], e[:, 1])
    return int(np.unique((lo << np.uint64(32)) | hi).size)


def skin(vidx):
    """
    Find the external surface of the mesh.

    Parameters
    ----------
    vidx : ndarray
        Point ids, shape (nelv, 8). With raw (unmerged) ids the periodic
        boundaries are part of the skin, with merged ids they are not.

    Returns
    -------
    elem_pos : ndarray
        Record positions of the elements with an external facet.
    facet : ndarray
        The 0-based facet index of each entry in ``elem_pos``.
    """
    mult, _ = face_multiplicity(vidx)
    epos, fct = np.nonzero(mult == 1)
    return epos.astype(np.int64), fct.astype(np.int64)


def dual_graph(cell):
    """
    Build the vertex-weighted element dual graph.

    The graph is ``A = E E^T`` with the diagonal removed, where ``E`` is the
    element to vertex incidence matrix, so ``A[i, j]`` is the number of
    vertices shared by elements ``i`` and ``j``.

    Parameters
    ----------
    cell : ndarray
        Dense 0-based point ids, shape (nelv, 8), see :func:`compress_ids`.

    Returns
    -------
    scipy.sparse.csr_matrix
        The symmetric weighted adjacency matrix of shape (nelv, nelv).
    """
    import scipy.sparse as sp  # pylint: disable=import-outside-toplevel

    nelv = cell.shape[0]
    npts = int(cell.max()) + 1
    rows = np.repeat(np.arange(nelv, dtype=np.int64), 8)
    incidence = sp.csr_matrix(
        (np.ones(nelv * 8), (rows, cell.ravel())), shape=(nelv, npts)
    )
    adjacency = (incidence @ incidence.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency
