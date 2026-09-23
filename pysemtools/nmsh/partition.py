"""
Element partitioning of ``.nmsh`` meshes.

Neko distributes the elements of a mesh file linearly over the ranks: rank
``i`` of a ``P`` rank run reads the ``i``-th contiguous block of the file,
with block sizes ``nelv // P`` plus one extra element for the first
``nelv % P`` ranks. The :class:`NmshPartitioner` computes a partition with a
graph or geometric algorithm and writes a reordered mesh whose contiguous
blocks are exactly the partitions, so that the linear read reproduces them.
"""

import numpy as np
from mpi4py import MPI

from ..monitoring.logger import Logger
from ..datatypes.nmsh import NmshMesh
from ..io.nmsh import ZONE_PERIODIC, ZONE_LABELLED
from .topology import periodic_min_merge, compress_ids, dual_graph

__all__ = [
    "NmshPartitioner",
    "neko_linear_sizes",
    "spectral_partition",
    "metis_partition",
    "geometric_partition",
    "repair_sizes",
    "weighted_cut",
    "reorder_mesh",
]


def neko_linear_sizes(nelv, nparts):
    """
    Per-rank element counts of Neko's linear distribution.

    Parameters
    ----------
    nelv : int
        Number of elements.
    nparts : int
        Number of ranks.

    Returns
    -------
    ndarray
        Element count of each rank, shape (nparts,). The first
        ``nelv % nparts`` ranks get one extra element.
    """
    base, rem = divmod(nelv, nparts)
    sizes = np.full(nparts, base, dtype=np.int64)
    sizes[:rem] += 1
    return sizes


def _share(nelv, nparts, base, q1):
    """Sum of the linear shares of ranks base .. base + q1 - 1 (closed form)."""
    per_rank, rem = divmod(nelv, nparts)
    return q1 * per_rank + max(0, min(base + q1, rem) - base)


def weighted_cut(adjacency, part):
    """
    Weight of the graph edges cut by a partition.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Weighted element dual graph, see :func:`pysemtools.nmsh.topology.dual_graph`.
    part : ndarray
        Partition id of each element.

    Returns
    -------
    cut : float
        Total weight of the cut edges.
    total : float
        Total weight of all edges.
    """
    coo = adjacency.tocoo()
    mask = part[coo.row] != part[coo.col]
    return float(coo.data[mask].sum()) / 2.0, float(coo.data.sum()) / 2.0


def _low_modes(sub_adjacency, n, kmodes, log=None, rng_seed=12345):
    """
    Lowest non-trivial eigenvectors of the Laplacian of a sub-graph.

    Dense for small graphs, shift-invert Lanczos for medium ones and
    pyamg-preconditioned LOBPCG for large ones (falling back to shift-invert
    if pyamg is not installed).
    """
    from scipy.sparse.csgraph import laplacian  # pylint: disable=import-outside-toplevel
    from scipy.sparse.linalg import eigsh  # pylint: disable=import-outside-toplevel

    lap = laplacian(sub_adjacency).tocsr()
    k = min(kmodes + 1, n - 1)
    if n <= 800:
        _, vecs = np.linalg.eigh(lap.toarray())
        return vecs[:, 1 : 1 + kmodes]
    v0 = np.random.default_rng(rng_seed).standard_normal(n)
    if n > 50_000:
        try:
            import pyamg  # pylint: disable=import-outside-toplevel
            from scipy.sparse.linalg import lobpcg  # pylint: disable=import-outside-toplevel

            ml = pyamg.smoothed_aggregation_solver(lap.tocsr().astype(np.float64))
            precond = ml.aspreconditioner()
            x0 = np.random.default_rng(rng_seed).standard_normal((n, k))
            x0[:, 0] = 1.0
            vals, vecs = lobpcg(lap, x0, M=precond, largest=False, tol=1e-6, maxiter=200)
            order = np.argsort(vals)
            return vecs[:, order[1 : 1 + kmodes]]
        except ImportError:
            if log:
                log.write(
                    "warning",
                    f"pyamg not installed, falling back to shift-invert Lanczos on a "
                    f"{n}-element subset (may be slow; pip install pyamg, or use the "
                    "metis or geometric backend)",
                )
        except Exception as ex:  # pylint: disable=broad-except
            if log:
                log.write(
                    "warning",
                    f"pyamg/LOBPCG failed on a {n}-element subset ({ex}), "
                    "falling back to shift-invert Lanczos",
                )
    vals, vecs = eigsh(lap.tocsc(), k=k, sigma=-1e-6, which="LM", v0=v0)
    order = np.argsort(vals)
    return vecs[:, order[1 : 1 + kmodes]]


def _sides_connected(sub_adjacency, side):
    from scipy.sparse.csgraph import connected_components  # pylint: disable=import-outside-toplevel

    for s in (0, 1):
        idx = np.flatnonzero(side == s)
        if idx.size == 0:
            continue
        ncomp, _ = connected_components(sub_adjacency[idx][:, idx], directed=False)
        if ncomp > 1:
            return False
    return True


def _region_grow(sub_adjacency, n, n1, log=None):
    """
    Deterministic balanced split by breadth-first region growing.

    Tries a BFS from the first node and, if the complement comes out
    disconnected, the symmetric grow from the last reached node. When no
    balanced connected split exists the first split is returned with a
    warning; only the cut quality is affected.
    """
    from scipy.sparse.csgraph import breadth_first_order  # pylint: disable=import-outside-toplevel

    def grow(start, take_n, claimed_side):
        order = breadth_first_order(
            sub_adjacency, start, directed=False, return_predecessors=False
        )
        side = np.full(n, 1 - claimed_side, dtype=np.int8)
        take = order[: min(take_n, order.size)]
        side[take] = claimed_side
        short = take_n - take.size
        if short > 0:
            rest = np.flatnonzero(side != claimed_side)[:short]
            side[rest] = claimed_side
        return side, order

    side, order = grow(0, n1, 0)
    if _sides_connected(sub_adjacency, side):
        return side
    alt, _ = grow(int(order[-1]), n - n1, 1)
    if _sides_connected(sub_adjacency, alt):
        return alt
    if log:
        log.write(
            "warning",
            f"No balanced connected bisection exists for a {n}-element sub-graph; "
            "one side stays disconnected (affects cut quality only)",
        )
    return side


def spectral_partition(adjacency, nelv, nparts, kmodes=4, log=None):
    """
    Recursive spectral bisection with exact Neko block sizes.

    This is the algorithm of Nek5000's ``genmap`` with scipy eigensolvers.
    At every level the left sub-tree receives exactly the sum of the linear
    shares of its ranks, so the final part sizes match
    :func:`neko_linear_sizes`. Among the ``kmodes`` lowest Fiedler-like
    modes the one with the smallest cut that keeps both sides connected is
    chosen; if none does, a region growing split is used instead.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Weighted element dual graph.
    nelv : int
        Number of elements.
    nparts : int
        Number of partitions.
    kmodes : int, optional
        Number of eigenvectors tried per bisection. Default is 4.
    log : Logger, optional
        Logger for notes on degenerate sub-graphs.

    Returns
    -------
    ndarray
        Partition id of each element, shape (nelv,), int64.
    """
    part = np.zeros(nelv, dtype=np.int64)

    def rec(idx, q, base):
        n = idx.size
        if q <= 1 or n == 0:
            part[idx] = base
            return
        q1 = q // 2
        n1 = _share(nelv, nparts, base, q1)
        if n <= 2 or n1 == 0 or n1 == n:
            left, right = idx[:n1], idx[n1:]
        else:
            sub = adjacency[idx][:, idx].tocsr()
            modes = _low_modes(sub, n, min(kmodes, n - 1), log=log)
            best = None
            coo = sub.tocoo()
            for c in range(modes.shape[1]):
                f = modes[:, c]
                j = int(np.argmax(np.abs(f)))
                if f[j] < 0:
                    f = -f
                order = np.argsort(f, kind="stable")
                side = np.ones(n, dtype=np.int8)
                side[order[:n1]] = 0
                cut = float(coo.data[side[coo.row] != side[coo.col]].sum()) / 2
                conn = _sides_connected(sub, side)
                score = cut if conn else cut + 1e12
                if best is None or score < best[0]:
                    best = (score, side, conn)
            side = best[1]
            if not best[2]:
                side = _region_grow(sub, n, n1, log=log)
            left = idx[side == 0]
            right = idx[side == 1]
        rec(left, q1, base)
        rec(right, q - q1, base + q1)

    rec(np.arange(nelv, dtype=np.int64), nparts, 0)
    return part


def metis_partition(adjacency, nelv, nparts, log=None):
    """
    Multilevel k-way partition with METIS, repaired to exact Neko block sizes.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Weighted element dual graph.
    nelv : int
        Number of elements.
    nparts : int
        Number of partitions.
    log : Logger, optional
        Logger for notes on retries and repairs.

    Returns
    -------
    ndarray
        Partition id of each element, shape (nelv,), int64.

    Raises
    ------
    ImportError
        If pymetis is not installed.
    RuntimeError
        If METIS cannot produce ``nparts`` non-empty parts.
    """
    try:
        import pymetis  # pylint: disable=import-outside-toplevel
    except ImportError as ex:
        raise ImportError("The metis backend needs pymetis (pip install pymetis)") from ex
    if nparts == 1:
        return np.zeros(nelv, dtype=np.int64)
    csr = adjacency.tocsr()
    if csr.nnz >= 2**31:
        raise RuntimeError(
            f"Dual graph too large for METIS 32-bit indices ({csr.nnz} edges); "
            "use the geometric backend"
        )
    xadj = csr.indptr.astype(np.int32)
    adjncy = csr.indices.astype(np.int32)
    eweights = np.rint(csr.data).astype(np.int32)

    def _part(recursive=False):
        try:  # pymetis >= 2025.2
            adj = pymetis.CSRAdjacency(adj_starts=xadj, adjacent=adjncy)
            return pymetis.part_graph(
                nparts, adjacency=adj, eweights=eweights, recursive=recursive
            )
        except (AttributeError, TypeError):  # older pymetis
            return pymetis.part_graph(
                nparts, xadj=xadj, adjncy=adjncy, eweights=eweights, recursive=recursive
            )

    _, membership = _part()
    part = np.asarray(membership, dtype=np.int64)
    if np.unique(part).size < nparts:
        if log:
            log.write(
                "warning",
                f"k-way METIS returned {np.unique(part).size} non-empty parts; "
                "retrying with recursive bisection",
            )
        _, membership = _part(recursive=True)
        part = np.asarray(membership, dtype=np.int64)
    if np.unique(part).size < nparts:
        raise RuntimeError(
            f"METIS produced only {np.unique(part).size} non-empty parts of {nparts} "
            "requested; use the spectral or geometric backend for this nparts/nelv ratio"
        )
    return repair_sizes(adjacency, part, neko_linear_sizes(nelv, nparts), log=log)


def repair_sizes(adjacency, part, target, log=None):
    """
    Move elements between parts until the part sizes equal ``target`` exactly.

    METIS is only near-balanced. This pass first relabels the parts so that
    the largest ones land on the ranks with the larger share, which minimises
    the number of moves, and then moves boundary elements with the strongest
    ties to an under-full part one at a time.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Weighted element dual graph.
    part : ndarray
        Partition id of each element.
    target : ndarray
        Required size of each part, see :func:`neko_linear_sizes`.
    log : Logger, optional
        Logger for reporting the number of moved elements.

    Returns
    -------
    ndarray
        The repaired partition.
    """
    nparts = target.size
    sizes = np.bincount(part, minlength=nparts)
    order_p = np.argsort(-sizes, kind="stable")
    order_r = np.argsort(-target, kind="stable")
    relabel = np.empty(nparts, dtype=np.int64)
    relabel[order_p] = order_r
    part = relabel[part]
    sizes = np.bincount(part, minlength=nparts)

    csr = adjacency.tocsr()
    moved = 0
    while True:
        over = np.flatnonzero(sizes > target)
        if over.size == 0:
            break
        src = int(over[0])
        under = np.flatnonzero(sizes < target)
        cand = np.flatnonzero(part == src)
        sub = csr[cand]
        gains = np.stack([sub @ (part == dst).astype(np.float64) for dst in under])
        k = int(np.argmax(gains))
        dst = int(under[k // cand.size])
        e = int(cand[k % cand.size])
        part[e] = dst
        sizes[src] -= 1
        sizes[dst] += 1
        moved += 1
        if moved > len(part):
            raise RuntimeError("Size-repair pass failed to converge")
    if moved and log:
        log.write(
            "info", f"Moved {moved} element(s) to match Neko's exact linear block sizes"
        )
    return part


def geometric_partition(centroids, nelv, nparts):
    """
    Recursive coordinate bisection on element centroids.

    Periodic wrap-around is ignored, which is a known quality trade-off, but
    the method needs neither scipy nor the vertex merge.

    Parameters
    ----------
    centroids : ndarray
        Element centroids, shape (nelv, 3).
    nelv : int
        Number of elements.
    nparts : int
        Number of partitions.

    Returns
    -------
    ndarray
        Partition id of each element, shape (nelv,), int64.
    """
    part = np.zeros(nelv, dtype=np.int64)

    def rec(idx, q, base):
        n = idx.size
        if q <= 1 or n == 0:
            part[idx] = base
            return
        q1 = q // 2
        n1 = _share(nelv, nparts, base, q1)
        c = centroids[idx]
        axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        order = np.argsort(c[:, axis], kind="stable")
        rec(idx[order[:n1]], q1, base)
        rec(idx[order[n1:]], q - q1, base + q1)

    rec(np.arange(nelv, dtype=np.int64), nparts, 0)
    return part


def reorder_mesh(nmsh, part, log=None):
    """
    Reorder a mesh into contiguous per-partition blocks.

    Elements are sorted by partition id (stable within a block) and renumbered
    ``1..nelv``. Zone and curve element references are remapped and all
    other payloads are kept verbatim.

    Parameters
    ----------
    nmsh : NmshMesh
        The mesh to reorder.
    part : ndarray
        Partition id of each element, in record order.
    log : Logger, optional
        Logger for notes on legacy zone records.

    Returns
    -------
    NmshMesh
        The reordered mesh.
    """
    nelv = nmsh.nelv
    pos_of_elid = nmsh.element_positions()
    order = np.argsort(part, kind="stable")
    newid_of_pos = np.empty(nelv, dtype=np.int64)
    newid_of_pos[order] = np.arange(1, nelv + 1)

    elems_out = nmsh.elems[order].copy()
    elems_out["id"] = np.arange(1, nelv + 1, dtype=np.int32)

    def remap_el(ids):
        return newid_of_pos[pos_of_elid[ids.astype(np.int64)]].astype(np.int32)

    zones, curves = nmsh.zones, nmsh.curves
    z5 = zones[zones["t"] == ZONE_PERIODIC].copy()
    z7 = zones[zones["t"] == ZONE_LABELLED].copy()
    zx = zones[(zones["t"] != ZONE_PERIODIC) & (zones["t"] != ZONE_LABELLED)].copy()
    if z5.size:
        z5["e"] = remap_el(z5["e"])
        z5["p_e"] = remap_el(z5["p_e"])
    if z7.size:
        z7["e"] = remap_el(z7["e"])
        z7["p_e"] = 0  # Neko leaves these unset; write deterministic zeros
        z7["g"] = 0
    if zx.size:
        if log:
            log.write(
                "warning",
                f"Carrying {zx.shape[0]} zone records of types "
                f"{sorted(set(int(t) for t in zx['t']))} through "
                "(element ids renumbered, payload verbatim)",
            )
        zx["e"] = remap_el(zx["e"])
    curves_out = curves.copy()
    if curves_out.size:
        curves_out["e"] = remap_el(curves_out["e"])

    return NmshMesh(elems_out, np.concatenate([z5, z7, zx]), curves_out)


class NmshPartitioner:
    """
    Partition a ``.nmsh`` mesh and reorder it for Neko's linear element distribution.

    This is the mesh-file counterpart of
    :class:`pysemtools.datatypes.msh_partitioning.MeshPartitioner`, which
    redistributes already loaded field data among ranks. Here the partition
    is baked into the element order of the file so that every rank of a
    ``nparts`` rank Neko run receives exactly one partition.

    The partitioning algorithms are global, so a distributed mesh is
    gathered on every rank first. The reordered mesh is replicated; write it
    with ``reordered_mesh().write(path, comm=comm)`` so that rank 0 writes it.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator used for logging.
    nmsh : NmshMesh
        The mesh to partition.

    Attributes
    ----------
    adjacency : scipy.sparse.csr_matrix or None
        The periodic-merged, vertex-weighted element dual graph, built on
        first use by :meth:`build_dual_graph`.
    part : ndarray or None
        Partition id of each element after :meth:`partition`.

    Examples
    --------
    >>> from pysemtools.nmsh import NmshMesh, NmshPartitioner
    >>> nmsh = NmshMesh.from_file("box.nmsh")
    >>> partitioner = NmshPartitioner(comm, nmsh)
    >>> part = partitioner.partition(8, backend="spectral")
    >>> partitioner.reordered_mesh().write("box_8.nmsh")
    """

    def __init__(self, comm, nmsh):
        self.log = Logger(comm=comm, module_name="NmshPartitioner")
        self.comm = comm
        if nmsh.is_distributed:
            self.log.write("debug", "Gathering the distributed mesh for the global partitioning")
            nmsh = nmsh.gather()
        self.nmsh = nmsh
        self.adjacency = None
        self.part = None
        self.nparts = None

    def build_dual_graph(self):
        """
        Build the periodic-merged, vertex-weighted element dual graph.

        Returns
        -------
        scipy.sparse.csr_matrix
            The adjacency matrix, also stored in :attr:`adjacency`.
        """
        if self.adjacency is None:
            self.log.tic()
            self.log.write("info", "Building element dual graph (periodic-merged)")
            pos_of_elid = self.nmsh.element_positions()
            cell = compress_ids(
                periodic_min_merge(self.nmsh.vertex_ids, self.nmsh.zones, pos_of_elid)
            )
            self.adjacency = dual_graph(cell)
            self.log.toc()
        return self.adjacency

    def partition(self, nparts, backend="spectral", compute_stats=True):
        """
        Compute the partition.

        Parameters
        ----------
        nparts : int
            Number of partitions.
        backend : str, optional
            One of ``"spectral"`` (default), ``"metis"`` or ``"geometric"``.
        compute_stats : bool, optional
            Report the edge cut. With the geometric backend, disabling this
            also skips the vertex merge and the dual graph, which gives a
            numpy-only fast path for very large meshes. Default is True.

        Returns
        -------
        ndarray
            Partition id of each element, shape (nelv,), int64.
        """
        nelv = self.nmsh.nelv
        if nparts < 1:
            raise ValueError("nparts must be a positive integer")
        if nparts > nelv:
            raise ValueError(f"nparts ({nparts}) > number of elements ({nelv})")
        if backend not in ("spectral", "metis", "geometric"):
            raise ValueError(f"Unknown backend {backend!r}")
        self.nparts = nparts

        need_graph = backend in ("spectral", "metis") or compute_stats
        if need_graph:
            self.build_dual_graph()
        else:
            self.log.write("debug", "Skipping dual graph (geometric backend, no stats)")

        self.log.tic()
        self.log.write("info", f"Partitioning {nelv} elements into {nparts} parts ({backend})")
        if backend == "spectral":
            part = spectral_partition(self.adjacency, nelv, nparts, log=self.log)
        elif backend == "metis":
            part = metis_partition(self.adjacency, nelv, nparts, log=self.log)
        else:
            part = geometric_partition(self.nmsh.centroids(), nelv, nparts)

        sizes = np.bincount(part, minlength=nparts)
        want = neko_linear_sizes(nelv, nparts)
        if not np.array_equal(sizes, want):
            raise RuntimeError(
                f"Internal error: block sizes {sizes} do not match Neko's linear "
                f"distribution {want}"
            )
        self.log.write(
            "info", f"Part sizes: min {sizes.min()} / max {sizes.max()} (exact linear blocks)"
        )
        if self.adjacency is not None and compute_stats:
            cut, total = weighted_cut(self.adjacency, part)
            self.log.write(
                "info",
                f"Edge cut: {cut:.0f} / {total:.0f} shared-vertex links cut "
                f"({100.0 * cut / max(total, 1.0):7.3f}%)",
            )
        self.log.toc()
        self.part = part
        return part

    def reordered_mesh(self):
        """
        The mesh reordered into contiguous per-partition blocks.

        Returns
        -------
        NmshMesh
            The reordered mesh, ready to be written with
            :meth:`pysemtools.datatypes.nmsh.NmshMesh.write`.
        """
        if self.part is None:
            raise RuntimeError("Call partition() before reordered_mesh()")
        self.log.write("info", "Renumbering elements into partition blocks")
        return reorder_mesh(self.nmsh, self.part, log=self.log)
