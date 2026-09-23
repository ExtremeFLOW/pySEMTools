"""
Generation of box meshes in the ``.nmsh`` format.

This reproduces Neko's ``genmeshbox`` tool byte for byte: same element and
point numbering, same zone marking order and same handling of periodic
directions. The output is streamed in chunks, so the memory footprint is
independent of the number of elements.
"""

import numpy as np
from mpi4py import MPI

from ..monitoring.logger import Logger
from ..io.nmsh import (
    EL_DT,
    ZONE_DT,
    VERTEX_IJK,
    FACE_VERTICES,
    ZONE_PERIODIC,
    ZONE_LABELLED,
)

__all__ = ["generate_box", "box_grid_lines", "read_distribution_file"]

#: Neko facet number (1-based) of the facet opposite to each facet.
OPPOSITE_FACET = np.array([2, 1, 4, 3, 6, 5], dtype=np.int64)


def read_distribution_file(path, n):
    """
    Read ``n + 1`` grid-line coordinates from a box generator distribution file.

    This follows Neko's ``csv_file_read_vector``: if the file has more than
    one line the first is treated as a header and skipped, and commas, spaces
    and newlines all act as separators.

    Parameters
    ----------
    path : str
        Path of the file.
    n : int
        Number of elements along the direction.

    Returns
    -------
    ndarray
        The ``n + 1`` coordinates as float64.
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    body = lines[1:] if len(lines) > 1 else lines
    toks = " ".join(body).replace(",", " ").split()
    if len(toks) < n + 1:
        raise ValueError(
            f"Expected {n + 1} grid values in {path} (Neko treats the first line "
            "as a header when the file has more than one line)"
        )
    try:
        return np.array([float(t) for t in toks[: n + 1]], dtype=np.float64)
    except ValueError as ex:
        raise ValueError(f"Cannot parse grid values in {path}") from ex


def box_grid_lines(n, a0, a1, distribution="uniform", direct=False):
    """
    Grid-line coordinates along one direction of the box.

    Parameters
    ----------
    n : int
        Number of elements along the direction.
    a0, a1 : float
        Extent of the box along the direction.
    distribution : str, optional
        ``"uniform"`` or the path of a distribution file with ``n + 1``
        coordinates, see :func:`read_distribution_file`.
    direct : bool, optional
        If False (default), reproduce the current ``genmeshbox``: element
        lengths first, then a cumulative sum. If True, use the closed form or
        the verbatim file values, which is the pre-2024 behaviour.

    Returns
    -------
    ndarray
        The ``n + 1`` coordinates.
    """
    from_file = None
    if distribution != "uniform":
        from_file = read_distribution_file(distribution, n)
    if direct:
        if from_file is None:
            k = np.arange(n + 1, dtype=np.float64)
            return a0 + ((a1 - a0) / float(n)) * k
        return from_file
    lengths = np.full(n, (a1 - a0) / float(n)) if from_file is None else np.diff(from_file)
    return np.cumsum(np.concatenate(([a0], lengths)))


def generate_box(
    fname,
    bounds,
    nel,
    periodic=(False, False, False),
    distributions=("uniform", "uniform", "uniform"),
    direct=False,
    chunk=1 << 20,
    comm=None,
):
    """
    Generate a box mesh and write it as ``.nmsh``.

    Non-periodic box faces are labelled 1 to 6 in the order x-min, x-max,
    y-min, y-max, z-min, z-max. Periodic directions get periodic zone records
    with the merged point ids instead.

    Parameters
    ----------
    fname : str
        Output file name.
    bounds : sequence of float
        ``(x0, x1, y0, y1, z0, z1)``.
    nel : sequence of int
        Number of elements ``(nelx, nely, nelz)``.
    periodic : sequence of bool, optional
        Periodicity in x, y and z. Default is no periodicity.
    distributions : sequence of str, optional
        Per direction ``"uniform"`` or the path of a distribution file.
    direct : bool, optional
        Use the closed form grid lines, see :func:`box_grid_lines`.
    chunk : int, optional
        Number of elements written per chunk. Default is 2**20.
    comm : MPI.Comm, optional
        Communicator used for logging. Default is ``MPI.COMM_WORLD``.

    Returns
    -------
    nel_total : int
        Number of elements written.
    nzones : int
        Number of zone records written.

    Examples
    --------
    >>> from pysemtools.nmsh import generate_box
    >>> generate_box("box.nmsh", (0, 1, 0, 1, 0, 1), (8, 8, 8), periodic=(True, False, False))
    """
    if comm is None:
        comm = MPI.COMM_WORLD
    log = Logger(comm=comm, module_name="generate_box")

    x0, x1, y0, y1, z0, z1 = (float(v) for v in bounds)
    nx, ny, nz = (int(v) for v in nel)
    px, py, pz = (bool(v) for v in periodic)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"nelx/nely/nelz must all be >= 1 (got {nx} {ny} {nz})")
    nel_total = nx * ny * nz
    npts = (nx + 1) * (ny + 1) * (nz + 1)
    if nel_total > np.iinfo(np.int32).max or npts > np.iinfo(np.int32).max:
        raise ValueError("Mesh too large: element/point counts must fit 32-bit .nmsh ids")

    log.tic()
    log.write("info", f"Generating a {nx}x{ny}x{nz} box with {nel_total} elements")
    gx = box_grid_lines(nx, x0, x1, distributions[0], direct)
    gy = box_grid_lines(ny, y0, y1, distributions[1], direct)
    gz = box_grid_lines(nz, z0, z1, distributions[2], direct)

    def pt_id(a, b, c):
        """Raw lexicographic 1-based point id of grid node (a, b, c)."""
        return (1 + a + b * (nx + 1) + c * (nx + 1) * (ny + 1)).astype(np.int32)

    def merged_id(a, b, c):
        """Periodic-merged id: the high boundary of a periodic direction wraps to 0."""
        a = np.where(a == nx, 0, a) if px else a
        b = np.where(b == ny, 0, b) if py else b
        c = np.where(c == nz, 0, c) if pz else c
        return pt_id(a, b, c)

    def el_id(ex, ey, ez):
        return (1 + ex + ey * nx + ez * nx * ny).astype(np.int32)

    def face_elems(face):
        """(ex, ey, ez) of the elements on box face 1..6, in genmeshbox marking order."""
        if face <= 2:
            a = np.repeat(np.arange(ny), nz)
            b = np.tile(np.arange(nz), ny)
            ex = np.full(a.size, 0 if face == 1 else nx - 1)
            return ex, a, b
        if face <= 4:
            a = np.repeat(np.arange(nx), nz)
            b = np.tile(np.arange(nz), nx)
            ey = np.full(a.size, 0 if face == 3 else ny - 1)
            return a, ey, b
        a = np.repeat(np.arange(nx), ny)
        b = np.tile(np.arange(ny), nx)
        ez = np.full(a.size, 0 if face == 5 else nz - 1)
        return a, b, ez

    def periodic_records(face):
        ex, ey, ez = face_elems(face)
        p_ex, p_ey, p_ez = ex.copy(), ey.copy(), ez.copy()
        if face <= 2:
            p_ex[:] = nx - 1 if face == 1 else 0
        elif face <= 4:
            p_ey[:] = ny - 1 if face == 3 else 0
        else:
            p_ez[:] = nz - 1 if face == 5 else 0
        z = np.zeros(ex.size, dtype=ZONE_DT)
        z["e"] = el_id(ex, ey, ez)
        z["f"] = face
        z["p_e"] = el_id(p_ex, p_ey, p_ez)
        z["p_f"] = OPPOSITE_FACET[face - 1]
        for k in range(4):
            sl = FACE_VERTICES[face - 1, k]
            z["g"][:, k] = merged_id(
                ex + VERTEX_IJK[sl, 0], ey + VERTEX_IJK[sl, 1], ez + VERTEX_IJK[sl, 2]
            )
        z["t"] = ZONE_PERIODIC
        return z

    def labelled_records(face):
        ex, ey, ez = face_elems(face)
        z = np.zeros(ex.size, dtype=ZONE_DT)
        z["e"] = el_id(ex, ey, ez)
        z["f"] = face
        z["p_f"] = face  # the label; p_e and the point ids stay 0
        z["t"] = ZONE_LABELLED
        return z

    zparts = []
    for d, flag in ((0, px), (1, py), (2, pz)):
        if flag:
            zparts.append(periodic_records(2 * d + 1))
            zparts.append(periodic_records(2 * d + 2))
    for lbl in range(1, 7):
        if not (px, py, pz)[(lbl - 1) // 2]:
            zparts.append(labelled_records(lbl))
    nzones = sum(z.shape[0] for z in zparts)

    log.write("info", f"Writing elements to {fname}")
    if comm.Get_rank() == 0:
        _write_box(fname, nel_total, nx, ny, nz, gx, gy, gz, pt_id, zparts, chunk, log)
    comm.Barrier()

    nper = sum(z.shape[0] for z in zparts if z["t"][0] == ZONE_PERIODIC)
    log.write(
        "info", f"Wrote {nper} periodic and {nzones - nper} labelled zone facets to {fname}"
    )
    log.toc()
    return nel_total, nzones


def _write_box(fname, nel_total, nx, ny, nz, gx, gy, gz, pt_id, zparts, chunk, log):
    """Stream the element records and the zone records of the box to disk."""
    nzones = sum(z.shape[0] for z in zparts)
    with open(fname, "wb") as f:
        np.array([nel_total, 3], dtype="<i4").tofile(f)
        for s in range(0, nel_total, chunk):
            idx = np.arange(s, min(s + chunk, nel_total), dtype=np.int64)
            ez, ey, ex = idx // (nx * ny), (idx // nx) % ny, idx % nx
            rec = np.empty(idx.size, dtype=EL_DT)
            rec["id"] = (idx + 1).astype(np.int32)
            for sl in range(8):
                a = ex + VERTEX_IJK[sl, 0]
                b = ey + VERTEX_IJK[sl, 1]
                c = ez + VERTEX_IJK[sl, 2]
                rec["v"]["idx"][:, sl] = pt_id(a, b, c)
                rec["v"]["xyz"][:, sl, 0] = gx[a]
                rec["v"]["xyz"][:, sl, 1] = gy[b]
                rec["v"]["xyz"][:, sl, 2] = gz[c]
            rec.tofile(f)

        log.write("info", "Writing zones")
        np.array([nzones], dtype="<i4").tofile(f)
        for z in zparts:
            z.tofile(f)
        np.array([0], dtype="<i4").tofile(f)  # no curved elements
