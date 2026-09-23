import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Initialize MPI
from mpi4py import MPI
comm = MPI.COMM_WORLD

# Import general modules
import numpy as np
import pytest

# Import relevant modules
from pysemtools.nmsh import (
    NmshMesh,
    NmshFormatError,
    NmshChecker,
    NmshPartitioner,
    generate_box,
    re2_to_nmsh,
    neko_linear_sizes,
    face_multiplicity,
    count_edges,
    skin,
)
from pysemtools.io.nmsh import VERTEX_IJK, EL_DT, ZONE_DT
from pysemtools.io.re2 import RE2_TO_NEKO_FACET
from pysemtools.datatypes.corner_mesh_geometry import gll_nodes, gll_coordinates, min_jacobian
from pysemtools.datatypes import Coef
from pysemtools.io.ppymech.neksuite import preadnek
from pysemtools.cli.nmsh import main as nmsh_cli

#==============================================================================

BOUNDS = (0.0, 1.0, 0.0, 2.0, 0.0, 3.0)
NEL = (4, 3, 3)  # at least 3 elements per direction so periodic faces stay distinct


def expected_sizes(nel, periodic):
    """Analytic face, edge and point counts of a box after the periodic merge."""
    nx, ny, nz = nel
    px, py, pz = periodic
    ex, ey, ez = nx if px else nx + 1, ny if py else ny + 1, nz if pz else nz + 1
    faces = ex * ny * nz + nx * ey * nz + nx * ny * ez
    edges = nx * ey * ez + ex * ny * ez + ex * ey * nz
    points = ex * ey * ez
    return faces, edges, points


def write_re2(fname, bounds, nel):
    """
    Write a NEKTON .re2 (#v002) of a box with wall BCs on all faces of the
    first element and periodic BCs between the x-min and x-max faces.
    """
    x0, x1, y0, y1, z0, z1 = bounds
    nx, ny, nz = nel
    nelv = nx * ny * nz
    gx, gy, gz = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1), np.linspace(z0, z1, nz + 1)
    hdr = f"#v002{nelv:9d}{3:3d}{nelv:9d} hdr".ljust(80).encode("ascii")
    el_dt = np.dtype([("rg", "<f8"), ("x", "<f8", (8,)), ("y", "<f8", (8,)), ("z", "<f8", (8,))])
    bc_dt = np.dtype([("e", "<f8"), ("f", "<f8"), ("d", "<f8", (5,)), ("t", "S8")])
    elems = np.zeros(nelv, dtype=el_dt)
    for e in range(nelv):
        ez, ey, ex = e // (nx * ny), (e // nx) % ny, e % nx
        for sl in range(8):
            elems["x"][e, sl] = gx[ex + VERTEX_IJK[sl, 0]]
            elems["y"][e, sl] = gy[ey + VERTEX_IJK[sl, 1]]
            elems["z"][e, sl] = gz[ez + VERTEX_IJK[sl, 2]]
    bcs = []
    # re2 face numbering: RE2_TO_NEKO_FACET maps re2 face k+1 -> neko facet.
    neko_to_re2 = {int(RE2_TO_NEKO_FACET[k]): k + 1 for k in range(6)}
    for e in range(nelv):
        ez, ey, ex = e // (nx * ny), (e // nx) % ny, e % nx
        if ex == 0:
            partner = 1 + (nx - 1) + ey * nx + ez * nx * ny
            bcs.append((e + 1, neko_to_re2[1], (partner, neko_to_re2[2], 0, 0, 0), b"P"))
        if ex == nx - 1:
            partner = 1 + 0 + ey * nx + ez * nx * ny
            bcs.append((e + 1, neko_to_re2[2], (partner, neko_to_re2[1], 0, 0, 0), b"P"))
        if ey == 0:
            bcs.append((e + 1, neko_to_re2[3], (0, 0, 0, 0, 0), b"W"))
        if ey == ny - 1:
            bcs.append((e + 1, neko_to_re2[4], (0, 0, 0, 0, 0), b"v"))
        if ez == 0:
            bcs.append((e + 1, neko_to_re2[5], (0, 0, 0, 0, 7), b"MSH"))
        if ez == nz - 1:
            bcs.append((e + 1, neko_to_re2[6], (0, 0, 0, 0, 0), b"O"))
    bc_arr = np.array(bcs, dtype=bc_dt)
    with open(fname, "wb") as f:
        f.write(hdr)
        np.float32(6.54321).tofile(f)
        elems.tofile(f)
        np.array([0.0], dtype="<f8").tofile(f)  # no curves
        np.array([float(bc_arr.size)], dtype="<f8").tofile(f)
        bc_arr.tofile(f)
    return nelv, bc_arr.size


#==============================================================================

@pytest.mark.parametrize("periodic", [(False, False, False), (True, False, False), (True, False, True)])
def test_genbox_and_check(tmp_path, periodic):

    fname = str(tmp_path / "box.nmsh")
    nel_total, nzones = generate_box(fname, BOUNDS, NEL, periodic=periodic, comm=comm)
    assert nel_total == np.prod(NEL)

    nmsh = NmshMesh.from_file(fname, comm=comm)
    assert nmsh.nelv == nel_total
    assert nmsh.zones.shape[0] == nzones

    report = NmshChecker(comm, nmsh).check(jacobian=True)
    faces, edges, points = expected_sizes(NEL, periodic)

    assert report.passed
    assert report.nfaces == faces
    assert report.nedges == edges
    assert report.nunlabelled == 0
    # Neko reports the raw point count, before the merge
    assert report.npoints == np.prod(np.array(NEL) + 1)
    # uniform elements mapped from [-1, 1]^3
    hx, hy, hz = [(BOUNDS[2 * d + 1] - BOUNDS[2 * d]) / NEL[d] for d in range(3)]
    assert np.isclose(report.min_jacobian, hx * hy * hz / 8.0)
    lo, hi = report.bounding_box
    assert np.allclose(lo, BOUNDS[0::2]) and np.allclose(hi, BOUNDS[1::2])

    # Skin with raw ids includes the periodic faces
    epos, facet = skin(nmsh.vertex_ids)
    assert epos.size == 2 * (NEL[1] * NEL[2] + NEL[0] * NEL[2] + NEL[0] * NEL[1])


def test_write_read_roundtrip(tmp_path):

    fname = str(tmp_path / "box.nmsh")
    copy = str(tmp_path / "copy.nmsh")
    generate_box(fname, BOUNDS, NEL, periodic=(True, True, False), comm=comm)
    nmsh = NmshMesh.from_file(fname, comm=comm)
    nmsh.write(copy, comm=comm)

    with open(fname, "rb") as f1, open(copy, "rb") as f2:
        assert f1.read() == f2.read()


def test_validation_errors(tmp_path):

    fname = str(tmp_path / "box.nmsh")
    generate_box(fname, BOUNDS, NEL, comm=comm)
    nmsh = NmshMesh.from_file(fname, comm=comm)

    bad = NmshMesh(nmsh.elems, nmsh.zones.copy(), nmsh.curves)
    bad.zones["e"][0] = nmsh.nelv + 1
    with pytest.raises(NmshFormatError):
        bad.validate()

    bad = NmshMesh(nmsh.elems.copy(), nmsh.zones, nmsh.curves)
    bad.elems["id"][0] = bad.elems["id"][1]
    with pytest.raises(NmshFormatError):
        bad.element_positions()

    # Truncated file
    truncated = str(tmp_path / "trunc.nmsh")
    with open(fname, "rb") as f:
        data = f.read()
    with open(truncated, "wb") as f:
        f.write(data[: len(data) // 2])
    with pytest.raises(NmshFormatError):
        NmshMesh.from_file(truncated, comm=comm)


@pytest.mark.parametrize("backend", ["spectral", "geometric", "metis"])
@pytest.mark.parametrize("nparts", [1, 5, 8])
def test_partition(tmp_path, backend, nparts):

    if backend == "metis":
        pytest.importorskip("pymetis")

    fname = str(tmp_path / "box.nmsh")
    out = str(tmp_path / "box_part.nmsh")
    generate_box(fname, BOUNDS, NEL, periodic=(True, False, False), comm=comm)
    nmsh = NmshMesh.from_file(fname, comm=comm)

    partitioner = NmshPartitioner(comm, nmsh)
    part = partitioner.partition(nparts, backend=backend)
    assert np.array_equal(np.bincount(part, minlength=nparts), neko_linear_sizes(nmsh.nelv, nparts))

    partitioner.reordered_mesh().write(out, comm=comm)
    reordered = NmshMesh.from_file(out, comm=comm)

    # Ids are renumbered 1..nelv and the linear read reproduces the partition
    assert np.array_equal(reordered.element_ids, np.arange(1, nmsh.nelv + 1))
    sizes = neko_linear_sizes(nmsh.nelv, nparts)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    order = np.argsort(part, kind="stable")
    for r in range(nparts):
        block = reordered.corner_coordinates[offsets[r] : offsets[r + 1]]
        original = nmsh.corner_coordinates[order[offsets[r] : offsets[r + 1]]]
        assert np.array_equal(block, original)

    # Topology and zones are preserved
    before = NmshChecker(comm, nmsh).check()
    after = NmshChecker(comm, reordered).check()
    assert after.passed
    assert after.nfaces == before.nfaces and after.nedges == before.nedges
    assert after.nperiodic == before.nperiodic
    assert np.array_equal(after.labelled_counts, before.labelled_counts)


def test_re2_conversion(tmp_path):

    re2 = str(tmp_path / "box.re2")
    out = str(tmp_path / "box.nmsh")
    nelv, nbc = write_re2(re2, BOUNDS, NEL)

    nmsh = re2_to_nmsh(re2, out, comm=comm)
    assert os.path.isfile(out)
    assert nmsh.nelv == nelv
    assert nmsh.periodic_zones.shape[0] == 2 * NEL[1] * NEL[2]
    # user label 7 from MSH, then named labels W, v, O in order of appearance
    labels = np.unique(nmsh.labelled_zones["p_f"])
    assert set(labels.tolist()) == {7, 8, 9, 10}

    report = NmshChecker(comm, nmsh).check(jacobian=True)
    faces, edges, points = expected_sizes(NEL, (True, False, False))
    assert report.passed
    assert report.nfaces == faces
    assert report.nedges == edges
    assert report.npoints == np.prod(np.array(NEL) + 1)

    # Same topology as the equivalent generated box
    box = str(tmp_path / "gen.nmsh")
    generate_box(box, BOUNDS, NEL, periodic=(True, False, False), comm=comm)
    gen = NmshChecker(comm, NmshMesh.from_file(box, comm=comm)).check()
    assert gen.nfaces == report.nfaces and gen.nedges == report.nedges


def test_geometry_and_sem_mesh(tmp_path):

    assert np.allclose(gll_nodes(3), [-1.0, 0.0, 1.0])
    assert gll_nodes(6).shape == (6,)

    fname = str(tmp_path / "box.nmsh")
    generate_box(fname, BOUNDS, NEL, comm=comm)
    nmsh = NmshMesh.from_file(fname, comm=comm)

    # Corners are reproduced exactly at the end GLL points
    lx = 5
    xyz = gll_coordinates(nmsh.corner_coordinates, lx)
    ends = slice(None, None, lx - 1)
    corners = xyz.reshape(nmsh.nelv, lx, lx, lx, 3)[:, ends, ends, ends, :].reshape(nmsh.nelv, 8, 3)
    # (k, j, i) = (0,0,0),(0,0,1),(0,1,0),(0,1,1),... -> vertex slots via VERTEX_IJK
    for sl in range(8):
        i, j, k = VERTEX_IJK[sl]
        assert np.allclose(corners[:, k * 4 + j * 2 + i], nmsh.corner_coordinates[:, sl])

    # Inverted element has a negative Jacobian
    flipped = nmsh.corner_coordinates.copy()
    flipped[0, :, 0] = BOUNDS[0] + BOUNDS[1] - flipped[0, :, 0]  # mirror x -> inverted
    assert min_jacobian(flipped)[0] < 0 and (min_jacobian(nmsh.corner_coordinates) > 0).all()

    # Bridge to the GLL mesh and integrate the volume with Coef
    msh = nmsh.to_sem_mesh(comm, lx=4)
    assert msh.x.shape == (nmsh.nelv, 4, 4, 4)
    assert np.array_equal(msh.elmap, nmsh.element_ids)
    coef = Coef(msh, comm)
    volume = (BOUNDS[1] - BOUNDS[0]) * (BOUNDS[3] - BOUNDS[2]) * (BOUNDS[5] - BOUNDS[4])
    assert np.isclose(coef.B.sum(), volume)


def test_zone_indices_field(tmp_path):

    fname = str(tmp_path / "box.nmsh")
    generate_box(fname, BOUNDS, NEL, periodic=(True, False, False), comm=comm)
    nmsh = NmshMesh.from_file(fname, comm=comm)
    checker = NmshChecker(comm, nmsh)
    checker.check()
    fld_name = str(tmp_path / "zones0.f00000")
    checker.write_zone_indices(fld_name, lx=3)
    assert os.path.isfile(fld_name)
    assert os.path.isfile(str(tmp_path / "zones.nek5000"))

    data = preadnek(fld_name, comm)
    assert data.nel == nmsh.nelv
    scal = np.array([data.elem[e].scal[0] for e in range(data.nel)])
    # labels on the non-periodic faces are 3..6, periodic faces and interior are 0
    assert set(np.unique(scal).astype(int).tolist()) == {0, 3, 4, 5, 6}
    # scal is (lz, ly, lx): the centre of the y-min face of the first element
    # carries label 3, the centre of its z-min face label 5, its centre 0
    assert scal[0][1, 0, 1] == 3
    assert scal[0][0, 1, 1] == 5
    assert scal[0][1, 1, 1] == 0


def test_cli(tmp_path):

    box = str(tmp_path / "cli_box.nmsh")
    genbox_args = ["genbox", "0", "1", "0", "1", "0", "1", "3", "3", "3", ".true.", ".false.", ".false."]
    assert nmsh_cli(genbox_args + ["-o", box]) == 0
    assert nmsh_cli(["check", box, "--jacobian"]) == 0
    assert nmsh_cli(["partition", box, "4", "--backend", "geometric", "--no-stats"]) == 0
    assert os.path.isfile(str(tmp_path / "cli_box_4.nmsh"))
    assert nmsh_cli(["check", str(tmp_path / "cli_box_4.nmsh")]) == 0

    re2 = str(tmp_path / "cli.re2")
    write_re2(re2, BOUNDS, NEL)
    assert nmsh_cli(["rea2nbin", re2]) == 0
    assert os.path.isfile(str(tmp_path / "cli.nmsh"))

    # Nonexistent input is an error, not a traceback
    assert nmsh_cli(["check", str(tmp_path / "missing.nmsh")]) == 1


def test_re2_conversion_matches_neko(tmp_path):

    # hemi.nmsh was written by Neko's Fortran rea2nbin from hemi.re2. The two files must agree
    # byte for byte except in the partner element and point ids of labelled zones, which Neko
    # leaves uninitialised and this converter writes as zeros.
    out = str(tmp_path / "hemi.nmsh")
    re2_to_nmsh("examples/data/hemi.re2", out, comm=comm)

    with open(out, "rb") as f1, open("examples/data/hemi.nmsh", "rb") as f2:
        mine, neko = f1.read(), f2.read()
    assert len(mine) == len(neko)

    nelv = int(np.frombuffer(mine[:4], "<i4")[0])
    off = 8 + nelv * EL_DT.itemsize
    assert mine[: off + 4] == neko[: off + 4]  # header and element section
    nzones = int(np.frombuffer(mine[off : off + 4], "<i4")[0])
    z_mine = np.frombuffer(mine[off + 4 : off + 4 + nzones * ZONE_DT.itemsize], ZONE_DT)
    z_neko = np.frombuffer(neko[off + 4 : off + 4 + nzones * ZONE_DT.itemsize], ZONE_DT)
    for key in ("e", "f", "p_f", "t"):
        assert np.array_equal(z_mine[key], z_neko[key])
    assert mine[off + 4 + nzones * ZONE_DT.itemsize :] == neko[off + 4 + nzones * ZONE_DT.itemsize :]

    report = NmshChecker(comm, NmshMesh.from_file(out, comm)).check(jacobian=True)
    assert report.passed
    assert report.nelv == 2042 and int(report.labelled_counts.sum()) == 1232
