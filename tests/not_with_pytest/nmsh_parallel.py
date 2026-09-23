"""
Parallel checks of the nmsh subpackage. Run with several ranks, e.g.

    mpirun -n 5 python nmsh_parallel.py

The distributed reader is compared against a serial read, the collective
writer against the original file, and the checker, partitioner and the
bridge to the GLL mesh are run on distributed input.
"""
import os
import tempfile

# Initialize MPI
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

# Import general modules
import numpy as np

# Import relevant modules
from pysemtools.nmsh import NmshMesh, NmshChecker, NmshPartitioner, generate_box
from pysemtools.io.nmsh import read_nmsh
from pysemtools.datatypes import Coef

workdir = comm.bcast(tempfile.mkdtemp(prefix="nmsh_parallel_") if rank == 0 else None, root=0)
fname = os.path.join(workdir, "box.nmsh")
generate_box(fname, (0, 1, 0, 2, 0, 3), (4, 3, 3), periodic=(True, False, True), comm=comm)

checks = []
dist = NmshMesh.from_file(fname, comm)
data = read_nmsh(fname)
serial = NmshMesh(data.elems, data.zones, data.curves)

checks.append(("global element count", dist.glb_nelv == serial.nelv == comm.allreduce(dist.nelv)))
local = serial.elems[dist.offset_el : dist.offset_el + dist.nelv]
checks.append(("local block matches file", np.array_equal(dist.elems, local)))
owned = (dist.zones["e"] - 1 >= dist.offset_el) & (dist.zones["e"] - 1 < dist.offset_el + dist.nelv)
checks.append(("zones live on the owner of their element", owned.all()))
checks.append(("global zone count", comm.allreduce(dist.zones.shape[0]) == serial.zones.shape[0]))

gathered = dist.gather()
checks.append(
    (
        "gather reproduces the serial read",
        np.array_equal(gathered.elems, serial.elems)
        and np.array_equal(gathered.zones, serial.zones)
        and np.array_equal(gathered.curves, serial.curves),
    )
)

dist_out = os.path.join(workdir, "box_dist.nmsh")
dist.write(dist_out, inputs=(fname,))
back = read_nmsh(dist_out)
as_set = lambda z: np.sort(z.view("V36").ravel())
checks.append(("collective write: elements", np.array_equal(back.elems, serial.elems)))
checks.append(("collective write: zones", np.array_equal(as_set(back.zones), as_set(serial.zones))))

gather_out = os.path.join(workdir, "box_gather.nmsh")
gathered.write(gather_out, comm=comm)
with open(gather_out, "rb") as f1, open(fname, "rb") as f2:
    checks.append(("gather + write is byte identical", f1.read() == f2.read()))

dist.validate()
bad = NmshMesh(dist.elems.copy(), dist.zones, dist.curves, comm=comm)
if rank == 0:
    bad.elems["id"][0] = 2 if bad.elems["id"][0] != 2 else 1
raised = False
try:
    bad.validate()
except ValueError:
    raised = True
checks.append(("distributed id permutation check", raised))

r_dist = NmshChecker(comm, dist).check(jacobian=True)
r_serial = NmshChecker(comm, serial).check(jacobian=True)
same = (r_dist.nfaces, r_dist.nedges, r_dist.npoints, r_dist.nperiodic, r_dist.min_jacobian) == (
    r_serial.nfaces, r_serial.nedges, r_serial.npoints, r_serial.nperiodic, r_serial.min_jacobian
)
checks.append(("checker on distributed input", same))

p_dist = NmshPartitioner(comm, dist)
p_dist.partition(5)
p_dist.reordered_mesh().write(os.path.join(workdir, "box_5.nmsh"), comm=comm)
p_serial = NmshPartitioner(comm, serial)
p_serial.partition(5)
checks.append(("partitioner on distributed input", np.array_equal(p_dist.part, p_serial.part)))

msh = dist.to_sem_mesh(lx=4)
coef = Coef(msh, comm)
volume = comm.allreduce(float(coef.B.sum()))
checks.append(("distributed GLL mesh volume", np.isclose(volume, 6.0) and comm.allreduce(msh.nelv) == 36))

NmshChecker(comm, dist).write_zone_indices(os.path.join(workdir, "zones0.f00000"))
checks.append(("zone field written in parallel", os.path.isfile(os.path.join(workdir, "zones0.f00000"))))

lo, hi = dist.bounding_box()
checks.append(("distributed bounding box", np.allclose(lo, [0, 0, 0]) and np.allclose(hi, [1, 2, 3])))

all_ok = comm.allreduce(int(all(v for _, v in checks)), op=MPI.MIN)
if rank == 0:
    for name, ok in checks:
        print(f"{'OK  ' if ok else 'FAIL'} {name}")
    print(f"{size} ranks: {'all checks passed' if all_ok else 'FAILURES'}")
failed = [name for name, ok in checks if not ok]
if failed:
    print(f"rank {rank} failed: {failed}")
