"""
Validation and diagnostics of ``.nmsh`` meshes.

The :class:`NmshChecker` reproduces the report of Neko's ``mesh_checker``
tool: mesh sizes after the periodic merge, zone statistics, unlabelled
external faces and, optionally, a Jacobian check of the straight-sided
geometry. It can also write the boundary labels as a field file for
visualisation, using the regular field writer of the package.
"""

import os

import numpy as np
from mpi4py import MPI

from ..datatypes.field import FieldRegistry
from ..io.ppymech.neksuite import pynekwrite
from ..monitoring.logger import Logger
from ..datatypes.nmsh import NmshMesh
from ..io.nmsh import MAX_ZONE_LABELS
from ..io.utils import linear_distribution
from .topology import periodic_replace_merge, face_multiplicity, count_edges
from ..datatypes.corner_mesh_geometry import min_jacobian, facet_gll_mask

__all__ = ["NmshChecker", "MeshCheckReport"]


class MeshCheckReport:
    """
    Result of :meth:`NmshChecker.check`.

    Attributes
    ----------
    nelv : int
        Number of elements.
    npoints : int
        Number of points, taken as the largest point id.
    nfaces : int
        Number of unique faces after the periodic merge.
    nedges : int
        Number of unique edges after the periodic merge.
    bounding_box : tuple of ndarray
        ``(lo, hi)`` corner coordinate extents.
    nperiodic : int
        Number of periodic facets.
    nlegacy : int
        Number of zone records of the legacy types 1 to 4.
    labelled_counts : ndarray
        Number of facets per label, index is the label (index 0 unused).
    nunlabelled : int
        Number of external faces without any zone record.
    min_jacobian : float or None
        Minimum Jacobian over the GLL points, None if not computed.
    nbad_jacobian : int
        Number of elements with a non-positive Jacobian.
    first_bad_jacobian : int
        1-based record position of the first such element, 0 if none.
    facet_labels : ndarray
        Label of each (element, facet), shape (nelv, 6), 0 if unlabelled.
    """

    def __init__(self):
        self.nelv = 0
        self.npoints = 0
        self.nfaces = 0
        self.nedges = 0
        self.bounding_box = (np.zeros(3), np.zeros(3))
        self.nperiodic = 0
        self.nlegacy = 0
        self.labelled_counts = np.zeros(MAX_ZONE_LABELS + 1, dtype=np.int64)
        self.nunlabelled = 0
        self.min_jacobian = None
        self.nbad_jacobian = 0
        self.first_bad_jacobian = 0
        self.facet_labels = None

    @property
    def passed(self):
        """True if the mesh has no unlabelled external faces and no bad Jacobians."""
        return self.nunlabelled == 0 and self.nbad_jacobian == 0

    def summary_lines(self):
        """
        The report as a list of text lines, mirroring Neko's ``mesh_checker``.

        Returns
        -------
        list of str
            The lines.
        """
        lo, hi = self.bounding_box
        lines = [
            "--------------Size-------------",
            f"Number of elements: {self.nelv}",
            f"Number of points:   {self.npoints}",
            f"Number of faces:    {self.nfaces}",
            f"Number of edges:    {self.nedges}",
            "Bounding box:",
            f"   x {lo[0]:14.6g} {hi[0]:14.6g}",
            f"   y {lo[1]:14.6g} {hi[1]:14.6g}",
            f"   z {lo[2]:14.6g} {hi[2]:14.6g}",
            "--------------Zones------------",
            f"Number of periodic faces: {self.nperiodic}",
        ]
        if self.nlegacy:
            lines.append(
                f"Legacy zone records (types 1-4): {self.nlegacy} (ignored by Neko's "
                "current reader; their facets are treated as documented boundaries here)"
            )
        lines.append("Labelled zones:")
        for i in range(1, MAX_ZONE_LABELS + 1):
            if self.labelled_counts[i] > 0:
                lines.append(f"   Zone {i:2d}: {self.labelled_counts[i]} faces")
        if self.min_jacobian is not None:
            lines.append("------------Jacobian----------")
            lines.append(f"Min Jacobian (straight-sided): {self.min_jacobian:14.6g}")
            if self.nbad_jacobian > 0:
                lines.append(
                    f"Found {self.nbad_jacobian} element(s) with a negative/zero Jacobian "
                    f"(first at record {self.first_bad_jacobian})"
                )
            else:
                lines.append("No negative/zero Jacobians")
        if self.nunlabelled > 0:
            lines.append(f"Found {self.nunlabelled} unlabelled external faces")
        return lines


class NmshChecker:
    """
    Validate a ``.nmsh`` mesh and report its sizes, zones and quality.

    The checks are global operations on the vertex ids, so a distributed
    mesh is gathered on every rank first.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator used for logging and for writing field files.
    nmsh : NmshMesh
        The mesh to check. It is validated on construction.

    Attributes
    ----------
    report : MeshCheckReport or None
        The result of the last :meth:`check` call.

    Examples
    --------
    >>> from pysemtools.nmsh import NmshMesh, NmshChecker
    >>> nmsh = NmshMesh.from_file("box.nmsh")
    >>> checker = NmshChecker(comm, nmsh)
    >>> report = checker.check(jacobian=True)
    >>> report.passed
    True
    """

    def __init__(self, comm, nmsh):
        self.log = Logger(comm=comm, module_name="NmshChecker")
        self.comm = comm
        if nmsh.is_distributed:
            self.log.write("debug", "Gathering the distributed mesh for the global checks")
            nmsh = nmsh.gather()
        self.nmsh = nmsh
        self.report = None
        nmsh.validate()
        self.pos_of_elid = nmsh.element_positions()

    def facet_types_and_labels(self):
        """
        Classify every (element, facet) of the mesh from the zone records.

        Returns
        -------
        ftype : ndarray
            Shape (nelv, 6), int8: 0 no zone, 1 labelled, 2 periodic, 3 legacy.
        flabel : ndarray
            Shape (nelv, 6), int8: the label of labelled facets, 0 otherwise.
        """
        nmsh = self.nmsh
        ftype = np.zeros((nmsh.nelv, 6), dtype=np.int8)
        flabel = np.zeros((nmsh.nelv, 6), dtype=np.int8)
        zleg = nmsh.legacy_zones
        if zleg.size:
            ftype[self.pos_of_elid[zleg["e"].astype(np.int64)], zleg["f"].astype(np.int64) - 1] = 3
        z5 = nmsh.periodic_zones
        if z5.size:
            ftype[self.pos_of_elid[z5["e"].astype(np.int64)], z5["f"].astype(np.int64) - 1] = 2
        z7 = nmsh.labelled_zones
        if z7.size:
            lbl = z7["p_f"].astype(np.int64)
            p = self.pos_of_elid[z7["e"].astype(np.int64)]
            f0 = z7["f"].astype(np.int64) - 1
            ftype[p, f0] = 1
            flabel[p, f0] = lbl.astype(np.int8)
        return ftype, flabel

    def check(self, jacobian=False, lx=3):
        """
        Run the checks and produce a report.

        Parameters
        ----------
        jacobian : bool, optional
            Also compute the minimum Jacobian of the straight-sided elements
            at the GLL points. Default is False.
        lx : int, optional
            Number of GLL points per direction for the Jacobian check.
            Default is 3.

        Returns
        -------
        MeshCheckReport
            The report, also stored in :attr:`report`.
        """
        nmsh = self.nmsh
        report = MeshCheckReport()
        report.nelv = nmsh.nelv

        self.log.tic()
        self.log.write("info", "Applying the periodic merge and counting faces and edges")
        vidx = nmsh.vertex_ids
        report.npoints = int(vidx.max())
        report.bounding_box = nmsh.bounding_box()

        ftype, flabel = self.facet_types_and_labels()
        report.facet_labels = flabel
        report.nperiodic = int(nmsh.periodic_zones.shape[0])
        report.nlegacy = int(nmsh.legacy_zones.shape[0])
        z7 = nmsh.labelled_zones
        if z7.size:
            report.labelled_counts = np.bincount(
                z7["p_f"].astype(np.int64), minlength=MAX_ZONE_LABELS + 1
            )

        merged = periodic_replace_merge(vidx, nmsh.zones, self.pos_of_elid)
        mult, report.nfaces = face_multiplicity(merged)
        report.nedges = count_edges(merged)
        report.nunlabelled = int(((mult == 1) & (ftype == 0)).sum())

        if jacobian:
            self.log.write("info", f"Checking the Jacobian at {lx}x{lx}x{lx} GLL points")
            jmin = min_jacobian(nmsh.corner_coordinates, n=lx)
            report.min_jacobian = float(jmin.min())
            bad = np.flatnonzero(jmin <= 0.0)
            report.nbad_jacobian = int(bad.size)
            report.first_bad_jacobian = int(bad[0]) + 1 if bad.size else 0

        for line in report.summary_lines():
            self.log.write("info", line)
        if report.nbad_jacobian > 0:
            self.log.write(
                "error", f"{report.nbad_jacobian} element(s) with a non-positive Jacobian"
            )
        if report.nunlabelled > 0:
            self.log.write("error", f"{report.nunlabelled} unlabelled external faces")
        self.log.toc()
        self.report = report
        return report

    def write_zone_indices(self, fname, lx=3):
        """
        Write the boundary labels as a scalar field for visualisation.

        The straight-sided geometry is evaluated at the GLL points and every
        point on a labelled facet gets the value of its label (the highest
        label wins where facets meet). The file is written with
        :func:`pysemtools.io.ppymech.neksuite.pynekwrite` together with a
        ``.nek5000`` index file.

        Parameters
        ----------
        fname : str
            Output file name in Nek5000 style, e.g. ``box_zones0.f00000``.
        lx : int, optional
            Number of GLL points per direction. Default is 3.

        Returns
        -------
        str
            The written file name.
        """
        if self.report is None or self.report.facet_labels is None:
            self.check()
        nmsh = self.nmsh
        self.log.write("info", f"Writing zone-index field to {fname}")

        # Order the elements by global id so that the file's linear element
        # numbering matches the mesh ids, then distribute over the ranks.
        order = np.argsort(nmsh.element_ids, kind="stable")
        sorted_mesh = NmshMesh(nmsh.elems[order], nmsh.zones, nmsh.curves).distribute(self.comm)
        msh = sorted_mesh.to_sem_mesh(lx=lx)
        nelv, offset_el = linear_distribution(nmsh.nelv, self.comm)
        flabel = self.report.facet_labels[order][offset_el : offset_el + nelv]

        mask = facet_gll_mask(lx)
        scal = np.zeros((nelv, lx**3), dtype=np.double)
        for f0 in range(6):
            v = flabel[:, f0].astype(np.double)[:, None]
            on = mask[f0][None, :] & (v > 0)
            np.maximum(scal, np.where(on, v, 0.0), out=scal)
        scal = scal.reshape(nelv, lx, lx, lx)

        fld = FieldRegistry(self.comm)
        fld.add_field(self.comm, field_name="zone_index", field=scal, dtype=np.double)
        pynekwrite(fname, self.comm, msh=msh, fld=fld, wdsz=4, write_mesh=True)

        if self.comm.Get_rank() == 0:
            base = os.path.basename(fname)
            prefix = base.split(".")[0][:-1] if "." in base else base
            index_name = os.path.join(os.path.dirname(fname), prefix + ".nek5000")
            with open(index_name, "w", encoding="utf-8") as f:
                f.write(f"filetemplate: {prefix}%01d.f%05d\n")
                f.write("firsttimestep: 0\n")
                f.write("numtimesteps: 1\n")
        return fname
