"""
Tools for Neko ``.nmsh`` mesh files.

This subpackage checks, partitions and generates the topological mesh files
used by Neko, without needing a Neko build. Conversion from other formats,
such as NEKTON ``.re2``, is done by :mod:`pysemtools.convert`. The file layer lives
in :mod:`pysemtools.io.nmsh` and :mod:`pysemtools.io.re2`, and the in-memory
mesh is :class:`pysemtools.datatypes.nmsh.NmshMesh`, both re-exported here for
convenience. A command line interface to the most common tasks is available
as ``pysemtools_nmsh``.
"""

from ..datatypes.nmsh import NmshMesh
from ..io.nmsh import NmshFormatError
from .topology import (
    periodic_min_merge,
    periodic_replace_merge,
    compress_ids,
    face_multiplicity,
    count_edges,
    skin,
    dual_graph,
)
from ..datatypes.corner_mesh_geometry import gll_coordinates, min_jacobian, to_sem_mesh
from .checker import NmshChecker, MeshCheckReport
from .partition import NmshPartitioner
from .box import generate_box

__all__ = [
    "NmshMesh",
    "NmshFormatError",
    "periodic_min_merge",
    "periodic_replace_merge",
    "compress_ids",
    "face_multiplicity",
    "count_edges",
    "skin",
    "dual_graph",
    "gll_coordinates",
    "min_jacobian",
    "to_sem_mesh",
    "NmshChecker",
    "MeshCheckReport",
    "NmshPartitioner",
    "generate_box",
]
