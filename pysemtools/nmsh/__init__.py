"""
Tools for Neko ``.nmsh`` mesh files.

This subpackage checks, partitions, generates and converts the topological
mesh files used by Neko, without needing a Neko build. The file layer lives
in :mod:`pysemtools.io.nmsh` and :mod:`pysemtools.io.re2`, and the in-memory
mesh is :class:`pysemtools.datatypes.nmsh.NmshMesh`, both re-exported here for
convenience. A command line interface to the most common tasks is available
as ``pysemtools_nmsh``.
"""

from ..datatypes.nmsh import NmshMesh
from ..io.nmsh import NmshFormatError
from .topology import (
    deduplicate_points,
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
from .partition import NmshPartitioner, neko_linear_sizes
from .box import generate_box
from .convert import re2_to_nmsh

__all__ = [
    "NmshMesh",
    "NmshFormatError",
    "deduplicate_points",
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
    "neko_linear_sizes",
    "generate_box",
    "re2_to_nmsh",
]
