Neko mesh files (nmsh)
----------------------

PySEMTools works with the ``.nmsh`` mesh files read by Neko without needing a Neko build. The
code follows the layout of the rest of the package: the file layer is in ``pysemtools.io.nmsh``
(and ``pysemtools.io.re2`` for NEKTON meshes), the in-memory mesh is the ``NmshMesh`` data type in
``pysemtools.datatypes``, and the tools built on top of them live in ``pysemtools.nmsh``. Where :doc:`Mesh <msh>` holds the GLL coordinates of a mesh that has been
read from a field file, :class:`~pysemtools.datatypes.nmsh.NmshMesh` holds what the mesh file holds:
eight corner vertices per element with their global point ids, the boundary zones and the curved
edges. The two are bridged by :meth:`~pysemtools.datatypes.nmsh.NmshMesh.to_sem_mesh`, which
evaluates the straight-sided geometry at the GLL points.

The tools reproduce the output of Neko's own ``genmeshbox``, ``rea2nbin``, ``mesh_checker`` and
``prepart`` byte for byte where that is meaningful.

Parallelism
~~~~~~~~~~~

Reading and writing follow the same model as the field readers of the package. The elements of a
file are distributed linearly over the ranks of the communicator, exactly as Neko distributes them
when it reads the mesh, and every rank reads or writes its own contiguous block with collective
MPI-IO. Zone and curve records are handed to the rank that owns their element. A distributed
``NmshMesh`` therefore has a local ``nelv`` and a global ``glb_nelv``, like ``Mesh``, and
``to_sem_mesh`` gives a ``Mesh`` distributed the same way.

Some algorithms are global by nature: the face and edge counts of the checker and the graph
partitioners need the vertex ids of the whole mesh. ``NmshChecker`` and ``NmshPartitioner`` gather
a distributed mesh on every rank with :meth:`~pysemtools.datatypes.nmsh.NmshMesh.gather` before
running. A replicated mesh, one without a communicator, is what ``generate_box`` and
``re2_to_nmsh`` produce and what ``gather`` returns; writing it with a communicator lets rank 0
write the file while the other ranks wait.

Command line interface
~~~~~~~~~~~~~~~~~~~~~~

The most common tasks are available through the ``pysemtools_nmsh`` command, which dispatches to
one sub command per tool:

.. code-block:: bash

    pysemtools_nmsh check box.nmsh --jacobian --write-zone-indices
    pysemtools_nmsh partition box.nmsh 8 --backend spectral
    pysemtools_nmsh genbox 0 1 0 1 0 1 8 8 8 .true. .false. .false. -o box.nmsh
    pysemtools_nmsh rea2nbin hemi.re2

Run ``pysemtools_nmsh <command> --help`` for the options of each tool. The ``metis`` partitioning
backend needs ``pymetis`` and large spectral partitions benefit from ``pyamg``; both are installed
with the ``nmsh`` extra: ``pip install extremeflow-pysemtools[nmsh]``.

Mesh file
~~~~~~~~~

.. autoclass :: pysemtools.datatypes.nmsh.NmshMesh
    :members:
    :exclude-members: __weakref__ __dict__

Checking a mesh
~~~~~~~~~~~~~~~

.. autoclass :: pysemtools.nmsh.checker.NmshChecker
    :members:
    :exclude-members: __weakref__ __dict__

.. autoclass :: pysemtools.nmsh.checker.MeshCheckReport
    :members:
    :exclude-members: __weakref__ __dict__

Partitioning a mesh
~~~~~~~~~~~~~~~~~~~

.. autoclass :: pysemtools.nmsh.partition.NmshPartitioner
    :members:
    :exclude-members: __weakref__ __dict__

Generating and converting meshes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction :: pysemtools.nmsh.box.generate_box

.. autofunction :: pysemtools.nmsh.convert.re2_to_nmsh

File layer
~~~~~~~~~~

.. automodule :: pysemtools.io.nmsh.nmsh_file
    :members:

.. automodule :: pysemtools.io.re2.re2_file
    :members:

Lower level functions
~~~~~~~~~~~~~~~~~~~~~

.. automodule :: pysemtools.nmsh.topology
    :members:

The trilinear geometry at the GLL points is documented with the :doc:`NmshMesh data type <msh>`.
