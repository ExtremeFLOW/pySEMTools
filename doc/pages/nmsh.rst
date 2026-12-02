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

The tools reproduce the output of Neko's own ``genmeshbox``, ``mesh_checker`` and ``prepart``
byte for byte where that is meaningful. The one deliberate difference is that the box generator
computes its grid lines in closed form, so its coordinates can differ from ``genmeshbox`` at
round-off level. Converting NEKTON ``.re2`` meshes to ``.nmsh``, the job of
Neko's ``rea2nbin``, is covered by :doc:`convert`.

Parallelism
~~~~~~~~~~~

Reading and writing follow the same model as the field readers of the package. The elements of a
file are distributed linearly over the ranks of the communicator, exactly as Neko distributes them
when it reads the mesh, and every rank reads or writes its own contiguous block with collective
MPI-IO. Zone and curve records are handed to the rank that owns their element. A distributed
``NmshMesh`` therefore has a local ``nelv`` and a global ``glb_nelv``, like ``Mesh``, and
``to_sem_mesh`` gives a ``Mesh`` distributed the same way.

The tools in this page are a different matter. The face and edge counts of the checker and the
graph partitioners need the whole mesh at once, so ``NmshChecker`` and ``NmshPartitioner`` run on
a single rank and refuse to start otherwise, as does the ``pysemtools_nmsh`` command. They work on replicated meshes, which
is what a read without a communicator gives and what
:meth:`~pysemtools.datatypes.nmsh.NmshMesh.gather` returns.

Command line interface
~~~~~~~~~~~~~~~~~~~~~~

The most common tasks are available through the ``pysemtools_nmsh`` command, which dispatches to
one sub command per tool:

.. code-block:: bash

    pysemtools_nmsh check box.nmsh --jacobian --write-zone-indices
    pysemtools_nmsh partition box.nmsh 8 --backend spectral
    pysemtools_nmsh genbox 0 1 0 1 0 1 8 8 8 .true. .false. .false. -o box.nmsh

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

Generating a mesh
~~~~~~~~~~~~~~~~~

.. autofunction :: pysemtools.nmsh.box.generate_box

File layer
~~~~~~~~~~

.. automodule :: pysemtools.io.nmsh.nmsh_file
    :members:

.. automodule :: pysemtools.io.re2.re2_file
    :members:

The topological operations, such as the periodic merges and the element dual graph, and the trilinear geometry at the GLL points are documented with the :doc:`NmshMesh data type <msh>`.
