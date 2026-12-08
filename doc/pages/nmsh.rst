Neko mesh files (nmsh)
----------------------

The tools in ``pysemtools.nmsh`` check the ``.nmsh`` mesh files read by Neko,
partition them for a run and generate box meshes, without needing a Neko
build. They work on the :class:`~pysemtools.datatypes.nmsh.NmshMesh` data
type, which is documented together with its topology and geometry on the
:doc:`mesh data types <msh>` page. Converting NEKTON ``.re2`` meshes to
``.nmsh`` is covered by :doc:`convert`.

Parallelism
~~~~~~~~~~~

The face and edge counts of the checker and the graph partitioners need the
whole mesh at once, so ``NmshChecker`` and ``NmshPartitioner`` run on a single
rank and refuse to start otherwise, as does the ``pysemtools_nmsh`` command.
They work on replicated meshes, which is what a read without a communicator
gives and what :meth:`~pysemtools.datatypes.nmsh.NmshMesh.gather` returns.

Command line interface
~~~~~~~~~~~~~~~~~~~~~~

The most common tasks are available through the ``pysemtools_nmsh`` command,
which dispatches to one sub command per tool:

.. code-block:: bash

    pysemtools_nmsh check box.nmsh --jacobian --write-zone-indices
    pysemtools_nmsh partition box.nmsh 8 --backend spectral
    pysemtools_nmsh genbox 0 1 0 1 0 1 8 8 8 .true. .false. .false. \
        -o box.nmsh

Run ``pysemtools_nmsh <command> --help`` for the options of each tool. The
``metis`` partitioning backend needs ``pymetis`` and large spectral partitions
benefit from ``pyamg``; both are installed with the ``nmsh`` extra:
``pip install extremeflow-pysemtools[nmsh]``.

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
