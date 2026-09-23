API
--------

PySEMTools is a collection of modules that together provide a comprehensive toolkit for working with spectral element method (SEM) data.

The presently included submodules are:

.. autosummary::
    :toctree: generated

    pysemtools.cli
    pysemtools.comm
    pysemtools.convert
    pysemtools.datatypes
    pysemtools.interpolation
    pysemtools.io.ppymech
    pysemtools.io.adios2
    pysemtools.io.hdf
    pysemtools.io.catalyst
    pysemtools.io.nmsh
    pysemtools.io.re2
    pysemtools.io.wrappers
    pysemtools.monitoring
    pysemtools.nmsh
    pysemtools.rom

The compression module inside the package is still considered to be experimental and is prone to change, therefore its documentation is not yet included here.

The post-processing module is in a similar state. This module intends to use the tools to perform more specific post processing tasks. It is still under development and its API is prone to change, therefore 
the documentation is reserved for a future release.

The full API documentation for all the classes and functions is provided below.

-----------------------

cli
~~~

.. automodule :: pysemtools.cli
    :members:

comm
~~~~

.. automodule :: pysemtools.comm
    :members:

convert
~~~~~~~

.. automodule :: pysemtools.convert
    :members:

datatypes
~~~~~~~~~

.. automodule :: pysemtools.datatypes
    :members:

interpolation
~~~~~~~~~~~~~

.. automodule :: pysemtools.interpolation
    :members:

io
~~

There are multiple interfaces to perform IO operations. The main one relates to NEk5000/Neko files. These are read by using the ppymech submodule. 
It is also possible to use ADIOS2 to, for example, use the in-situ processing capabilities, like data streaming or compression.
Support for HDF5 files in parallel is also provided, including VTKHDF files that can be shown in Paraview. 
Finally, a set of wrappers to read and write data in a more user-friendly way is also included.


ppymech
^^^^^^^

.. automodule :: pysemtools.io.ppymech
    :members:

ADIOS2
^^^^^^

.. automodule :: pysemtools.io.adios2
    :members:

HDF
^^^

.. automodule :: pysemtools.io.hdf
    :members:

Catalyst2
^^^^^^^^^

.. automodule :: pysemtools.io.catalyst
    :members:

nmsh
^^^^

.. automodule :: pysemtools.io.nmsh
    :members:

re2
^^^

.. automodule :: pysemtools.io.re2
    :members:

wrappers
^^^^^^^^

.. automodule :: pysemtools.io.wrappers
    :members:

monitoring
~~~~~~~~~~

.. automodule :: pysemtools.monitoring
    :members:

nmsh
~~~~

Tools for the ``.nmsh`` mesh files read by Neko: checking, partitioning, generating and converting them.
The file readers are in ``pysemtools.io.nmsh`` and the ``NmshMesh`` data type in ``pysemtools.datatypes``.
See :doc:`nmsh` for a guided description.

.. automodule :: pysemtools.nmsh
    :members:

rom
~~~

.. automodule :: pysemtools.rom
    :members:

