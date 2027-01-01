.. include:: links.rst

Installation
============
On a functional Python 3.13 (or above) environment with ``pip`` installed,
*nifreeze* can be installed using the usual ``pip install`` command:

.. literalinclude:: ./installation.sh
   :language: bash
   :start-after: [package-installation-start]
   :end-before: [package-installation-end]

Check your installation with the following command line:

.. literalinclude:: ./installation.sh
   :language: bash
   :start-after: [check-install-start]
   :end-before: [check-install-end]

Supported versions
------------------
*nifreeze* follows `SPEC 0 <https://scientific-python.org/specs/spec-0000/>`__,
the minimum supported dependencies of the Scientific Python ecosystem.
A Python version is supported for three years after its release, and a version of a
dependency for two years after its release.
Python 3.13 and 3.14 are supported, and every pull request is tested on both.
Python 3.15 is tested weekly, and will be supported once all *nifreeze*'s dependencies
publish packages for it.
Each quarter, an automated pull request raises the minimum versions of the dependencies,
and a test job checks that *nifreeze* still works with them.


External Dependencies
---------------------
*nifreeze* can use external software for image registration. The
``itk-elastix`` Python package, which interfaces with elastix_, is
installed with *nifreeze*; no separate elastix installation is needed.

ANTs_ is also supported for registration. It is optional and requires a
separate `installation
<https://github.com/ANTsX/ANTs?tab=readme-ov-file#installation>`__. To
use ANTs, add the path to its binaries to ``PATH``:

.. literalinclude:: ./installation.sh
   :language: bash
   :start-after: [export-ants-path-start]
   :end-before: [export-ants-path-end]

See :doc:`/usage/registration` for details on the available backends
and how to select one.
