.. include:: ../links.rst

Registration
============
Registration estimates the geometric transform between an acquired
image and a model-derived reference. *nifreeze* uses registration
backends to estimate how images align with model predictions. Depending
on the estimation target, *nifreeze* can apply a transform to each
volume independently or estimate a shared field across several volumes.

.. list-table:: Registration backends
   :header-rows: 1

   * - Backend
     - Software
     - Estimation scope
     - Description
   * - ``elastix``
     - elastix_ through ``itk-elastix``
     - One volume at a time
     - Registers every volume independently.
   * - ``ants``
     - ANTs_ through Nipype_
     - One volume at a time
     - Registers every volume independently.
   * - ``itk``
     - ITK through ``itk-elastix``
     - One volume at a time
     - Restricts affine registration along the phase-encoding direction
       for eddy-current estimation.
   * - ``gem``
     - :class:`~nifreeze.registration.gem.GEM`
     - All volumes together
     - Estimates a global eddy-current model across the the full
       dataset. Requires the phase-encoding direction; see
       :doc:`/methods/gem` for details.

The per-volume backend is selected with ``backend`` in Python or
``--backend`` on the command line. The default is determined by
:func:`~nifreeze.registration.base.default_backend`.

GEM is selected with ``backend="gem"`` and ``estimates="eddy"`` in Python.
On the command line, GEM is controlled separately with ``--gem-passes``;
it is not a ``--backend`` choice. GEM requires the phase-encoding direction.

See :doc:`/usage/python` and :doc:`/usage/cli` for examples.
