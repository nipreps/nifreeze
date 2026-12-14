.. include:: ../links.rst

For developers
==============
Contributing
------------
*NiFreeze* is a project of the *NiPreps Community*, `which specifies the contributing guidelines <https://www.nipreps.org/community/>`__.
Before delving into the code, please make sure you have read all the guidelines offered online.

Set up for Development
----------------------

Install the appropriate modules:

.. literalinclude:: ./dev_workflow.sh
   :language: bash
   :start-after: [installation-start]
   :end-before: [installation-end]
   :dedent: 0

Download data from OSF, OpenNeuro, etc.:

.. code-block:: bash

   download

Typechecking, spellchecking, style, doc


Documentation
-------------
Documentation sources are found under the ``docs/`` folder, and builds are archived in the `gh-pages <https://github.com/nipreps/nifreeze/tree/gh-pages>`__ branch of the repository.
With GitHub Pages, the documentation is posted under https://www.nipreps.org/nifreeze.
The documentation is versioned by release series: folder ``<major>.<minor>/`` holds the latest release of that series, or its latest pre-release until the release.
For example, ``0.1/`` holds the documents of the latest *0.1.x* release, and a tag such as 26.0.0rc1 publishes ``26.0/``, which 26.0.0 then replaces.
A pre-release never replaces a release.
With every commit (or merge commit) to ``main``, the *development* version of the documentation under the folder ``main/`` is updated too.
The site's root and its version menu send visitors to the latest release, and the pages of the development version, of pre-releases and of older releases say so in a banner.
The `Docs workflow <https://github.com/nipreps/nifreeze/blob/main/.github/workflows/docs.yml>`__ maintains the ``gh-pages`` branch with ``tools/docs_versions.py``, which also writes the list of versions (``versions.json``) and the root and 404 pages.
Please, do not commit manually to ``gh-pages``: each deploy replaces it with a single commit, without history (``.github/actions/gh-pages-deploy``).
The same workflow builds the documentation of every pull request, and the job summary links the HTML (the ``docs-html`` artifact).

To build the documentation locally:

.. literalinclude:: ./dev_workflow.sh
   :language: bash
   :start-after: [documentation-build-start]
   :end-before: [documentation-build-end]
   :dedent: 0

The citation page includes ``docs/_static/citation.txt``, which CI generates from ``CITATION.cff``
(``.github/scripts/generate_citation_artifact.sh``).

Benchmarking
------------

*NiFreeze* uses asv_ for performance benchmarking. Benchmarking code is found under the
``benchmarks/`` folder. Maintaining reasonable runtime and memory consumption of core
*NiFreeze* components (e.g., models, data I/O, estimator) is critical for the
efficiency of pipelines using it.

The benchmarks measure the memory that operations allocate, their peak resident memory,
their CPU time and their wall time.
Every pull request that changes the package, its dependencies or the benchmarks is
benchmarked together with the tip of ``main`` in the same job,
and fails if it makes a benchmark regress past the threshold of its kind;
the job summary lists every result.
The results of each commit to ``main`` are published in the `nifreeze dashboard`_.
``benchmarks/README.rst`` describes the thresholds, how to run the benchmarks locally,
and how to write new ones.

Slow tests
----------

Tests marked ``slow`` check exhaustive grids of cases, such as every combination of
rotations and translations in ``test_ANTs_config_b0``.
A plain ``pytest`` runs them.
The test workflow deselects them on pull requests and pushes, and runs them weekly and
on demand.
To deselect them locally:

.. literalinclude:: ./dev_workflow.sh
   :language: bash
   :start-after: [deselect-e2e-slow-tests-start]
   :end-before: [deselect-e2e-slow-tests-end]
   :dedent: 0

End-to-end tests
----------------

``test/test_e2e_motion.py`` moves every diffusion-weighted volume of DIPY's
*Sherbrooke* dataset by a known random rigid transform, runs the command line with
several models, and compares the estimated motion with the ground truth.
On a copy with eddy currents too, it runs a cascade of models and then an
eddy-current pass (``--eddy``), and compares the head motion, the eddy currents and
the whole mapping with their ground truth.
These tests are deselected by default. They register with the default backend, or
with the one ``NIFREEZE_E2E_REGISTRATION`` names, and run with:

.. literalinclude:: ./dev_workflow.sh
   :language: bash
   :start-after: [e2e-tests-start]
   :end-before: [e2e-tests-end]
   :dedent: 0

The *End-to-end tests* workflow runs them weekly, on demand, and on pull requests
that change them, and lists the errors of every model and of the cascade in its job
summary.
Every run registers with elastix, and the weekly run with ANTs as well.
