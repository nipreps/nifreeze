.. include:: ../links.rst

Using *NiFreeze* from Python
============================
To utilize *NiFreeze* functionalities within your Python module or script, follow these steps:

1. **Import NiFreeze Components**: Start by importing necessary components from the *NiFreeze* package:

   To use *NiFreeze* you will typically need to use three main components:

     - Some **data**: allows to build a construct over your data that allows
       the **model** and the **estimator** objects to deal with the data in
       a standardized manner.
     - A **model**: establishes the predictive model used to estimate the
       generate the registration target. It will typically implement the
       ``fit`` and ``predict`` methods. It is specified when instantiating the
       **estimator**.
     - An **estimator**: orchestrates the registration target prediction.

   The same approach applies to any 4D modality data. For illustrative
   purposes, we will use some dMRI data.

   Import required components from the nifreeze package:

   .. literalinclude:: quickstart.py
      :language: python
      :start-after: # docs:imports-start
      :end-before: # docs:imports-end

2. **Load 4D Data**: Load your 4D data into a dataset object using the
   :func:`~nifreeze.data.load` function.

   Use the appropriate parameters for the particular imaging modality (e.g.
   dMRI, fMRI, or PET) that you are using.

   For example, for dMRI data, ensure the gradient table is provided. NiFreeze
   expects the table to have one row per diffusion-weighted image, with the
   first three columns storing the gradient direction in world RAS+ coordinates
   and the last column indicating the timing and strength of the gradients in
   units of s/mm² ``[ R A S+ b ]``.

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:load-data-gtab-start
      :end-before: # docs:load-data-gtab-end
      :dedent: 8

   Or just pass FSL's ``.bvec`` and ``.bval`` files, and they will be converted
   automatically using the image's affine.

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:load-data-bvec-bval-start
      :end-before: # docs:load-data-bvec-bval-end
      :dedent: 8

   .. note::

      To run the examples and tests from this page,
      find `sample data <https://osf.io/download/6at98/>`__ on OSF.
      To load from an :ref:`nfHDF5 <nfhdf5>` file, use:

      .. literalinclude:: ./quickstart.py
         :language: python
         :start-after: # docs:load-data-h5-start
         :end-before: # docs:load-data-h5-end
         :dedent: 8

   .. note::

      Datasets store the volumes on the *first* axis: ``dataset.dataobj`` has
      shape ``(N, X, Y, Z)`` and ``dataset[i]`` returns volume ``i``.
      NIfTI files store the volumes last; :func:`~nifreeze.data.dmri.io.from_nii`
      and :meth:`~nifreeze.data.base.BaseDataset.to_nifti` convert between the two.
      *NiFreeze* saves datasets as :ref:`nfHDF5 <nfhdf5>` files, which are
      memory-mapped when loaded, so volumes are read from disk as they are
      accessed.
      Files written by earlier versions of *NiFreeze* (format version 1) still
      load, but they are converted into a temporary file first; save them again
      with ``to_filename`` to skip that step.


3. **Instantiate an NiFreeze Estimator Object**: Create an instance of the
   :class:`~nifreeze.estimator.Estimator` class, which encapsulates tools
   for estimating rigid-body head motion and distortions due to eddy currents.

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:estimator-instantiation-start
      :end-before: # docs:estimator-instantiation-end
      :dedent: 4

   The estimator takes a model that determines how the target volume will be
   estimated.

   - ``model``: specifies the model used to generate the registration target
     for each gradient map (dMRI) or frame (dMRI, PET). For a list of
     available models, see :doc:`/api/nifreeze.model`.
   - ``strategy``: strategy used to traverse the 4D sequence. The list of
     supported strategies can be found at :doc:`/api/nifreeze.utils.iterators`.
   - ``prev``: estimators can be stacked and be run sequentially.
   - ``single_fit``: when ``True``, fit the model once on all volumes instead of
     refitting per held-out volume. Use carefully.
   - ``backend``: the registration backend, ``"elastix"`` (the default) or ``"ants"``,
     which register each volume on its own. ``"itk"`` estimates eddy currents as head
     motion followed by a field along the phase-encoding direction (9 parameters,
     :class:`~nifreeze.registration.itk_backend.ITK`), from the ``itk`` section of
     :data:`~nifreeze.registration.base.AFFINE`; the dataset must know its
     phase-encoding direction, and the eddy-current pass then refines the head
     motion and stores the field. ``"gem"`` estimates the eddy currents of all the
     volumes at once (:doc:`/methods/gem`), and needs the direction too.
   - ``align_config``: the registration settings, a mapping or a YAML file with a
     section per backend. NiFreeze ships two:
     :data:`~nifreeze.registration.base.RIGID` (the default, for head motion) and
     :data:`~nifreeze.registration.base.AFFINE` (for eddy currents). To change a
     setting, copy one and edit it.

4. **Fit the Models to Estimate the Affine Transformation**:

   Use the :meth:`~nifreeze.estimator.Estimator.run` method of the
   :class:`~nifreeze.estimator.Estimator` object to estimate the affine
   transformation parameters:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:estimator-run-start
      :end-before: # docs:estimator-run-end
      :dedent: 4

   The ``run`` method employs the Leave-One-Volume-Out (LOVO) splitting technique to iteratively process DWI data volumes for each specified model: each volume is registered to a prediction fit on all the *other* volumes, so the target is independent of the volume being aligned. Affine transformations align the volumes, updating the `DWI` object with the estimated parameters. This method accepts several parameters:

   - ``dataset``: The target dataset, represented by this tool's internal type.
   - ``align_kwargs``: Registration settings for every estimator of a chain that
     was not given its own, e.g. ``{"align_config": "my-settings.yaml"}``.
   - ``omp_nthreads``: Maximum number of threads an individual process may use.
   - ``n_jobs``: Number of parallel jobs.
   - ``seed``: Seed for the random number generator (necessary for deterministic estimation).

   The estimates are stored in the dataset, each as an :math:`N \times 4 \times 4`
   array of affine matrices: the head motion in ``motion``, and the eddy currents of
   a DWI in ``eddy``. A volume's mapping composes them, ``eddy @ motion``
   (:meth:`~nifreeze.data.base.BaseDataset.get_transform`), and the outputs are
   resampled with it. The b-vectors turn with the head motion alone: eddy currents
   displace the image without turning the head.

   Example:

    ## TODO: Unclear the difference between this and the above, only align_kwargs not given below

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:estimator-run-start
      :end-before: # docs:estimator-run-end
      :dedent: 4

   ## TODO: Much of the below is the command line, so does not belong to here

   Eddy currents are estimated by more passes, which start from the head-motion
   estimates stored in the dataset and store what they add in ``eddy``.
   By default, the command line estimates the eddy currents of a DWI with three passes
   of GEM, the global eddy model (:doc:`/methods/gem`), after the cascade of ``--models``
   (gqi-krr by default).
   ``--gem-passes N`` sets their number, and ``--gem-passes 0`` turns GEM off.
   Their model is the cascade's last, unless ``--eddy-model`` names another
   (``--models gp-loo --eddy-model gqi-krr``).
   GEM needs the phase-encoding direction, from the input's metadata or
   ``--phase-encoding``: without it, the default run estimates head motion only, with
   a warning.
   ``--gem-passes 0 --eddy`` registers each volume on its own instead, with the affine
   settings, :data:`~nifreeze.registration.base.AFFINE`, unless given its own file.
   In Python, each pass is an estimator:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:estimator-run-eddy-start
      :end-before: # docs:estimator-run-eddy-end
      :dedent: 4

5. **Save Results**: Once transformations are estimated, save the realigned data in your preferred output format, either :ref:`nfHDF5 <nfhdf5>` or NIfTI:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:save-results-h5-start
      :end-before: # docs:save-results-h5-end
      :dedent: 8

   or as a NIfTI file:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:save-results-nifti-start
      :end-before: # docs:save-results-nifti-end
      :dedent: 8

   .. code-block:: python

     # Save realigned DWI data in NIfTI format
     output_filename = "/path/to/save/your/output.nii.gz"
     dataset.to_nifti(output_filename, write_estimates=True)

   With ``write_estimates=True``, the estimates are written next to it, into one X5
   file (``output.x5``): the head motion first, which plain X5 readers get, and the
   eddy currents after it, chained in the order they apply (``eddy @ motion``).

6. **Plotting**: Visualize data and results:

   Estimated motion results can be visualized using :doc:`/api/nifreeze.viz.motion_viz`
   functions. This includes visualizing framewise displacement, motion
   overlay, and volume-wise motion.

   Data results can be visualized using the NiReports_ functions, e.g.:

   - Use :func:`nireports.reportlets.mosaic.plot_mosaic` to visualize one
     direction of the dMRI dataset or a frame of an fMRI or PET dataset.
   - Employ :func:`nireports.reportlets.modality.dwi.plot_gradients` to
     visualize diffusion gradients.

   Example Usage:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:plot-mosaic-start
      :end-before: # docs:plot-mosaic-end
      :dedent: 4

   For dMRI gradients, we can visualize diffusion gradients using:

   .. literalinclude:: ./quickstart.py
      :language: python
      :start-after: # docs:plot-dmri-gradients-start
      :end-before: # docs:plot-dmri-gradients-end
      :dedent: 4
