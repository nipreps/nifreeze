.. include:: ../links.rst

Extending *NiFreeze*
====================

*NiFreeze* is designed to be extensible: its modular components allow
developers to implement custom traversal strategies (iterators) and
predictive models while reusing the existing estimation workflow.

Creating New Iterators
----------------------

Iterators define the order in which an estimator visits dataset volumes. A
custom iterator receives keyword arguments describing the dataset and its
index bounds, and yields volume indices in the desired order.

The following example resolves the valid index range, visits every other
volume, and then visits the volumes skipped in the first pass:

.. literalinclude:: ./extending_quickstart.py
   :language: python
   :start-after: # docs:custom-iterator-definition-start
   :end-before: # docs:custom-iterator-definition-end

To use this strategy, make the function available in
``nifreeze.utils.iterators`` and pass its name without the ``_iterator``
suffix to the estimator. The estimator resolves ``"alternating"`` to
``alternating_iterator``:

.. literalinclude:: ./extending_quickstart.py
   :language: python
   :start-after: # docs:custom-iterator-use-start
   :end-before: # docs:custom-iterator-use-end
   :dedent: 4

Creating New Models
-------------------
Create a model by subclassing :class:`~nifreeze.model.base.BaseModel` and
implementing ``fit_predict(index, **kwargs)``. The method returns a 3D
prediction for the requested volume and supports single-fit mode when
``index`` is :obj:`None`. See :ref:`fitting-and-prediction` for details.

The following example predicts a volume from its immediate neighbors. It
inherits :meth:`~nifreeze.model.base.BaseModel.update` and
:meth:`~nifreeze.model.base.BaseModel.set_dataset` from the base class.
Models with different data-handling needs may override these methods.

.. literalinclude:: ./extending_quickstart.py
   :language: python
   :start-after: # docs:custom-model-definition-start
   :end-before: # docs:custom-model-definition-end

Instantiate the model with a dataset and pass it to an estimator:

.. literalinclude:: ./extending_quickstart.py
   :language: python
   :start-after: # docs:custom-model-use-start
   :end-before: # docs:custom-model-use-end
   :dedent: 4
