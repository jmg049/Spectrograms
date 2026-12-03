Planner API
===========

The planner API enables efficient batch processing by reusing FFT plans across multiple signals.

Creating Plans
--------------

.. autoclass:: spectrograms.SpectrogramPlanner
   :members:
   :undoc-members:
   :show-inheritance:

Plan Classes
------------

Linear Plans
~~~~~~~~~~~~

.. autoclass:: spectrograms.LinearPowerPlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.LinearMagnitudePlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.LinearDbPlan
   :members:
   :undoc-members:
   :show-inheritance:

Mel Plans
~~~~~~~~~

.. autoclass:: spectrograms.MelPowerPlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.MelMagnitudePlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.MelDbPlan
   :members:
   :undoc-members:
   :show-inheritance:

ERB Plans
~~~~~~~~~

.. autoclass:: spectrograms.ErbPowerPlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.ErbMagnitudePlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.ErbDbPlan
   :members:
   :undoc-members:
   :show-inheritance:

LogHz Plans
~~~~~~~~~~~

.. autoclass:: spectrograms.LogHzPowerPlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.LogHzMagnitudePlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.LogHzDbPlan
   :members:
   :undoc-members:
   :show-inheritance:

CQT Plans
~~~~~~~~~

.. autoclass:: spectrograms.CqtPowerPlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.CqtMagnitudePlan
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: spectrograms.CqtDbPlan
   :members:
   :undoc-members:
   :show-inheritance:

2D FFT Planner
--------------

``Fft2dPlanner`` reuses 2D FFT plans across images of the same size. It is
documented in :doc:`fft2d`.
