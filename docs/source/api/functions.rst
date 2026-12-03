Convenience Functions
=====================

High-level functions for one-shot computation. For batch processing, use the :doc:`planner` API instead.

Audio Processing Functions
===========================

Linear Spectrograms
-------------------

.. autofunction:: spectrograms.compute_linear_power_spectrogram

.. autofunction:: spectrograms.compute_linear_magnitude_spectrogram

.. autofunction:: spectrograms.compute_linear_db_spectrogram

Mel Spectrograms
----------------

.. autofunction:: spectrograms.compute_mel_power_spectrogram

.. autofunction:: spectrograms.compute_mel_magnitude_spectrogram

.. autofunction:: spectrograms.compute_mel_db_spectrogram

ERB Spectrograms
----------------

.. autofunction:: spectrograms.compute_erb_power_spectrogram

.. autofunction:: spectrograms.compute_erb_magnitude_spectrogram

.. autofunction:: spectrograms.compute_erb_db_spectrogram

LogHz Spectrograms
------------------

.. autofunction:: spectrograms.compute_loghz_power_spectrogram

.. autofunction:: spectrograms.compute_loghz_magnitude_spectrogram

.. autofunction:: spectrograms.compute_loghz_db_spectrogram

Audio Features
--------------

.. autofunction:: spectrograms.compute_cqt_power_spectrogram

.. autofunction:: spectrograms.compute_cqt_magnitude_spectrogram

.. autofunction:: spectrograms.compute_cqt_db_spectrogram

.. autofunction:: spectrograms.compute_chromagram

.. autofunction:: spectrograms.compute_mfcc

Low-Level Audio Functions
--------------------------

.. autofunction:: spectrograms.compute_stft

Image Processing Functions
===========================

The 2D FFT functions are in :doc:`fft2d` and the image filters are in :doc:`image_ops`.
