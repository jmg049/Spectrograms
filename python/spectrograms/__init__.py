"""
Spectrograms - FFT-based computations for audio and image processing

This library provides efficient computation of FFT-based operations for both
audio (1D) and image (2D) data using Rust's performance with Python's ease of use.

Audio Processing:
- Linear, Mel, ERB, and CQT spectrograms
- Power, Magnitude, and Decibel scaling
- Plan-based computation for batch processing
- Streaming/frame-by-frame processing
- MFCC and Chromagram features

Image Processing:
- 2D FFT and inverse FFT
- Convolution via FFT (faster for large kernels)
- Spatial filtering (low-pass, high-pass, band-pass)
- Edge detection and sharpening

Audio Example:
    >>> import numpy as np
    >>> import spectrograms as sg
    >>>
    >>> # Generate a test signal
    >>> sr = 16000
    >>> t = np.linspace(0, 1, sr)
    >>> samples = np.sin(2 * np.pi * 440 * t)
    >>>
    >>> # Create parameters
    >>> stft = sg.StftParams(n_fft=512, hop_size=256, window= sg.WindowType.hanning)
    >>> params = sg.SpectrogramParams(stft, sample_rate=sr)
    >>>
    >>> # Compute spectrogram
    >>> spec = sg.compute_linear_power_spectrogram(samples, params)
    >>> print(f"Shape: {spec.shape}")
>
Image Example:
    >>> import numpy as np
    >>> import spectrograms as sg
    >>>
    >>> # Create a 256x256 image
    >>> image = np.random.randn(256, 256)
    >>>
    >>> # Compute 2D FFT
    >>> spectrum = sg.fft2d(image)
    >>> print(f"Spectrum shape: {spectrum.shape}")  # (256, 129)
    >>>
    >>> # Apply Gaussian blur
    >>> kernel = sg.gaussian_kernel_2d(9, 2.0)
    >>> blurred = sg.convolve_fft(image, kernel)
"""

# Import everything that's actually exported from the Rust module
from ._spectrograms import *

__all__ = [
    # Exceptions
    "SpectrogramError",
    "InvalidInputError",
    "DimensionMismatchError",
    "FFTBackendError",
    "InternalError",
    # Parameters
    "StftParams",
    "LogParams",
    "SpectrogramParams",
    "MelNorm",
    "MelParams",
    "ErbParams",
    "LogHzParams",
    "CqtParams",
    "ChromaNorm",
    "ChromaParams",
    "MfccParams",
    "MdctParams",
    "WindowType",
    # Results
    "Spectrogram",
    "Chromagram",
    "Mfcc",
    "StftResult",
    # Planner
    "SpectrogramPlanner",
    "LinearPowerPlan",
    "LinearMagnitudePlan",
    "LinearDbPlan",
    "MelPowerPlan",
    "MelMagnitudePlan",
    "MelDbPlan",
    "ErbPowerPlan",
    "ErbMagnitudePlan",
    "ErbDbPlan",
    "LogHzPowerPlan",
    "LogHzMagnitudePlan",
    "LogHzDbPlan",
    "CqtPowerPlan",
    "CqtMagnitudePlan",
    "CqtDbPlan",
    # Audio Functions
    "compute_linear_power_spectrogram",
    "compute_linear_magnitude_spectrogram",
    "compute_linear_db_spectrogram",
    "compute_mel_power_spectrogram",
    "compute_mel_magnitude_spectrogram",
    "compute_mel_db_spectrogram",
    "compute_erb_power_spectrogram",
    "compute_erb_magnitude_spectrogram",
    "compute_erb_db_spectrogram",
    "compute_loghz_power_spectrogram",
    "compute_loghz_magnitude_spectrogram",
    "compute_loghz_db_spectrogram",
    "compute_cqt_power_spectrogram",
    "compute_cqt_magnitude_spectrogram",
    "compute_cqt_db_spectrogram",
    "compute_chromagram",
    "compute_mfcc",
    "compute_stft",
    "compute_istft",
    # 1D FFT Functions
    "compute_fft",
    "compute_rfft",
    "compute_irfft",
    "compute_power_spectrum",
    "compute_magnitude_spectrum",
    "fftfreq",
    "rfftfreq",
    "fftshift_1d",
    "ifftshift_1d",
    "clear_fft_plan_cache",
    "fft_plan_cache_info",
    "compute_itd_spectrogram",
    "compute_itd_spectrogram_diff",
    "ITDSpectrogramParams",
    "ItdSpectrogram",
    "compute_ipd_spectrogram",
    "IPDSpectrogramParams",
    "IpdSpectrogram",
    "compute_ild_spectrogram",
    "ILDSpectrogramParams",
    "IldSpectrogram",
    "compute_ilr_spectrogram",
    "compute_ilr_spectrogram_diff",
    "ILRSpectrogramParams",
    "IlrSpectrogram",
    # 2D FFT Functions
    "fft2d",
    "ifft2d",
    "power_spectrum_2d",
    "magnitude_spectrum_2d",
    "fftshift",
    "ifftshift",
    # Image Processing Functions
    "gaussian_kernel_2d",
    "convolve_fft",
    "lowpass_filter",
    "highpass_filter",
    "bandpass_filter",
    "detect_edges_fft",
    "sharpen_fft",
    # 2D FFT Planner
    "Fft2dPlanner",
    # MDCT
    "mdct",
    "imdct",
    # DLPack constants
    "DLPACK_FLAG_BITMASK_READ_ONLY",
    "DLPACK_FLAG_BITMASK_IS_COPIED",
    "KDLCPU",
    "KDLCUDA",
    "KDLCUDA_HOST",
    "KDLOPENCL",
    "KDLVULKAN",
    "KDLMETAL",
    "KDLVPI",
    "KDLROCM",
    "KDLROCM_HOST",
    "KDLEXT_DEV",
    "KDLCUDA_MANAGED",
    "KDLONE_API",
    "KDLHEXAGON",
    "KDLWEB_GPU",
    # Version
    "__version__",
]
