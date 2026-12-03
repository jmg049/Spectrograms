"""Fast spectrogram computation library powered by Rust."""

from typing import Any, Optional, final

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike, DTypeLike

__version__: str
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

# DLPack flag bits and device type codes
DLPACK_FLAG_BITMASK_READ_ONLY: int
DLPACK_FLAG_BITMASK_IS_COPIED: int
KDLCPU: int
KDLCUDA: int
KDLCUDA_HOST: int
KDLOPENCL: int
KDLVULKAN: int
KDLMETAL: int
KDLVPI: int
KDLROCM: int
KDLROCM_HOST: int
KDLEXT_DEV: int
KDLCUDA_MANAGED: int
KDLONE_API: int
KDLHEXAGON: int
KDLWEB_GPU: int

# ============================================================================
# Exception Types
# ============================================================================

class SpectrogramError(Exception):
    """Base exception for all spectrogram errors."""

    ...

class InvalidInputError(SpectrogramError):
    """Exception raised when invalid input is provided."""

    ...

class DimensionMismatchError(SpectrogramError):
    """Exception raised when array dimensions don't match expected values."""

    ...

class FFTBackendError(SpectrogramError):
    """Exception raised when an error occurs in the FFT backend."""

    ...

class InternalError(SpectrogramError):
    """Exception raised when an internal error occurs."""

    ...

# ============================================================================
# Parameter Classes
# ============================================================================

@final
class WindowType:
    """Window function type for spectral analysis.

    Different window types provide different trade-offs between frequency resolution
    and spectral leakage in FFT-based analysis.
    """

    rectangular: WindowType
    """Create a rectangular (no) window - best frequency resolution but high leakage.
        :return: Rectangular window type
    """
    ...

    """
    Create a Hanning window - good general-purpose window with moderate leakage.

    :return: Hanning window type
    """
    hanning: WindowType

    """
    Create a Hamming window - similar to Hanning but slightly different coefficients.

    :return: Hamming window type
    """
    hamming: WindowType

    """
    Create a Blackman window - low leakage but wider main lobe.

    :return: Blackman window type
    """
    blackman: WindowType

    @classmethod
    def kaiser(cls, beta: float) -> WindowType:
        """Create a Kaiser window with the given beta parameter.

        :param beta: Beta parameter controlling trade-off between resolution and leakage
        :return: Kaiser window type
        """
        ...

    @classmethod
    def gaussian(cls, std: float) -> WindowType:
        """Create a Gaussian window with the given standard deviation.

        :param std: Standard deviation parameter controlling window width
        :return: Gaussian window type
        """
        ...

    @classmethod
    def custom(
        cls, coefficients: ArrayLike, normalize: Optional[str] = None
    ) -> WindowType:
        """Create a custom window from pre-computed coefficients.

        The coefficients will be validated (must be finite) and stored for use
        in spectrogram computation. The length of the coefficients must exactly
        match the FFT size (n_fft) that will be used in your STFT parameters.

        :param coefficients: 1D array of window coefficients (will be converted to float64).
                           All values must be finite (not NaN or infinity).
        :param normalize: Optional normalization mode:
                         - None: No normalization (use coefficients as-is)
                         - "sum": Normalize so sum equals 1.0
                         - "peak" or "max": Normalize so maximum value equals 1.0
                         - "energy" or "rms": Normalize so sum of squares equals 1.0
        :return: Custom window type
        :raises ValueError: If coefficients array is empty, contains non-finite values,
                          unknown normalization mode, or normalization would divide by zero

        Examples
        --------
        Create a custom window from NumPy array:

        >>> import numpy as np
        >>> import spectrograms as sg
        >>> # Use a pre-made window from NumPy
        >>> window = sg.WindowType.custom(np.blackman(512))
        >>> # Or use SciPy windows
        >>> from scipy.signal.windows import tukey
        >>> window = sg.WindowType.custom(tukey(512, alpha=0.5))
        >>> # Use in STFT parameters
        >>> stft = sg.StftParams(n_fft=512, hop_size=256, window=window)
        >>> # Create with normalization
        >>> window_norm = sg.WindowType.custom(np.hamming(512), normalize="sum")

        Notes
        -----
        The length of the custom window coefficients must exactly match the
        n_fft parameter used in your STFT configuration. A mismatch will
        cause an error at STFT parameter creation time.
        """
        ...

    @staticmethod
    def make_hanning(n: int, dtype: str = "float64") -> npt.NDArray[np.floating]:
        """Create a Hanning window of length n.

        :param n: Window length
        :param dtype: Output precision, "float32" or "float64" (default)
        :return: Hanning window of length n (dtype follows ``dtype``)
        """
        ...

    @staticmethod
    def make_hamming(n: int, dtype: str = "float64") -> npt.NDArray[np.floating]:
        """Create a Hamming window of length n.

        :param n: Window length
        :param dtype: Output precision, "float32" or "float64" (default)
        :return: Hamming window of length n (dtype follows ``dtype``)
        """
        ...

    @staticmethod
    def make_blackman(n: int, dtype: str = "float64") -> npt.NDArray[np.floating]:
        """Create a Blackman window of length n.

        :param n: Window length
        :param dtype: Output precision, "float32" or "float64" (default)
        :return: Blackman window of length n (dtype follows ``dtype``)
        """
        ...

    @staticmethod
    def make_kaiser(n: int, beta: float, dtype: str = "float64") -> npt.NDArray[np.floating]:
        """Create a Kaiser window of length n with parameter beta.

        :param n: Window length
        :param beta: Beta parameter controlling window shape
        :param dtype: Output precision, "float32" or "float64" (default)
        :return: Kaiser window of length n (dtype follows ``dtype``)
        """
        ...

    @staticmethod
    def make_gaussian(n: int, std: float, dtype: str = "float64") -> npt.NDArray[np.floating]:
        """Create a Gaussian window of length n with standard deviation std.

        :param n: Window length
        :param std: Standard deviation parameter
        :param dtype: Output precision, "float32" or "float64" (default)
        :return: Gaussian window of length n (dtype follows ``dtype``)
        """
        ...

@final
class StftParams:
    """STFT parameters for spectrogram computation."""

    def __new__(
        cls, n_fft: int, hop_size: int, window: WindowType, centre: bool = True
    ) -> StftParams:
        """Create STFT parameters.

        :param n_fft: FFT window size (must be > 0)
        :param hop_size: Number of samples between successive frames (must be > 0 and <= n_fft)
        :param window: Window function
        :param centre: Whether to center frames (pad with zeros at start/end)
        """
        ...

    @property
    def n_fft(self) -> int:
        """FFT window size."""
        ...

    @property
    def hop_size(self) -> int:
        """Number of samples between successive frames."""
        ...

    @property
    def window(self) -> WindowType:
        """Window function."""
        ...

    @property
    def centre(self) -> bool:
        """Whether to center frames."""
        ...

@final
class LogParams:
    """Decibel conversion parameters."""

    def __new__(cls, floor_db: float) -> LogParams:
        """Create decibel conversion parameters.

        :param floor_db: Minimum power in decibels (values below this are clipped)
        """
        ...

    @property
    def floor_db(self) -> float:
        """Minimum power in decibels."""
        ...

@final
class SpectrogramParams:
    """Spectrogram computation parameters."""

    def __new__(cls, stft: StftParams, sample_rate: float) -> SpectrogramParams:
        """Create spectrogram parameters.

        :param stft: STFT parameters
        :param sample_rate: Sample rate in Hz
        """
        ...

    @property
    def stft(self) -> StftParams:
        """STFT parameters."""
        ...

    @property
    def sample_rate(self) -> float:
        """Sample rate in Hz."""
        ...

    @classmethod
    def speech_default(cls, sample_rate: float) -> SpectrogramParams:
        """Create default parameters for speech processing.

        Uses n_fft=512, hop_size=160, Hanning window, centre=true

        :param sample_rate: Sample rate in Hz
        :return: SpectrogramParams for speech
        """
        ...

    @classmethod
    def music_default(cls, sample_rate: float) -> SpectrogramParams:
        """Create default parameters for music processing.

        Uses n_fft=2048, hop_size=512, Hanning window, centre=true

        :param sample_rate: Sample rate in Hz
        :return: SpectrogramParams for music
        """
        ...

@final
class MelNorm:
    """Mel filterbank normalization strategy."""

    none: MelNorm
    """No normalization (triangular filters with peak = 1.0)."""

    slaney: MelNorm
    """Slaney-style normalization (area under each filter = 1.0)."""

    l1: MelNorm
    """L1 normalization (sum of absolute values = 1.0)."""

    l2: MelNorm
    """L2 normalization (Euclidean norm = 1.0)."""

    Slaney: MelNorm
    """Same as ``slaney``."""

    L1: MelNorm
    """Same as ``l1``."""

    L2: MelNorm
    """Same as ``l2``."""

@final
class MelParams:
    """Mel-scale filterbank parameters."""

    def __new__(
        cls, n_mels: int, f_min: float, f_max: float, norm: Optional[MelNorm] = None
    ) -> MelParams:
        """Create mel filterbank parameters.

        :param n_mels: Number of mel bands
        :param f_min: Minimum frequency in Hz
        :param f_max: Maximum frequency in Hz
        """
        ...

    @property
    def n_mels(self) -> int:
        """Number of mel bands."""
        ...

    @property
    def f_min(self) -> float:
        """Minimum frequency in Hz."""
        ...

    @property
    def f_max(self) -> float:
        """Maximum frequency in Hz."""
        ...

    @property
    def norm(self) -> MelNorm:
        """Filterbank normalization strategy."""
        ...

@final
class ErbParams:
    """ERB-scale (Equivalent Rectangular Bandwidth) filterbank parameters."""

    def __new__(cls, n_filters: int, f_min: float, f_max: float) -> ErbParams:
        """Create ERB filterbank parameters.

        :param n_filters: Number of ERB filters
        :param f_min: Minimum frequency in Hz
        :param f_max: Maximum frequency in Hz
        """
        ...

    @property
    def n_filters(self) -> int:
        """Number of ERB filters."""
        ...

    @property
    def f_min(self) -> float:
        """Minimum frequency in Hz."""
        ...

    @property
    def f_max(self) -> float:
        """Maximum frequency in Hz."""
        ...

@final
class LogHzParams:
    """Logarithmic frequency scale parameters."""

    def __new__(cls, n_bins: int, f_min: float, f_max: float) -> LogHzParams:
        """Create logarithmic Hz filterbank parameters.

        :param n_bins: Number of logarithmically-spaced frequency bins
        :param f_min: Minimum frequency in Hz
        :param f_max: Maximum frequency in Hz
        """
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins."""
        ...

    @property
    def f_min(self) -> float:
        """Minimum frequency in Hz."""
        ...

    @property
    def f_max(self) -> float:
        """Maximum frequency in Hz."""
        ...

@final
class CqtParams:
    """Constant-Q Transform parameters."""

    def __new__(cls, bins_per_octave: int, n_octaves: int, f_min: float) -> CqtParams:
        """Create CQT parameters.

        :param bins_per_octave: Number of bins per octave (e.g., 12 for semitones)
        :param n_octaves: Number of octaves to span
        :param f_min: Minimum frequency in Hz
        """
        ...

    @property
    def num_bins(self) -> int:
        """Total number of CQT bins."""
        ...

@final
class ChromaNorm:
    """Chroma normalization strategy, applied to each frame."""

    none: ChromaNorm
    """No normalization."""

    l1: ChromaNorm
    """L1 normalization (each frame sums to 1)."""

    l2: ChromaNorm
    """L2 normalization (each frame has Euclidean norm 1)."""

    max: ChromaNorm
    """Max normalization (each frame's largest value is 1)."""

@final
class ChromaParams:
    """Chromagram (pitch class profile) parameters."""

    def __new__(
        cls,
        tuning: float = 440.0,
        f_min: float = 32.7,
        f_max: float = 4186.0,
        norm: Optional[ChromaNorm] = None,
    ) -> ChromaParams:
        """Create chromagram parameters.

        :param tuning: Reference tuning frequency in Hz (default: 440.0 for A4)
        :param f_min: Minimum frequency in Hz (default: 32.7, C1)
        :param f_max: Maximum frequency in Hz (default: 4186.0, C8)
        :param norm: Normalization method (default: None, which means ``ChromaNorm.l2``)
        """
        ...

    @classmethod
    def music_standard(cls) -> ChromaParams:
        """Create standard chroma parameters for music analysis.

        :return: ChromaParams with standard settings
        """
        ...

    @property
    def tuning(self) -> float:
        """Reference tuning frequency in Hz."""
        ...

    @property
    def f_min(self) -> float:
        """Minimum frequency in Hz."""
        ...

    @property
    def f_max(self) -> float:
        """Maximum frequency in Hz."""
        ...

@final
class MfccParams:
    """MFCC (Mel-Frequency Cepstral Coefficients) parameters."""

    def __new__(cls, n_mfcc: int = 13) -> MfccParams:
        """Create MFCC parameters.

        :param n_mfcc: Number of MFCC coefficients to compute (default: 13)
        """
        ...

    @classmethod
    def speech_standard(cls) -> MfccParams:
        """Standard MFCC parameters for speech recognition (13 coefficients).

        :return: MfccParams with standard settings
        """
        ...

    @property
    def n_mfcc(self) -> int:
        """Number of MFCC coefficients."""
        ...

@final
class ITDSpectrogramParams:
    """ITD (Interaural Time Difference) spectrogram parameters."""

    def __new__(
        cls,
        spectrogram_params: SpectrogramParams,
        start_freq: Optional[float] = 50.0,
        end_freq: Optional[float] = 620.0,
        magphase_power: int = 1,
    ) -> ITDSpectrogramParams:
        """Create ITD spectrogram parameters.

        :param spectrogram_params: Base spectrogram parameters for STFT configuration
        :param start_freq: Minimum frequency in Hz for ITD analysis
        :param end_freq: Maximum frequency in Hz for ITD analysis
        :param magphase_power: Power to raise magnitude values when combining with phase
        :raises ValueError: If a frequency is not positive and finite, ``start_freq >= end_freq``,
            ``end_freq`` is above Nyquist, both frequencies round to the same STFT bin,
            ``start_freq`` rounds to bin 0 (0 Hz), or ``magphase_power`` is 0
        """
        ...
        
    @property
    def spectrogram_params(self) -> SpectrogramParams:
        """Base spectrogram parameters for STFT configuration."""
        ...
        
    @property
    def start_freq(self) -> float:
        """Minimum frequency in Hz for ITD analysis."""
        ...
        
    @property
    def end_freq(self) -> float:
        """Maximum frequency in Hz for ITD analysis."""
        ...
        
    @property
    def magphase_power(self) -> int:
        """Power to raise magnitude values when combining with phase."""
        ...

@final
class StftResult:
    """Result of a Short-Time Fourier Transform computation.

    Carries the complex STFT matrix as a native-precision NumPy array
    (``complex64`` or ``complex128``) plus frequency/time metadata. The object is
    array-compatible via ``__array__`` and ``__dlpack__`` (the underlying array
    lives on the Python heap for zero-copy sharing).
    """

    @property
    def data(self) -> npt.NDArray[np.complexfloating]:
        """Complex STFT data as a 2D array of shape (n_bins, n_frames).

        The element type is ``complex64`` or ``complex128`` depending on the
        ``dtype`` requested at compute time (see :attr:`dtype`).
        """
        ...

    @property
    def dtype(self) -> str:
        """Real-precision dtype name of the stored data: ``"float32"`` or
        ``"float64"``. The numpy array itself is ``complex64``/``complex128``."""
        ...

    @property
    def sample_rate(self) -> float:
        """Sample rate in Hz."""
        ...

    @property
    def params(self) -> StftParams:
        """STFT parameters used for this computation."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Frequency axis values in Hz."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins (= n_fft / 2 + 1)."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the STFT matrix as (n_bins, n_frames)."""
        ...

    @property
    def frequency_resolution(self) -> float:
        """Frequency resolution in Hz (= sample_rate / n_fft)."""
        ...

    @property
    def time_resolution(self) -> float:
        """Time resolution in seconds (= hop_size / sample_rate)."""
        ...

    def norm(self) -> npt.NDArray[np.floating]:
        """Compute the magnitude (|data|) as a real 2D array.

        The element type follows :attr:`dtype` (``float32``/``float64``).
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.complexfloating]:
        """Return the complex STFT data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the complex STFT data as a DLPack capsule for tensor exchange."""
        ...


@final
class Chromagram:
    """Chromagram (pitch class profile) result.

    Carries the chroma feature matrix as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the parameters used to
    compute it. The object is array-compatible via ``__array__`` and
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """Chroma feature matrix as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of chroma bins (always 12)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the chroma matrix as (n_bins, n_frames)."""
        ...

    @property
    def params(self) -> ChromaParams:
        """The ChromaParams used to compute this chromagram."""
        ...

    labels: list[str]
    """The 12 pitch-class labels from C to B."""

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the chroma data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the chromagram data as a DLPack capsule for tensor exchange."""
        ...


@final
class Mfcc:
    """MFCC (Mel-Frequency Cepstral Coefficients) result.

    Carries the coefficient matrix as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the parameters used to
    compute it. The object is array-compatible via ``__array__`` and
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """MFCC coefficient matrix as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of cepstral coefficients (rows)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the coefficient matrix as (n_bins, n_frames)."""
        ...

    @property
    def params(self) -> MfccParams:
        """The MfccParams used to compute these coefficients."""
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the MFCC data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the MFCC data as a DLPack capsule for tensor exchange."""
        ...


@final
class Spectrogram:
    """Spectrogram computation result.

    Contains the spectrogram data as a NumPy array along with frequency and time axes.

    The data is stored natively in the precision requested when the spectrogram was
    computed (the ``dtype`` argument of the ``compute_*`` functions): either
    ``float64`` (default) or ``float32``. Use :attr:`dtype` to inspect it.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """Get the spectrogram data as a 2D NumPy array with shape (n_bins, n_frames).

        The element type is ``float32`` or ``float64`` depending on the ``dtype``
        requested at compute time (see :attr:`dtype`).
        """
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Get the frequency axis values (Hz or scale-specific units)."""
        ...

    @property
    def times(self) -> list[float]:
        """Get the time axis values in seconds."""
        ...

    @property
    def n_bins(self) -> int:
        """Get the number of frequency bins."""
        ...

    @property
    def n_frames(self) -> int:
        """Get the number of time frames."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Get the shape of the spectrogram as (n_bins, n_frames)."""
        ...

    def frequency_range(self) -> tuple[float, float]:
        """Get the frequency range as (f_min, f_max) in Hz or scale-specific units."""
        ...

    def duration(self) -> float:
        """Get the total duration in seconds."""
        ...

    def db_range(self) -> Optional[tuple[float, float]]:
        """Get the decibel range if applicable.

        :return: Optional tuple (min_db, max_db) for decibel-scaled spectrograms, None otherwise
        """
        ...

    def __len__(self) -> int:
        """Get the number of time frames (length of the spectrogram)."""
        ...

    def __getitem__(self, key: Any, /) -> npt.NDArray[np.float64]:
        """Get a specific frame or slice of the spectrogram.

        :param key: Frame index or slice
        :return: 1D array for single frame or 2D array for slice
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.float64]:
        """Convert the spectrogram to a NumPy array.

        :param dtype: Desired data type (default: the spectrogram's own dtype)
        :return: Spectrogram data as a NumPy array of specified dtype
        """
        ...

    @property
    def T(self) -> npt.NDArray[np.float64]:
        """Get the transpose of the spectrogram data.

        Returns a transposed 2D NumPy array with shape (n_frames, n_bins).
        This matches NumPy's .T property behavior for array transposition.

        :return: Transposed spectrogram data as a NumPy array
        """
        ...

    @property
    def params(self) -> SpectrogramParams:
        """Get the computation parameters."""
        ...

    def astype(self, dtype: DTypeLike) -> npt.NDArray:
        """Cast the spectrogram data to a different data type.

        :param dtype: Desired data type (e.g., np.float32, np.float64)
        :return: Spectrogram data as a NumPy array of specified dtype
        """
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the device type and device ID for DLPack protocol.

        Returns (1, 0) for CPU device.

        :return: Tuple of (device_type, device_id)
        """
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the spectrogram data as a DLPack capsule for  tensor exchange.

        This method implements the DLPack protocol, enabling efficient data sharing with
        deep learning frameworks like PyTorch, JAX, and TensorFlow without copying data.

        :param stream: Must be None for CPU tensors
        :param max_version: Maximum DLPack version supported by the consumer
        :param dl_device: Target device (device_type, device_id). Must be (1, 0) for CPU
        :param copy: If True, create a copy of the data
        :return: A DLPack capsule containing the tensor data
        :raises BufferError: If parameters are invalid for CPU tensors
        """
        ...

# ============================================================================
# Planner and Plan Classes
# ============================================================================

@final
class SpectrogramPlanner:
    """Spectrogram planner for creating reusable computation plans.

    Creating a plan is more expensive than a single computation, but plans can be
    reused for multiple signals with the same parameters, providing significant
    performance benefits for batch processing.
    """

    def __new__(cls) -> SpectrogramPlanner: ...
    def linear_power_plan(
        self, params: SpectrogramParams, dtype: str = "float64"
    ) -> LinearPowerPlan:
        """Create a plan for computing linear power spectrograms.
        :param params: Spectrogram parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: LinearPowerPlan
        """
        ...

    def linear_magnitude_plan(
        self, params: SpectrogramParams, dtype: str = "float64"
    ) -> LinearMagnitudePlan:
        """Create a plan for computing linear magnitude spectrograms.

        :param params: Spectrogram parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: LinearMagnitudePlan
        """
        ...

    def linear_db_plan(
        self,
        params: SpectrogramParams,
        db_params: LogParams,
        dtype: str = "float64",
    ) -> LinearDbPlan:
        """Create a plan for computing linear decibel spectrograms.
        :param params: Spectrogram parameters
        :param db_params: Decibel conversion parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)
        :return: LinearDbPlan
        """
        ...

    def mel_power_plan(
        self, params: SpectrogramParams, mel_params: MelParams, dtype: str = "float64"
    ) -> MelPowerPlan:
        """Create a plan for computing mel power spectrograms.

        :param params: Spectrogram parameters
        :param mel_params: Mel filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: MelPowerPlan
        """
        ...

    def mel_magnitude_plan(
        self, params: SpectrogramParams, mel_params: MelParams, dtype: str = "float64"
    ) -> MelMagnitudePlan:
        """Create a plan for computing mel magnitude spectrograms.

        :param params: Spectrogram parameters
        :param mel_params: Mel filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: MelMagnitudePlan
        """
        ...

    def mel_db_plan(
        self,
        params: SpectrogramParams,
        mel_params: MelParams,
        db_params: LogParams,
        dtype: str = "float64",
    ) -> MelDbPlan:
        """Create a plan for computing mel decibel spectrograms.

        :param params: Spectrogram parameters
        :param mel_params: Mel filterbank parameters
        :param db_params: Decibel conversion parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: MelDbPlan
        """
        ...

    def erb_power_plan(
        self, params: SpectrogramParams, erb_params: ErbParams, dtype: str = "float64"
    ) -> ErbPowerPlan:
        """Create a plan for computing ERB power spectrograms.
        :param params: Spectrogram parameters
        :param erb_params: ERB filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: ErbPowerPlan
        """
        ...

    def erb_magnitude_plan(
        self, params: SpectrogramParams, erb_params: ErbParams, dtype: str = "float64"
    ) -> ErbMagnitudePlan:
        """Create a plan for computing ERB magnitude spectrograms.

        :param params: Spectrogram parameters
        :param erb_params: ERB filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: ErbMagnitudePlan
        """
        ...

    def erb_db_plan(
        self,
        params: SpectrogramParams,
        erb_params: ErbParams,
        db_params: LogParams,
        dtype: str = "float64",
    ) -> ErbDbPlan:
        """Create a plan for computing ERB decibel spectrograms.

        :param params: Spectrogram parameters
        :param erb_params: ERB filterbank parameters
        :param db_params: Decibel conversion parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: ErbDbPlan
        """
        ...

    def loghz_power_plan(
        self,
        params: SpectrogramParams,
        loghz_params: LogHzParams,
        dtype: str = "float64",
    ) -> LogHzPowerPlan:
        """Create a plan for computing logarithmic Hz power spectrograms.

        :param params: Spectrogram parameters
        :param loghz_params: Logarithmic Hz filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: LogHzPowerPlan
        """
        ...

    def loghz_magnitude_plan(
        self,
        params: SpectrogramParams,
        loghz_params: LogHzParams,
        dtype: str = "float64",
    ) -> LogHzMagnitudePlan:
        """Create a plan for computing logarithmic Hz magnitude spectrograms.

        :param params: Spectrogram parameters
        :param loghz_params: Logarithmic Hz filterbank parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: LogHzMagnitudePlan
        """
        ...

    def loghz_db_plan(
        self,
        params: SpectrogramParams,
        loghz_params: LogHzParams,
        db_params: LogParams,
        dtype: str = "float64",
    ) -> LogHzDbPlan:
        """Create a plan for computing logarithmic Hz decibel spectrograms.

        :param params: Spectrogram parameters
        :param loghz_params: Logarithmic Hz filterbank parameters
        :param db_params: Decibel conversion parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: LogHzDbPlan
        """
        ...

    def cqt_power_plan(
        self, params: SpectrogramParams, cqt_params: CqtParams, dtype: str = "float64"
    ) -> CqtPowerPlan:
        """Create a plan for computing CQT power spectrograms.

        :param params: Spectrogram parameters
        :param cqt_params: CQT parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: CqtPowerPlan
        """
        ...

    def cqt_magnitude_plan(
        self, params: SpectrogramParams, cqt_params: CqtParams, dtype: str = "float64"
    ) -> CqtMagnitudePlan:
        """Create a plan for computing CQT magnitude spectrograms.

        :param params: Spectrogram parameters
        :param cqt_params: CQT parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: CqtMagnitudePlan
        """
        ...

    def cqt_db_plan(
        self,
        params: SpectrogramParams,
        cqt_params: CqtParams,
        db_params: LogParams,
        dtype: str = "float64",
    ) -> CqtDbPlan:
        """Create a plan for computing CQT decibel spectrograms.

        :param params: Spectrogram parameters
        :param cqt_params: CQT parameters
        :param db_params: Decibel conversion parameters
        :param dtype: Output precision, ``"float32"`` or ``"float64"`` (default)

        :return: CqtDbPlan
        """
        ...

@final
class LinearPowerPlan:
    """Plan for computing linear power spectrograms."""

    @property
    def dtype(self) -> str:
        """The NumPy dtype the plan computes in (``"float32"`` / ``"float64"``).

        ``compute(...).data`` and ``compute_frame(...)`` follow this precision.
        """
        ...

    def compute(self, samples: ArrayLike) -> Spectrogram:
        """Compute a spectrogram from audio samples.

        :param samples: Audio samples as a 1D NumPy array
        :return: Computed spectrogram (``.data`` follows the plan's ``dtype``)
        """
        ...

    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray:
        """Compute a single frame of the spectrogram.

        :param samples: Audio samples as a 1D NumPy array
        :param frame_idx: Frame index to compute
        :return: 1D array containing the frame data (in the plan's precision)
        """
        ...

    def output_shape(self, signal_length: int) -> tuple[int, int]:
        """Get the output shape for a given signal length.

        :param signal_length: Length of input signal
        :return: tuple (n_bins, n_frames)
        """
        ...

@final
class LinearMagnitudePlan:
    """Plan for computing linear magnitude spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class LinearDbPlan:
    """Plan for computing linear decibel spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram:
        """
        Compute a linear decibel spectrogram from audio samples.

        :param samples: Audio samples as a 1D NumPy array
        :return: Computed spectrogram in decibels
        """
        ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray:
        """
        Compute a single frame of the linear decibel spectrogram.

        :param samples: Audio samples as a 1D NumPy array
        :param frame_idx: Frame index to compute

        :return: 1D array containing the frame data
        """
        ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class MelPowerPlan:
    """Plan for computing mel power spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram:
        """
        Compute a mel power spectrogram from audio samples.

        :param samples: Audio samples as a 1D NumPy array

        :return: Computed mel power spectrogram
        """
        ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray:
        """
        Compute a single frame of the mel power spectrogram.

        :param samples: Audio samples as a 1D NumPy array
        :param frame_idx: Frame index to compute
        :return: 1D array containing the frame data
        """
        ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class MelMagnitudePlan:
    """Plan for computing mel magnitude spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class MelDbPlan:
    """Plan for computing mel decibel spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class ErbPowerPlan:
    """Plan for computing ERB power spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class ErbMagnitudePlan:
    """Plan for computing ERB magnitude spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class ErbDbPlan:
    """Plan for computing ERB decibel spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class LogHzPowerPlan:
    """Plan for computing logarithmic Hz power spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class LogHzMagnitudePlan:
    """Plan for computing logarithmic Hz magnitude spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class LogHzDbPlan:
    """Plan for computing logarithmic Hz decibel spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class CqtPowerPlan:
    """Plan for computing CQT power spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class CqtMagnitudePlan:
    """Plan for computing CQT magnitude spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

@final
class CqtDbPlan:
    """Plan for computing CQT decibel spectrograms."""

    @property
    def dtype(self) -> str: ...
    def compute(self, samples: ArrayLike) -> Spectrogram: ...
    def compute_frame(self, samples: ArrayLike, frame_idx: int) -> npt.NDArray: ...
    def output_shape(self, signal_length: int) -> tuple[int, int]: ...

# ============================================================================
# Spectrogram Compute Functions
# ============================================================================

def compute_linear_power_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a linear power spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with linear frequency scale and power amplitude scale
    """
    ...

def compute_linear_magnitude_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a linear magnitude spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with linear frequency scale and magnitude amplitude scale
    """
    ...

def compute_linear_db_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a linear decibel spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with linear frequency scale and decibel amplitude scale
    """
    ...

def compute_mel_power_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    mel_params: MelParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a mel power spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param mel_params: Mel filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with mel frequency scale and power amplitude scale
    """
    ...

def compute_mel_magnitude_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    mel_params: MelParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a mel magnitude spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param mel_params: Mel filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with mel frequency scale and magnitude amplitude scale
    """
    ...

def compute_mel_db_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    mel_params: MelParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a mel decibel spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param mel_params: Mel filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with mel frequency scale and decibel amplitude scale
    """
    ...

def compute_erb_power_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    erb_params: ErbParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute an ERB power spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param erb_params: ERB filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with ERB frequency scale and power amplitude scale
    """
    ...

def compute_erb_magnitude_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    erb_params: ErbParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute an ERB magnitude spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param erb_params: ERB filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with ERB frequency scale and magnitude amplitude scale
    """
    ...

def compute_erb_db_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    erb_params: ErbParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute an ERB decibel spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param erb_params: ERB filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with ERB frequency scale and decibel amplitude scale
    """
    ...

def compute_loghz_power_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    loghz_params: LogHzParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a logarithmic Hz power spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param loghz_params: LogHz filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with logarithmic Hz frequency scale and power amplitude scale
    """
    ...

def compute_loghz_magnitude_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    loghz_params: LogHzParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a logarithmic Hz magnitude spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param loghz_params: LogHz filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with logarithmic Hz frequency scale and magnitude amplitude scale
    """
    ...

def compute_loghz_db_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    loghz_params: LogHzParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a logarithmic Hz decibel spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param loghz_params: LogHz filterbank parameters
    :param db: Optional decibel scaling parameters
    :return: Spectrogram with logarithmic Hz frequency scale and decibel amplitude scale
    """
    ...

def compute_cqt_power_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    cqt_params: CqtParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a Constant-Q Transform power spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param cqt_params: CQT parameters
    :param db: Optional decibel scaling parameters
    :return: CQT spectrogram with power amplitude scale
    """
    ...

def compute_cqt_magnitude_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    cqt_params: CqtParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a Constant-Q Transform magnitude spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param cqt_params: CQT parameters
    :param db: Optional decibel scaling parameters
    :return: CQT spectrogram with magnitude amplitude scale
    """
    ...

def compute_cqt_db_spectrogram(
    samples: ArrayLike,
    params: SpectrogramParams,
    cqt_params: CqtParams,
    db: Optional[LogParams] = None,
    dtype: str = "float64",
) -> Spectrogram:
    """Compute a Constant-Q Transform decibel spectrogram.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param cqt_params: CQT parameters
    :param db: Optional decibel scaling parameters
    :return: CQT spectrogram with decibel amplitude scale
    """
    ...

@final
class ItdSpectrogram:
    """Interaural Time Difference (ITD) spectrogram result.

    Carries the ITD matrix (in seconds) as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the frequency/time axes
    and the parameters used to compute it. Array-compatible via ``__array__`` /
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """ITD matrix (seconds) as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins (rows)."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames (columns)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix as (n_bins, n_frames)."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Frequency axis values in Hz."""
        ...

    @property
    def times(self) -> list[float]:
        """Time axis values in seconds."""
        ...

    def frequency_range(self) -> tuple[float, float]:
        """Frequency range as (f_min, f_max) in Hz."""
        ...

    def duration(self) -> float:
        """Total duration spanned by the time axis in seconds."""
        ...

    @property
    def params(self) -> ITDSpectrogramParams:
        """The ITDSpectrogramParams used to compute this spectrogram."""
        ...

    def histogram(
        self,
        num_bins: Optional[int] = None,
        delay_range: Optional[tuple[float, float]] = None,
        energy_weighted: bool = False,
        normalize: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Compute a 2D float64 histogram of ITD values over time.

        :param num_bins: Number of histogram bins (default: 400)
        :param delay_range: Delay range in seconds as (min, max) (default: (-0.00088, 0.00088))
        :param energy_weighted: Weight by energy if True
        :param normalize: Normalize each time frame to sum to 1 if True
        :return: 2D float64 array of shape (num_bins, n_frames)
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the ITD data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the ITD data as a DLPack capsule for tensor exchange."""
        ...

def compute_itd_spectrogram(
    audio: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: ITDSpectrogramParams,
    dtype: str = "float64",
) -> ItdSpectrogram:
    """Compute an interaural time difference (ITD) spectrogram.

    :param audio: List of two 1D NumPy arrays containing the left and right channel audio samples
    :param params: ITD spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: ITD spectrogram as a 2D NumPy array (n_bins x n_frames)
    """
    ...

def compute_itd_spectrogram_diff(
    reference: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    test: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: ITDSpectrogramParams,
    dtype: str = "float64",
) -> tuple[npt.NDArray[np.float64], float, float]:
    """Compute the difference between two ITD spectrograms.

    :param reference: List of two 1D NumPy arrays containing the left and right channel audio samples for the reference signal
    :param test: List of two 1D NumPy arrays containing the left and right channel audio samples for the test signal
    :param params: ITD spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it (the scalar tuple elements are always Python floats)
    :return: Tuple containing the ITD difference spectrogram, mean difference in degrees, and mean difference in ITD
    """
    ...

# ============================================================================
# IPD (Interaural Phase Difference) Spectrogram
# ============================================================================

@final
class IPDSpectrogramParams:
    """IPD (Interaural Phase Difference) spectrogram parameters."""

    def __new__(
        cls,
        spectrogram_params: SpectrogramParams,
        start_freq: float = 50.0,
        end_freq: float = 620.0,
        wrapped: bool = False,
    ) -> IPDSpectrogramParams:
        """Create IPD spectrogram parameters.

        :param spectrogram_params: Base spectrogram parameters for STFT configuration
        :param start_freq: Minimum frequency in Hz for IPD analysis
        :param end_freq: Maximum frequency in Hz for IPD analysis
        :param wrapped: Whether to wrap phase differences to [-π, π]
        :raises ValueError: If a frequency is not positive and finite, ``start_freq >= end_freq``,
            ``end_freq`` is above Nyquist, or both frequencies round to the same STFT bin
        """
        ...

    @property
    def spectrogram_params(self) -> SpectrogramParams:
        """Base spectrogram parameters."""
        ...

    @property
    def start_freq(self) -> float:
        """Minimum frequency in Hz for IPD analysis."""
        ...

    @property
    def end_freq(self) -> float:
        """Maximum frequency in Hz for IPD analysis."""
        ...

    @property
    def wrapped(self) -> bool:
        """Whether phase differences are wrapped to [-π, π]."""
        ...

@final
class IpdSpectrogram:
    """Interaural Phase Difference (IPD) spectrogram result.

    Carries the IPD matrix (in radians) as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the frequency/time axes
    and the parameters used to compute it. Array-compatible via ``__array__`` /
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """IPD matrix (radians) as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins (rows)."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames (columns)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix as (n_bins, n_frames)."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Frequency axis values in Hz."""
        ...

    @property
    def times(self) -> list[float]:
        """Time axis values in seconds."""
        ...

    def frequency_range(self) -> tuple[float, float]:
        """Frequency range as (f_min, f_max) in Hz."""
        ...

    def duration(self) -> float:
        """Total duration spanned by the time axis in seconds."""
        ...

    @property
    def params(self) -> IPDSpectrogramParams:
        """The IPDSpectrogramParams used to compute this spectrogram."""
        ...

    def histogram(
        self,
        num_bins: Optional[int] = None,
        phase_range: Optional[tuple[float, float]] = None,
        energy_weighted: bool = False,
        normalize: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Compute a 2D float64 histogram of IPD values over time.

        :param num_bins: Number of histogram bins (default: 400)
        :param phase_range: Phase range in radians as (min, max) (default: (-pi, pi))
        :param energy_weighted: Weight by energy if True
        :param normalize: Normalize each time frame to sum to 1 if True
        :return: 2D float64 array of shape (num_bins, n_frames)
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the IPD data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the IPD data as a DLPack capsule for tensor exchange."""
        ...

def compute_ipd_spectrogram(
    audio: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: IPDSpectrogramParams,
    dtype: str = "float64",
) -> IpdSpectrogram:
    """Compute an interaural phase difference (IPD) spectrogram.

    :param audio: List of two 1D NumPy arrays containing the left and right channel audio samples
    :param params: IPD spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: IPD spectrogram as a 2D NumPy array (n_bins x n_frames) in radians
    """
    ...

# ============================================================================
# ILD (Interaural Level Difference) Spectrogram
# ============================================================================

@final
class ILDSpectrogramParams:
    """ILD (Interaural Level Difference) spectrogram parameters."""

    def __new__(
        cls,
        spectrogram_params: SpectrogramParams,
        start_freq: float = 1700.0,
        end_freq: float = 4600.0,
    ) -> ILDSpectrogramParams:
        """Create ILD spectrogram parameters.

        :param spectrogram_params: Base spectrogram parameters for STFT configuration
        :param start_freq: Minimum frequency in Hz for ILD analysis
        :param end_freq: Maximum frequency in Hz for ILD analysis
        :raises ValueError: If a frequency is not positive and finite, ``start_freq >= end_freq``,
            ``end_freq`` is above Nyquist, or both frequencies round to the same STFT bin
        """
        ...

    @property
    def spectrogram_params(self) -> SpectrogramParams:
        """Base spectrogram parameters."""
        ...

    @property
    def start_freq(self) -> float:
        """Minimum frequency in Hz for ILD analysis."""
        ...

    @property
    def end_freq(self) -> float:
        """Maximum frequency in Hz for ILD analysis."""
        ...

@final
class IldSpectrogram:
    """Interaural Level Difference (ILD) spectrogram result.

    Carries the ILD matrix (in dB) as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the frequency/time axes
    and the parameters used to compute it. Array-compatible via ``__array__`` /
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """ILD matrix (dB) as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins (rows)."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames (columns)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix as (n_bins, n_frames)."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Frequency axis values in Hz."""
        ...

    @property
    def times(self) -> list[float]:
        """Time axis values in seconds."""
        ...

    def frequency_range(self) -> tuple[float, float]:
        """Frequency range as (f_min, f_max) in Hz."""
        ...

    def duration(self) -> float:
        """Total duration spanned by the time axis in seconds."""
        ...

    @property
    def params(self) -> ILDSpectrogramParams:
        """The ILDSpectrogramParams used to compute this spectrogram."""
        ...

    def histogram(
        self,
        num_bins: Optional[int] = None,
        db_range: Optional[tuple[float, float]] = None,
        exponent: Optional[int] = None,
        energy_weighted: bool = False,
        normalize: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Compute a 2D float64 histogram of ILD values over time.

        :param num_bins: Number of histogram bins (default: 400)
        :param db_range: dB range as (min, max) (default: (-24, 24))
        :param exponent: Power to raise histogram values to (default: 3)
        :param energy_weighted: Weight by energy if True
        :param normalize: Normalize each time frame to sum to 1 if True
        :return: 2D float64 array of shape (num_bins, n_frames)
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the ILD data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the ILD data as a DLPack capsule for tensor exchange."""
        ...

def compute_ild_spectrogram(
    audio: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: ILDSpectrogramParams,
    dtype: str = "float64",
) -> IldSpectrogram:
    """Compute an interaural level difference (ILD) spectrogram in dB.

    :param audio: List of two 1D NumPy arrays containing the left and right channel audio samples
    :param params: ILD spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: ILD spectrogram as a 2D NumPy array (n_bins x n_frames) in dB
    """
    ...

# ============================================================================
# ILR (Interaural Level Ratio) Spectrogram
# ============================================================================

@final
class ILRSpectrogramParams:
    """ILR (Interaural Level Ratio) spectrogram parameters."""

    def __new__(
        cls,
        spectrogram_params: SpectrogramParams,
        start_freq: float = 1700.0,
        end_freq: float = 4600.0,
    ) -> ILRSpectrogramParams:
        """Create ILR spectrogram parameters.

        :param spectrogram_params: Base spectrogram parameters for STFT configuration
        :param start_freq: Minimum frequency in Hz for ILR analysis
        :param end_freq: Maximum frequency in Hz for ILR analysis
        :raises ValueError: If a frequency is not positive and finite, ``start_freq >= end_freq``,
            ``end_freq`` is above Nyquist, or both frequencies round to the same STFT bin
        """
        ...

    @property
    def spectrogram_params(self) -> SpectrogramParams:
        """Base spectrogram parameters."""
        ...

    @property
    def start_freq(self) -> float:
        """Minimum frequency in Hz for ILR analysis."""
        ...

    @property
    def end_freq(self) -> float:
        """Maximum frequency in Hz for ILR analysis."""
        ...

@final
class IlrSpectrogram:
    """Interaural Level Ratio (ILR) spectrogram result.

    Carries the ILR matrix (range [-1, 1]) as a native-precision NumPy array
    (``float32`` or ``float64``, see :attr:`dtype`) plus the frequency/time axes
    and the parameters used to compute it. Array-compatible via ``__array__`` /
    ``__dlpack__``.
    """

    @property
    def data(self) -> npt.NDArray[np.floating]:
        """ILR matrix as a 2D array of shape (n_bins, n_frames)."""
        ...

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the stored data: ``"float32"`` or ``"float64"``."""
        ...

    @property
    def n_bins(self) -> int:
        """Number of frequency bins (rows)."""
        ...

    @property
    def n_frames(self) -> int:
        """Number of time frames (columns)."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix as (n_bins, n_frames)."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Frequency axis values in Hz."""
        ...

    @property
    def times(self) -> list[float]:
        """Time axis values in seconds."""
        ...

    def frequency_range(self) -> tuple[float, float]:
        """Frequency range as (f_min, f_max) in Hz."""
        ...

    def duration(self) -> float:
        """Total duration spanned by the time axis in seconds."""
        ...

    @property
    def params(self) -> ILRSpectrogramParams:
        """The ILRSpectrogramParams used to compute this spectrogram."""
        ...

    def histogram(
        self,
        num_bins: Optional[int] = None,
        ratio_range: Optional[tuple[float, float]] = None,
        exponent: Optional[int] = None,
        energy_weighted: bool = False,
        normalize: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Compute a 2D float64 histogram of ILR values over time.

        :param num_bins: Number of histogram bins (default: 400)
        :param ratio_range: Ratio range as (min, max) (default: (-1, 1))
        :param exponent: Power to raise histogram values to (default: 3)
        :param energy_weighted: Weight by energy if True
        :param normalize: Normalize each time frame to sum to 1 if True
        :return: 2D float64 array of shape (num_bins, n_frames)
        """
        ...

    def __array__(self, dtype: Optional[DTypeLike] = None) -> npt.NDArray[np.floating]:
        """Return the ILR data as a NumPy array."""
        ...

    @staticmethod
    def __dlpack_device__() -> tuple[int, int]:
        """Return the DLPack device tuple (1, 0) for CPU."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Optional[int] = None,
        max_version: Optional[tuple[int, int]] = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        """Export the ILR data as a DLPack capsule for tensor exchange."""
        ...

def compute_ilr_spectrogram(
    audio: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: ILRSpectrogramParams,
    dtype: str = "float64",
) -> IlrSpectrogram:
    """Compute an interaural level ratio (ILR) spectrogram.

    Returns values in range [-1, 1] where:
    - Negative values indicate right channel is louder
    - Positive values indicate left channel is louder

    :param audio: List of two 1D NumPy arrays containing the left and right channel audio samples
    :param params: ILR spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: ILR spectrogram as a 2D NumPy array (n_bins x n_frames)
    """
    ...

def compute_ilr_spectrogram_diff(
    reference: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    test: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    params: ILRSpectrogramParams,
    dtype: str = "float64",
) -> tuple[npt.NDArray[np.float64], float]:
    """Compute the difference between two ILR spectrograms.

    :param reference: List of two 1D NumPy arrays containing the left and right channel audio samples for the reference signal
    :param test: List of two 1D NumPy arrays containing the left and right channel audio samples for the test signal
    :param params: ILR spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it (the scalar tuple element is always a Python float)
    :return: Tuple containing the ILR difference array and mean absolute difference
    """
    ...


# ============================================================================
# MDCT (Modified Discrete Cosine Transform)
# ============================================================================

@final
class MdctParams:
    """Parameters for MDCT/IMDCT computation.

    The MDCT maps a 2N-sample overlapping window to N real-valued coefficients.
    With a sine window and 50% hop, MDCT + IMDCT achieves perfect reconstruction.
    """

    def __new__(cls, window_size: int, hop_size: int, window: WindowType) -> MdctParams:
        """Create MDCT parameters.

        :param window_size: Total window size (2N). Must be even and >= 4.
        :param hop_size: Hop size between frames.
        :param window: Window function.
        :raises ValueError: If window_size is odd, < 4, or hop_size is 0.
        """
        ...

    @classmethod
    def sine_window(cls, window_size: int) -> "MdctParams":
        """Create parameters with a sine window and 50% hop for perfect reconstruction.

        :param window_size: Total window size (2N). Must be even and >= 4.
        :raises ValueError: If window_size is odd or < 4.
        """
        ...

    @property
    def window_size(self) -> int:
        """Total window size (= 2N)."""
        ...

    @property
    def hop_size(self) -> int:
        """Hop size between consecutive frames."""
        ...

    @property
    def n_coefficients(self) -> int:
        """Number of MDCT coefficients per frame (= window_size // 2)."""
        ...

def mdct(
    samples: ArrayLike,
    params: MdctParams,
    dtype: str = "float64",
) -> npt.NDArray[np.float64]:
    """Compute the MDCT of an audio signal.

    :param samples: 1D array of real audio samples. Length must be >= window_size.
    :param params: MDCT parameters.
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: 2D array of shape (N, n_frames) where N = window_size // 2.
    :raises ValueError: If samples is too short or parameters are invalid.
    """
    ...

def imdct(
    coefficients: npt.NDArray[np.float64],
    params: MdctParams,
    original_length: Optional[int] = None,
    dtype: str = "float64",
) -> npt.NDArray[np.float64]:
    """Compute the IMDCT (inverse MDCT) from MDCT coefficients.

    :param coefficients: 2D array of shape (N, n_frames) as from mdct.
    :param params: MDCT parameters (must match those used for analysis).
    :param original_length: If provided, output is truncated to this length.
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: 1D array of reconstructed audio samples.
    :raises ValueError: If coefficients shape doesn't match params.
    """
    ...

# ============================================================================
# Additional Compute Functions
# ============================================================================

def compute_chromagram(
    samples: ArrayLike,
    stft_params: StftParams,
    sample_rate: float,
    chroma_params: ChromaParams,
    dtype: str = "float64",
) -> Chromagram:
    """Compute a chromagram (pitch class profile).

    :param samples: Audio samples as a 1D NumPy array
    :param stft_params: STFT parameters
    :param sample_rate: Sample rate in Hz
    :param chroma_params: Chromagram parameters
    :param dtype: Output precision, "float64" (default) or "float32"
    :return: A :class:`Chromagram` whose ``.data`` is a 2D NumPy array (12 x n_frames), float64 or float32
    """
    ...

def compute_mfcc(
    samples: ArrayLike,
    stft_params: StftParams,
    sample_rate: float,
    n_mels: int,
    mfcc_params: MfccParams,
    dtype: str = "float64",
) -> Mfcc:
    """Compute MFCCs (Mel-Frequency Cepstral Coefficients).

    :param samples: Audio samples as a 1D NumPy array
    :param stft_params: STFT parameters
    :param sample_rate: Sample rate in Hz
    :param n_mels: Number of mel bands
    :param mfcc_params: MFCC parameters
    :param dtype: Output precision, "float64" (default) or "float32"
    :return: An :class:`Mfcc` whose ``.data`` is a 2D NumPy array (n_mfcc x n_frames), float64 or float32
    """
    ...

def compute_stft(
    samples: ArrayLike, params: SpectrogramParams, dtype: str = "float64"
) -> StftResult:
    """Compute the raw STFT (Short-Time Fourier Transform).

    Returns the complex-valued STFT matrix before any frequency mapping or amplitude scaling.

    :param samples: Audio samples as a 1D NumPy array
    :param params: Spectrogram parameters
    :param dtype: Output precision, "float64" (default) or "float32"; the returned complex array is complex128 or complex64 to match
    :return: A :class:`StftResult` whose ``.data`` is a complex 2D NumPy array (n_fft/2+1 x n_frames), complex128 or complex64
    """
    ...

# ============================================================================
# FFT Functions
# ============================================================================

def compute_fft(
    samples: ArrayLike, n_fft: Optional[int] = None, dtype: str = "float64"
) -> npt.NDArray[np.complex128]:
    """Compute the real-to-complex FFT of a signal.

    Computes the FFT of a real-valued signal, returning only positive frequencies
    (exploiting Hermitian symmetry).

    :param samples: Audio samples as a 1D NumPy array (length must equal n_fft)
    :param n_fft: FFT size (defaults to the input length)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned complex array is complex128 or complex64 to match
    :return: Complex FFT as a 1D NumPy array with length n_fft/2+1, complex128 or complex64
    :raises DimensionMismatchError: If samples length doesn't equal n_fft
    """
    ...

def compute_rfft(
    samples: ArrayLike, n_fft: int, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Compute the magnitude spectrum of a signal, zero-padding or truncating to n_fft samples.

    Computes the FFT magnitude (|X[k]|) for positive frequencies only.

    :param samples: Audio samples as a 1D NumPy array
    :param n_fft: FFT size (input is zero-padded or truncated to this length)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Magnitude spectrum as a 1D NumPy array with length n_fft/2+1
    :raises ValueError: If n_fft is zero
    """
    ...

def compute_irfft(
    spectrum: ArrayLike, n_fft: int, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Compute the inverse real FFT (complex to real).

    Converts a complex frequency-domain representation back to real time-domain samples.
    Expects only positive frequencies (Hermitian symmetry is assumed).

    :param spectrum: Complex frequency spectrum as a 1D NumPy array (length must equal n_fft/2+1)
    :param n_fft: FFT size (determines output length)
    :param dtype: Output precision, "float64" (default) or "float32"; the input is read as complex128 or complex64 to match, and the returned array dtype follows it
    :return: Real time-domain signal as a 1D NumPy array with length n_fft
    :raises DimensionMismatchError: If spectrum length doesn't equal n_fft/2+1
    """
    ...

def compute_power_spectrum(
    samples: ArrayLike, n_fft: int, window: Optional[WindowType] = None, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Compute the power spectrum of a signal (|X|²).

    Applies an optional window function and computes the power spectrum via FFT.
    Returns only positive frequencies.

    :param samples: Audio samples as a 1D NumPy array (length must equal n_fft)
    :param n_fft: FFT size
    :param window: Optional window function (None for rectangular window)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Power spectrum as a 1D NumPy array with length n_fft/2+1
    :raises DimensionMismatchError: If samples length doesn't equal n_fft
    """
    ...

def compute_magnitude_spectrum(
    samples: ArrayLike, n_fft: int, window: Optional[WindowType] = None, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Compute the magnitude spectrum of a signal (|X|).

    Applies an optional window function and computes the magnitude spectrum via FFT.
    Returns only positive frequencies.

    :param samples: Audio samples as a 1D NumPy array (length must equal n_fft)
    :param n_fft: FFT size
    :param window: Optional window function (None for rectangular window)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Magnitude spectrum as a 1D NumPy array with length n_fft/2+1
    :raises DimensionMismatchError: If samples length doesn't equal n_fft
    """
    ...

def compute_istft(
    stft_matrix: ArrayLike,
    n_fft: int,
    hop_size: int,
    window: WindowType,
    center: bool = True,
    dtype: str = "float64",
) -> npt.NDArray[np.float64]:
    """Compute the inverse STFT (Short-Time Fourier Transform).

    Reconstructs a time-domain signal from its STFT using overlap-add synthesis.

    :param stft_matrix: Complex STFT as a 2D NumPy array (n_fft/2+1 x n_frames)
    :param n_fft: FFT size
    :param hop_size: Number of samples between successive frames (must match forward STFT)
    :param window: Window function to apply (should match forward STFT window)
    :param center: If true, assume the forward STFT was centered (must match forward STFT)
    :param dtype: Output precision, "float64" (default) or "float32"; the input is read as complex128 or complex64 to match, and the returned array dtype follows it
    :return: Reconstructed time-domain signal as a 1D NumPy array
    :raises DimensionMismatchError: If STFT matrix shape doesn't match parameters
    """
    ...

# ============================================================================
# 2D FFT Functions
# ============================================================================

def fft2d(data: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.complex64]:
    """Compute 2D FFT of a real-valued 2D array.

    :param data: Input 2D array (e.g., image) with shape (nrows, ncols)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned complex array is complex128 or complex64 to match
    :return: Complex 2D array with shape (nrows, ncols/2 + 1) due to Hermitian symmetry
    """
    ...

def ifft2d(
    spectrum: ArrayLike, output_ncols: int, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Compute inverse 2D FFT from frequency domain back to spatial domain.

    :param spectrum: Complex frequency array with shape (nrows, ncols/2 + 1)
    :param output_ncols: Number of columns in the output (must match original image width)
    :param dtype: Output precision, "float64" (default) or "float32"; the input is read as complex128 or complex64 to match, and the returned array dtype follows it
    :return: Real 2D array with shape (nrows, output_ncols)
    """
    ...

def power_spectrum_2d(data: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Compute 2D power spectrum (squared magnitude).

    :param data: Input 2D array with shape (nrows, ncols)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Power spectrum with shape (nrows, ncols/2 + 1)
    """
    ...

def magnitude_spectrum_2d(data: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Compute 2D magnitude spectrum.

    :param data: Input 2D array with shape (nrows, ncols)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Magnitude spectrum with shape (nrows, ncols/2 + 1)
    """
    ...

def fftshift(arr: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Shift zero-frequency component to center.

    :param arr: Input 2D array
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Shifted array with DC component at center
    """
    ...

def ifftshift(arr: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Inverse of fftshift - shift center back to corners.

    :param arr: Input 2D array
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Shifted array with DC component at corners
    """
    ...

def fftfreq(n: int, d: float = 1.0, dtype: str = "float64") -> npt.NDArray[np.floating]:
    """Compute FFT frequency bins for a given sample spacing.

    Returns the frequency bin centers for a DFT of length n with sample
    spacing d. This is useful for labeling FFT output axes.

    :param n: Number of samples/bins
    :param d: Sample spacing (inverse of sampling rate)
    :param dtype: Output precision, "float64" (default) or "float32"
    :return: Frequency values for each bin, float64 or float32
    """
    ...

def rfftfreq(n: int, d: float = 1.0, dtype: str = "float64") -> npt.NDArray[np.floating]:
    """Compute FFT frequency bins for real FFT (rfft).

    Returns the frequency bin centers for a real-to-complex FFT of length n
    with sample spacing d. Only positive frequencies are returned since
    rfft exploits Hermitian symmetry.

    :param n: Number of samples in the input signal
    :param d: Sample spacing (inverse of sampling rate)
    :param dtype: Output precision, "float64" (default) or "float32"
    :return: Positive frequency values, float64 or float32
    """
    ...

def fftshift_1d(arr: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Shift zero-frequency component to center for 1D arrays.

    :param arr: Input 1D array
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Shifted array with DC component at center
    """
    ...

def ifftshift_1d(arr: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Inverse of fftshift_1d — shift center back to index 0 for 1D arrays.

    :param arr: Input 1D array
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Shifted array with DC component at index 0
    """
    ...

# ============================================================================
# Image Processing Functions
# ============================================================================

def gaussian_kernel_2d(
    size: int, sigma: float, dtype: str = "float64"
) -> npt.NDArray[np.floating]:
    """Create 2D Gaussian kernel for blurring.

    :param size: Kernel size (must be odd, e.g., 3, 5, 7, 9)
    :param sigma: Standard deviation of the Gaussian
    :param dtype: Output precision, "float64" (default) or "float32"
    :return: Normalized Gaussian kernel with shape (size, size), float64 or float32
    """
    ...

def convolve_fft(
    image: ArrayLike, kernel: ArrayLike, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Convolve 2D image with kernel using FFT.

    :param image: Input image with shape (nrows, ncols)
    :param kernel: Convolution kernel (must be smaller than image)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Convolved image (same size as input)
    """
    ...

def lowpass_filter(
    image: ArrayLike, cutoff_fraction: float, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Apply low-pass filter to suppress high frequencies.

    :param image: Input image
    :param cutoff_fraction: Cutoff radius as fraction (0.0 to 1.0)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Filtered image
    """
    ...

def highpass_filter(
    image: ArrayLike, cutoff_fraction: float, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Apply high-pass filter to suppress low frequencies.

    :param image: Input image
    :param cutoff_fraction: Cutoff radius as fraction (0.0 to 1.0)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Filtered image with edges emphasized
    """
    ...

def bandpass_filter(
    image: ArrayLike, low_cutoff: float, high_cutoff: float, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Apply band-pass filter to keep frequencies in a range.

    :param image: Input image
    :param low_cutoff: Lower cutoff as fraction (0.0 to 1.0)
    :param high_cutoff: Upper cutoff as fraction (0.0 to 1.0)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Filtered image
    """
    ...

def detect_edges_fft(image: ArrayLike, dtype: str = "float64") -> npt.NDArray[np.float64]:
    """Detect edges using high-pass filtering.

    :param image: Input image
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Edge-detected image
    """
    ...

def sharpen_fft(
    image: ArrayLike, amount: float, dtype: str = "float64"
) -> npt.NDArray[np.float64]:
    """Sharpen image by enhancing high frequencies.

    :param image: Input image
    :param amount: Sharpening strength (typical range: 0.5 to 2.0)
    :param dtype: Output precision, "float64" (default) or "float32"; the returned array dtype follows it
    :return: Sharpened image
    """
    ...

# ============================================================================
# 2D FFT Planner
# ============================================================================

@final
class Fft2dPlanner:
    """2D FFT planner for efficient batch processing.

    Caches FFT plans internally to avoid repeated setup overhead when
    processing multiple arrays with the same dimensions.
    """

    def __new__(cls, dtype: str = "float64") -> Fft2dPlanner:
        """Create a new 2D FFT planner.

        :param dtype: Working precision, "float64" (default) or "float32"; fixed
            for the lifetime of the planner.
        """
        ...

    @property
    def dtype(self) -> str:
        """The working precision of this planner ("float32" or "float64")."""
        ...

    def fft2d(self, data: ArrayLike) -> npt.NDArray[np.complexfloating]:
        """Compute 2D FFT using cached plans.

        :param data: Input 2D array with shape (nrows, ncols)
        :return: Complex 2D array with shape (nrows, ncols/2 + 1), complex128 or complex64
        """
        ...

    def ifft2d(self, spectrum: ArrayLike, output_ncols: int) -> npt.NDArray[np.floating]:
        """Compute inverse 2D FFT using cached plans.

        :param spectrum: Complex frequency array
        :param output_ncols: Number of columns in output
        :return: Real 2D array, float64 or float32
        """
        ...

    def power_spectrum_2d(self, data: ArrayLike) -> npt.NDArray[np.floating]:
        """Compute 2D power spectrum using cached plans.

        :param data: Input 2D array
        :return: Power spectrum, float64 or float32
        """
        ...

    def magnitude_spectrum_2d(self, data: ArrayLike) -> npt.NDArray[np.floating]:
        """Compute 2D magnitude spectrum using cached plans.

        :param data: Input 2D array
        :return: Magnitude spectrum, float64 or float32
        """
        ...

# ============================================================================
# FFT Plan Cache Management
# ============================================================================

def clear_fft_plan_cache() -> None:
    """Clear all cached FFT plans to free memory.

    FFT plans are cached globally for performance. This function clears the cache,
    which can be useful for memory management or benchmarking.
    Plans are automatically recreated on next use.
    """
    ...

def fft_plan_cache_info() -> tuple[int, int]:
    """Get information about the FFT plan cache.

    :return: Tuple of (n_forward_plans, n_inverse_plans) currently cached.
    """
    ...
