# Changelog

> Date format = YYYY-MM-DD

## [Unreleased]

### Added

- `rust-version = "1.95"` is declared; the `non-empty-slice` dependency sets it. CI checks the build on exactly that toolchain and runs the other jobs on stable. The documentation workflow builds Sphinx with warnings as errors.
- Rust (`python` feature): other binding crates can build and return this crate's Python classes. `spectrograms::python` exports the binaural result classes `PyItdSpectrogram`, `PyIpdSpectrogram`, `PyIldSpectrogram` and `PyIlrSpectrogram`, each built from its Rust result with `from_result` or `From`, and their parameter classes, which convert to and from the Rust parameters with `From`, `into_inner` and `as_inner`. `PySpectrogram` and `PyMdctParams` are exported too; `PySpectrogram::from_spectrogram`, `PyMfcc::from_mfcc` and `PyChromagram::from_chromagram` are public.
- `try_make_window` builds window samples and returns `InvalidInput` when a custom window does not fit `n_fft`.
- `StftParams::const_new`, `SpectrogramParams::const_new`, `MelParams::const_new` and `ErbParams::const_new` (also `GammatoneParams`) build parameters from compile-time constants with no `Result` and no run-time panic: sizes and whole-hertz frequencies are const generics, and invalid values fail the build. `StftParams::with_centre` is a `const fn`.
- `MelParams::try_standard` and `LogHzParams::try_standard` build the standard parameters and return `InvalidInput` for a sample rate that is not finite or too low, where `LogHzParams::standard` builds an empty frequency range.
- The crate package includes the Python type stub `python/spectrograms/__init__.pyi` and its `py.typed` marker, so binding crates can read the stub from the downloaded crate. The rest of `python/` is still left out.

### Fixed

- **Custom windows of the wrong size** return `InvalidInput` instead of panicking. This covers a `WindowType::Custom` whose coefficient count differs from `n_fft` or from its own `size` field, in STFT plans, the power and magnitude spectrum functions, `istft`, CQT kernels and the MDCT. `StftParams::new` now also checks the coefficient count.
- Manual: the FFTW section says the `fftw` feature builds bundled FFTW source and no longer describes FFTW wisdom or planning flags, which the crate does not expose. The A4 and A5 PDFs are rebuilt from the current source.
- Sphinx docs build without warnings: each 2D FFT and image function and `Fft2dPlanner` is documented on one page only; the API page lists the real CQT functions; theme options that `sphinx_rtd_theme` does not have and the missing `_static` folder are removed; a duplicated line in the performance guide is gone. The CQT examples in the guides and the Python README call `compute_cqt_*_spectrogram`, since `compute_cqt` does not exist.
- **The `fftw` feature** builds, passes Clippy and runs the tests. Tests, doc examples, the `f32_spectrogram` example and the `mdct_vs_vorbis` bench that use `f32` are limited to the `realfft` backend; the `minimum_phase` and `OverlapSaveConvolver` tests run in `f64` on both backends and in `f32` on `realfft`.
- FFTW backend: all plans are `Send`, so they can move to other threads, like the `realfft` plans. Before, buffers were shared between plans and could not safely be used from two threads at once. Now plans of the same size share only the FFTW plan handle, and each plan has its own buffers. Cloning a plan allocates new buffers. Running a plan copies no more data than before. Destroying a plan takes the planner lock, because FFTW plan destruction is not thread-safe. Results are copied with slice copies instead of index loops.
- README and crate docs: the `fftw` feature builds FFTW from bundled source rather than needing a system install, and supports `f64` only.
- **Binaural parameters** (`ITDSpectrogramParams`, `IPDSpectrogramParams`, `ILDSpectrogramParams`, `ILRSpectrogramParams`) now reject a frequency range that rounds to no STFT bins, such as 100 to 101 Hz with `n_fft` 512 at 16 kHz, and non-finite frequencies. `compute_itd_spectrogram`, `compute_ipd_spectrogram`, `compute_ild_spectrogram` and `compute_ilr_spectrogram` panicked on such a range; they now return `InvalidInput` for parameters that fail these checks (possible after deserialization).
- **ITD with a start frequency that rounds to bin 0** divided by zero and filled the first row with infinities or `NaN`. `ITDSpectrogramParams::new` now rejects it; the start frequency must be at least half a bin width.
- Python: `ITDSpectrogramParams` checks its arguments like the other binaural parameters and raises `ValueError`; `magphase_power=0` raises `ValueError` instead of becoming 1.
- `python/tests/test_torch_convenience.py` is skipped, instead of failing to import, when PyTorch is not installed.
- Python: `ChromaNorm` is exported, so `ChromaParams(norm=spectrograms.ChromaNorm.l1)` works. The `ChromaParams` signature and stub now show `norm: ChromaNorm | None = None`; `None` means `ChromaNorm.l2`.
- Python: `__all__` lists every public name of the extension module (it was missing the log-Hz and CQT plans and functions, the 1D FFT functions, `MelNorm`, `compute_istft` and the DLPack constants) and no longer lists `ITDSpectrogramParams` twice.
- Python type stub: constructors are declared as `__new__`; `WindowType.make_*` and `__dlpack_device__` are static methods; `Spectrogram.__getitem__` takes a positional-only `key`; `__array__` defaults to `dtype=None`; `MelParams.norm`, the `MelNorm.Slaney`/`L1`/`L2` aliases and the DLPack constants are declared; extension classes are marked `@final`.
- Python docs: require Python 3.10 (as `pyproject.toml` does) and Sphinx 8.1; no longer claim the Python package uses FFTW (it uses `realfft`); take the release number from the installed package; load `sphinx.ext.napoleon`, which the NumPy-style docstrings need; correct the repository URL for source installs.

### Added

- CI job `fftw`: Clippy and Rust tests with `--no-default-features --features fftw,serde,rayon` on Linux.
- Getters on the binaural parameters: `spectrogram_params()`, `start_freq()`, `end_freq()` and `bin_range()` on all four; `magphase_power()` on `ITDSpectrogramParams`; `wrapped()` on `IPDSpectrogramParams`. `bin_range()` returns the STFT rows the spectrogram covers.
- `python/tests/test_stub.py` checks the type stub against the built module with `mypy.stubtest`, and checks that `__all__` covers the module. `mypy` is in the `dev` dependency group.
- CI workflow (`.github/workflows/ci.yml`) for pushes to main and pull requests: rustfmt, Clippy across the realfft feature sets, Rust tests on Linux, macOS and Windows, rustdoc, and the Python tests on Python 3.10 and 3.14.

## [2.2.1] - 2026-11-26

The mel and uncentred time-axis fixes below change reported axis values, not spectrogram data.

### Fixed

- **Mel frequency axis** ignored the `f_min` and `f_max` the filterbank was built with: `frequencies()`, `frequency_range()`, Python `.frequencies` and plot axes always placed the band centres between 0 Hz and Nyquist. They now report the centres of the filterbank in use, matching `librosa.mel_frequencies(n_mels + 2, fmin, fmax)[1:-1]`. Mel spectrogram values are unchanged.
- **Time axis for `centre = false`** reported the first sample of each frame, while centred frames report their centre sample. Uncentred frames now also report their centre sample, `(i * hop + n_fft / 2) / sr`, so their times move later by `n_fft / 2` samples. This also applies to the ITD, IPD, ILD and ILR spectrograms. Centred output is unchanged.
- **CQT with `f_min` at or above Nyquist** built an empty kernel set behind a non-empty type. `cqt()`, the CQT spectrogram plans and `CqtSource` now return `InvalidInput`, as does `cqt()` for a non-finite or non-positive sample rate.
- The gammatone Hann window for a one-sample frame was `NaN`; it is now `1.0`.
- `fft_convolve` and `fft_deconvolve` no longer call `expect` internally.
- The Python `Fft2dPlanner` class has its docstring again, and `gammatone_iir_spectrogram` and `gammatone_center_frequencies` each have their own documentation.

## [2.2.0] - 2026-11-25

The ERB, 2D filter, Kaiser and CQT fixes below change numerical output.

### Fixed

- **ERB filters were spaced linearly in Hz.** The scale used for spacing was the ERB bandwidth rather than the ERB-number (`21.4 * log10(1 + 0.00437 f)`). This changes the output of every ERB and gammatone spectrogram using the default `ErbSpacing::Linear`, including their frequency axes. Features or models built on earlier output need to be regenerated. `ErbSpacing::AppleTr35` is unaffected.
- **2D `lowpass_filter` / `highpass_filter` / `bandpass_filter`** (and `detect_edges_fft`, `sharpen_fft`) treated the half spectrum as a full one: high horizontal frequencies were handled as low ones and, for square images, the cutoff radius was half what was requested. Output changes for the same cutoff values.
- **Kaiser window** was wrong wherever the Bessel argument exceeded 3.75 (an extra `1/sqrt(2*pi)` factor), giving a jump in the window shape.
- **CQT timing**: kernels were aligned to the end of each frame, so events appeared early (about 56 ms at `n_fft = 2048`, 16 kHz). Kernels are now centred in the frame.
- Python functions given a NumPy array that Rust code is writing on another thread raise `TypeError` (`The given array is already borrowed`) rather than a `PanicException`. DLPack export and `StftResult` conversion read without a borrow.

### Removed

- The `pyo3` `experimental-inspect` feature, which embedded introspection data and exported symbols in every extension built on this crate.

## [2.1.3] - 2026-07-08

### Removed

- The deprecated `pyo3` `extension-module` feature.

## [2.1.2] - 2026-07-08

### Changed

- `StftResult` (`PyStftResult`) is `Clone` again and switched from `skip_from_py_object` back to `from_py_object`, restoring the ability to accept it as an owned `#[pyfunction]`/`#[pymethods]` argument (e.g. `fn istft(stft_result: StftResult)`), as it worked pre-2.0. Cloning is cheap: the underlying complex array is a `Py<PyArray2<_>>` (refcount bump only), only the small `frequencies` axis is actually copied. Requires the `pyo3` `py-clone` feature (now enabled for the `python` feature), since `Py<T>: Clone` needs the GIL attached — safe here because these values only ever exist while the GIL is held.

## [2.1.1] - 2026-07-08

### Added

- `CqtSource`, `ChromaSource` and `MfccSource`: `SpectrogramSource` implementations for the standalone CQT, chroma and MFCC paths.
- `PyStftResult::try_into_stft_result`, converting a Python STFT result back into a Rust `StftResult`.

### Changed

- Made `PyStftResult::from_stft_result`, `PyArrayData`, `PyComplexArrayData` and the `PyScalar` trait public, so downstream extension crates can use them.
- The Python package takes its version from `Cargo.toml` (it was declared separately in `pyproject.toml`).

## [2.1.0] - 2026-06-29

### Added

- `source` module: the `SpectrogramSource` trait for pluggable per-frame features, implemented by every `SpectrogramPlan`, and `GammatoneSource` for the time-domain IIR gammatone bank.
- `gammatone_center_frequencies`, returning the band centres without running the filter bank.

### Changed

- Manual updates and documentation cleanup.

## [2.0.0] - 2026-06-26

### Added

- **Precision-generic API (f32/f64)**: all core computations are now generic over the floating-point scalar type via a new sealed `Sample` trait (implemented for `f32` and `f64`), exported at the crate root. The scalar type **defaults to `f64`**, so existing code is source-compatible and unchanged; `f32` is opt-in (inferred from inputs or via turbofish, e.g. `stft::<f32>(..)`). Coverage spans STFT, Mel/ERB/CQT, MFCC, chroma, MDCT, convolution, minimum-phase, binaural, 2D FFT, and image operations. Added `tests/f32_smoke_tests.rs` exercising the f32 path end-to-end.
- **End-to-end native-`T` pipeline**: the high-level typed spectrogram pipeline (`Spectrogram<_, _, T>`, `Workspace`, frequency mapping, amplitude scaling, and the ERB/mel filterbank application) now computes natively in `T` rather than via f64 intermediates, so `f32` spectrograms are genuinely single-precision throughout (filterbank coefficients are still built in f64 and converted at apply time; f64 results are bit-identical).
- **Python `dtype` parameter (everywhere)**: every Python function whose Rust counterpart is generic over the scalar accepts `dtype="float32"` / `"float64"` (default `"float64"`) and computes natively at that precision, returning arrays of the matching dtype. This covers: all `compute_*_spectrogram` functions (linear/mel/erb/log-Hz/CQT × power/magnitude/dB); the 1D `compute_stft`/`compute_fft`/`compute_rfft`/`compute_irfft`/`compute_power_spectrum`/`compute_magnitude_spectrum`/`compute_istft`; the 2D `fft2d`/`ifft2d`/`power_spectrum_2d`/`magnitude_spectrum_2d`, the `fftshift` family, and the image ops (`convolve_fft`, low/high/band-pass filters, `detect_edges_fft`, `sharpen_fft`); `mdct`/`imdct`; the binaural `compute_itd/ipd/ild/ilr_spectrogram` (+ the two `*_diff`); and the `SpectrogramPlanner` plan builders (the plan carries its precision; plans gained a `.dtype` property); `compute_chromagram`, `compute_mfcc`, `gaussian_kernel_2d`, `fftfreq`, `rfftfreq`, the `Fft2dPlanner` class (`.dtype` at construction), and the `WindowType.make_*` window generators. `Spectrogram` gained a `.dtype` property, and `.data` / `.astype` / the DLPack export carry the chosen dtype (zero-copy preserved). The only Python functions that remain `f64` are those whose result is inherently `f64` (scalar/axis metadata getters). Enabled by making the `SpectrogramPlanner` builders and `Spectrogram::compute` convenience constructors generic over the scalar, and by making the Rust `chromagram`, `mfcc`, `gaussian_kernel_2d`, `fftfreq`, `rfftfreq` functions generic over the scalar (`chromagram`/`mfcc` infer it from their input; non-breaking for f64).

### Changed

- The FFT backend plan traits (`R2cPlan`, `C2rPlan`, `C2cPlan`, and the 2D/planner variants) and the `realfft`/`fftw` plan structs (`RealFftPlan`, `RealFftC2cPlan`, `RealFftInversePlan`, …) are now generic over the scalar type with a `T = f64` default, so bare names continue to mean the `f64` versions.
- **BREAKING (Python)**: `compute_stft`, `compute_chromagram`, `compute_mfcc`, and the binaural `compute_itd/ipd/ild/ilr_spectrogram` now return rich result **objects** (`StftResult`, `Chromagram`, `Mfcc`, `ItdSpectrogram`/`IpdSpectrogram`/`IldSpectrogram`/`IlrSpectrogram`) instead of bare numpy arrays — consistent with `compute_*_spectrogram` returning `Spectrogram`. The objects stay array-compatible (`np.asarray(x)`, `__array__`, `__dlpack__`) and expose `.data`, `.dtype`, metadata, and (binaural) the previously-unreachable `.histogram(...)`. Access the raw array via `.data`. `Chromagram`/`Mfcc` and the four binaural classes are newly registered; `Chromagram` was previously dead code and `StftResult` was orphaned.
- The Rust `chromagram`, `mfcc`, `gaussian_kernel_2d`, `fftfreq`, `rfftfreq` functions are now generic over the scalar (`chromagram`/`mfcc` infer it from their input slice; non-breaking for `f64` callers).

### Removed

- **BREAKING**: removed the legacy single-precision names, now fully covered by the generic API — the `R2cPlanF32` / `C2cPlanF32` traits, the `RealFftPlanF32` / `RealFftC2cPlanF32` type aliases, and the `mdct_f32` / `imdct_f32` functions. Migrate to `RealFftPlan<f32>`, `RealFftC2cPlan<f32>`, the generic `R2cPlan<f32>` / `C2cPlan<f32>` traits, and `mdct::<f32>` / `imdct::<f32>`. This is the change that takes the crate to **2.0.0**.

## [1.4.4] - 2026-06-26

### Added

- **FFT convolution module** (`convolution`): `fft_convolve` and `fft_deconvolve` for FFT-based 1D convolution/deconvolution, plus a streaming `OverlapSaveConvolver` for block-based (real-time) convolution with a fixed impulse response.
- **Minimum-phase**: `minimum_phase` and `minimum_phase_with` compute the minimum-phase version of an impulse response via the real-cepstrum method.

## [1.4.3] - 2026-06-12

### Added

- Re-export the complex-to-complex FFT plans (`RealFftC2cPlan`, `RealFftC2cPlanF32`, behind the `realfft` feature) and `num_complex::Complex`, so downstream crates can drive the planned C2C FFTs directly (used by `opus_native`'s MDCT backend).

### Removed

- Excluded the internal `CLAUDE.md` from the published crate.

## [1.4.2] - 2026-06-12

### Changed

- ERB / gammatone IIR filterbank improvements in `erb.rs`, plus assorted fixes across `fft_backend.rs` and `spectrogram.rs`.

### Fixed

- 43 Clippy warnings across `mdct.rs`, `binaural.rs`, `spectrogram.rs`, and `fft_backend.rs`:
  - Added `# Errors`, `# Panics`, and `# Safety` doc sections where required.
  - Removed redundant `#[must_use]` from functions whose return types are already `#[must_use]`.
  - Added `// SAFETY:` comments to all undocumented `unsafe` blocks.
  - Hoisted nested `pow_mag` / `np_mod` helper functions to module scope in `binaural.rs`.
  - Simplified histogram weight branches (both branches were `1.0`).
  - Fixed needless range loop in `imdct_frame`.
- 6 rustdoc "unresolved link" warnings in `mdct.rs` doc comments (bracket notation in math expressions).
- Empty line between doc comment sections in `spectrogram.rs` (`LogParams::new_unchecked`).

## [1.4.1] - 2026-05-27

### Changed

- Dependency bump.
- Packaging: include `.rs` sources in the published package and sync the Python package version.

## [1.4.0] - 2026-04-28

### Added

- **MDCT/IMDCT**: new `mdct` module with `MdctParams`, `mdct`, `imdct`, and the single-precision `mdct_f32` / `imdct_f32`. Computed in O(N log N) via a single C2c(N) FFT (packing trick). `MdctParams::sine_window` produces parameters satisfying the TDAC condition for perfect reconstruction at 50% hop; `mdct`/`imdct` take `&NonEmptySlice<T>` and the plan constructors are infallible.
  - Python bindings: `sg.MdctParams`, `sg.mdct`, `sg.imdct` (GIL-free).
  - Benchmarks `mdct_benchmarks.rs` and `mdct_vs_vorbis.rs`; a Rust example in `readme_snippets.rs`, a Python `python/examples/mdct_example.py`, and a README MDCT section.

## [1.1.0] - 2026-02-10

### Added

- Binaural spectrograms: ITD, IPD, ILD, ILR with histogram support.
- `compute_itd_spectrogram_diff` and `compute_ilr_spectrogram_diff` comparison functions.
- Rayon parallelisation for binaural computation (feature flag `rayon`).

## [1.0.2] - 2026-02-10

- Added `PyStftResult` wrapper.
