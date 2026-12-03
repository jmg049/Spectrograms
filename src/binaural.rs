//! Binaural audio analysis spectrograms.
//!
//! This module provides implementations of various binaural audio spectrograms used for
//! spatial audio analysis. These spectrograms capture differences between left and right
//! ear signals, which are critical for understanding sound localization and spatial properties
//! of audio.
//!
//! # Binaural Cues
//!
//! The human auditory system uses several binaural cues for sound localization:
//!
//! - **ITD (Interaural Time Difference)**: Time delay between ears, primary cue for low frequencies (<1.5 kHz)
//! - **IPD (Interaural Phase Difference)**: Phase difference between ears, related to ITD but can be ambiguous at high frequencies
//! - **ILD (Interaural Level Difference)**: Intensity difference in dB, primary cue for high frequencies (>1.5 kHz)
//! - **ILR (Interaural Level Ratio)**: Normalized ratio of intensities, alternative to ILD
//!
//! # Credit
//!
//! Credit to @barrydn for the original implementation of all the spectrograms in this file.
//! Taken from <https://github.com/QxLabIreland/Binaspect/>

use std::{
    marker::PhantomData,
    num::NonZeroUsize,
    ops::{Deref, Range},
};

use crate::{Sample, SpectrogramError, SpectrogramParams, SpectrogramResult, StftPlan};
use ndarray::{Array1, Array2, Axis, Zip};
use non_empty_slice::{NonEmptySlice, NonEmptyVec};
use num_complex::Complex;

// ============================================================================
// Unit Type Markers
// ============================================================================

/// Unit type marker for Interaural Time Difference (ITD) measurements.
///
/// ITD values are measured in seconds and represent the time delay between
/// sound arriving at the two ears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ITD;

/// Unit type marker for Interaural Phase Difference (IPD) measurements.
///
/// IPD values are measured in radians and represent the phase difference
/// between sound at the two ears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IPD;

/// Unit type marker for Interaural Level Difference (ILD) measurements.
///
/// ILD values are measured in decibels (dB) and represent the intensity
/// difference between sound at the two ears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ILD;

/// Unit type marker for Interaural Level Ratio (ILR) measurements.
///
/// ILR values are dimensionless normalized ratios in the range [-1, 1].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ILR;

fn pow_mag<T: Sample>(mag: T, mag_sq: T, power: usize) -> T {
    match power {
        1 => mag,
        2 => mag_sq,
        3 => mag_sq * mag,
        4 => mag_sq * mag_sq,
        _ => {
            // Integer exponent: prefer exponentiation-by-squaring.
            let mut base = mag;
            let mut exp = power;
            let mut acc = T::one();
            while exp > 0 {
                if (exp & 1) == 1 {
                    acc *= base;
                }
                exp >>= 1;
                if exp > 0 {
                    base *= base;
                }
            }
            acc
        }
    }
}

/// Check a frequency range and return the STFT rows it covers.
///
/// Each frequency rounds to the nearest bin; the range covers `start_bin..stop_bin`.
/// With `skip_dc`, the range must not include bin 0 (used by ITD, which divides by
/// the bin frequency).
///
/// # Errors
///
/// Returns `SpectrogramError::InvalidInput` if the sample rate is not positive and
/// finite, either frequency is not positive and finite, `start_freq >= end_freq`,
/// `end_freq` is above Nyquist, the range rounds to no bins, or `skip_dc` is set and
/// `start_freq` rounds to bin 0.
fn checked_bin_range(
    spec_params: &SpectrogramParams,
    start_freq: f64,
    end_freq: f64,
    skip_dc: bool,
) -> SpectrogramResult<Range<usize>> {
    let sample_rate = spec_params.sample_rate_hz;
    if !(sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(SpectrogramError::invalid_input(
            "Sample rate must be positive and finite.",
        ));
    }
    if !(start_freq.is_finite() && start_freq > 0.0 && end_freq.is_finite() && end_freq > 0.0) {
        return Err(SpectrogramError::invalid_input(
            "Start and end frequencies must be positive and finite.",
        ));
    }
    if start_freq >= end_freq {
        return Err(SpectrogramError::invalid_input(
            "Start frequency must be less than end frequency.",
        ));
    }
    let nyquist = sample_rate / 2.0;
    if end_freq > nyquist {
        return Err(SpectrogramError::invalid_input(format!(
            "End frequency {end_freq} Hz is above the Nyquist frequency {nyquist} Hz."
        )));
    }

    let n_fft = spec_params.stft().n_fft().get();
    let bin_width = sample_rate / n_fft as f64;
    // Both values are finite, positive and at most n_fft / 2, so the casts are exact.
    let start_bin = (start_freq / bin_width).round() as usize;
    let stop_bin = (end_freq / bin_width).round() as usize;

    if stop_bin <= start_bin {
        return Err(SpectrogramError::invalid_input(format!(
            "Start frequency {start_freq} Hz and end frequency {end_freq} Hz round to the same \
             frequency bin ({start_bin}); bins are {bin_width} Hz wide with n_fft {n_fft}. \
             Widen the range or increase n_fft."
        )));
    }
    if skip_dc && start_bin == 0 {
        return Err(SpectrogramError::invalid_input(format!(
            "Start frequency {start_freq} Hz rounds to bin 0 (0 Hz), where ITD is undefined; \
             it must be at least {} Hz with n_fft {n_fft}.",
            bin_width / 2.0
        )));
    }
    Ok(start_bin..stop_bin)
}

/// Build the frequency and time axes of a binaural spectrogram.
fn axes(
    frequencies: Vec<f64>,
    spec_params: &SpectrogramParams,
    n_frames: usize,
) -> SpectrogramResult<(NonEmptyVec<f64>, NonEmptyVec<f64>)> {
    let frequencies = NonEmptyVec::new(frequencies)
        .map_err(|_| SpectrogramError::invalid_input("Frequency range covers no bins."))?;
    let times = NonEmptyVec::new(spec_params.frame_centre_times_seconds(n_frames))
        .map_err(|_| SpectrogramError::invalid_input("The STFT produced no frames."))?;
    Ok((frequencies, times))
}

fn np_mod<T: Sample>(x: T, m: T) -> T {
    ((x % m) + m) % m
}

/// Compute magnitude and phase from a complex spectrogram.
///
/// Extracts magnitude (raised to a given power) and normalized phase (unit complex numbers)
/// from a complex-valued STFT spectrogram in a single pass for efficiency.
///
/// # Arguments
///
/// * `complex_spect` - Complex-valued spectrogram from STFT
/// * `power` - Power to raise the magnitude to (1 for linear magnitude, 2 for power)
///
/// # Returns
///
/// A tuple of:
/// - Magnitude array with values raised to the specified power
/// - Phase array as unit complex numbers (re² + im² = 1)
#[inline]
#[must_use]
pub fn magphase<T: Sample>(
    complex_spect: &Array2<Complex<T>>,
    power: NonZeroUsize,
) -> (Array2<T>, Array2<Complex<T>>) {
    let power_usize = power.get();
    let shape = complex_spect.raw_dim();
    let mut mag = Array2::zeros(shape);

    let mut phase = Array2::zeros(shape);

    // Single-pass computation of magnitude and phase
    #[cfg(feature = "rayon")]
    {
        Zip::from(&mut mag)
            .and(&mut phase)
            .and(complex_spect)
            .par_for_each(|m, p, &c| {
                let mag_sq = c.re.mul_add(c.re, c.im * c.im);
                if mag_sq == T::zero() {
                    *m = T::zero();
                    *p = Complex {
                        re: T::one(),
                        im: T::zero(),
                    };
                } else {
                    let mag_val = mag_sq.sqrt();
                    *m = pow_mag(mag_val, mag_sq, power_usize);
                    let inv_mag = mag_val.recip();
                    *p = Complex {
                        re: c.re * inv_mag,
                        im: c.im * inv_mag,
                    };
                }
            });
    }

    #[cfg(not(feature = "rayon"))]
    {
        Zip::from(&mut mag)
            .and(&mut phase)
            .and(complex_spect)
            .for_each(|m, p, &c| {
                let mag_sq = c.re.mul_add(c.re, c.im * c.im);
                if mag_sq == T::zero() {
                    *m = T::zero();
                    *p = Complex {
                        re: T::one(),
                        im: T::zero(),
                    };
                } else {
                    let mag_val = mag_sq.sqrt();
                    *m = pow_mag(mag_val, mag_sq, power_usize);
                    let inv_mag = mag_val.recip();
                    *p = Complex {
                        re: c.re * inv_mag,
                        im: c.im * inv_mag,
                    };
                }
            });
    }

    (mag, phase)
}

// ============================================================================
// ITD Spectrogram
// ============================================================================

/// Interaural Time Difference (ITD) spectrogram.
///
/// ITD represents the time difference in seconds between when a sound reaches
/// the left and right ears. This is the primary cue for sound localization at
/// low frequencies (typically below 1500 Hz).
///
/// # Units
///
/// Data values are in **seconds**.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ItdSpectrogram<T = f64> {
    /// ITD values with shape (n_bins, n_frames) in seconds
    pub data: Array2<T>,
    /// Parameters used to compute this spectrogram
    params: ITDSpectrogramParams,
    /// Frequency values for each bin (Hz)
    frequencies: NonEmptyVec<f64>,
    /// Time values for each frame (seconds)
    times: NonEmptyVec<f64>,
    /// Unit type marker
    _unit: PhantomData<ITD>,
}

impl<T> AsRef<Array2<T>> for ItdSpectrogram<T> {
    #[inline]
    fn as_ref(&self) -> &Array2<T> {
        &self.data
    }
}

impl<T> Deref for ItdSpectrogram<T> {
    type Target = Array2<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T: Sample> ItdSpectrogram<T> {
    /// Get the number of frequency bins.
    ///
    /// # Returns
    ///
    /// The number of frequency bins (rows in the data matrix).
    #[inline]
    #[must_use]
    pub fn n_bins(&self) -> NonZeroUsize {
        // safety: data has at least one row since frequencies is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.nrows()) }
    }

    /// Get the number of time frames.
    ///
    /// # Returns
    ///
    /// The number of time frames (columns in the data matrix).
    #[inline]
    #[must_use]
    pub fn n_frames(&self) -> NonZeroUsize {
        // safety: data has at least one column since times is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.ncols()) }
    }

    /// Get the parameters used to compute this spectrogram.
    ///
    /// # Returns
    ///
    /// A reference to the ITD spectrogram parameters.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> &ITDSpectrogramParams {
        &self.params
    }

    /// Get the frequency values for each bin.
    ///
    /// # Returns
    ///
    /// A slice of frequency values in Hz.
    #[inline]
    #[must_use]
    pub fn frequencies(&self) -> &NonEmptySlice<f64> {
        &self.frequencies
    }

    /// Get the time values for each frame.
    ///
    /// # Returns
    ///
    /// A slice of time values in seconds.
    #[inline]
    #[must_use]
    pub fn times(&self) -> &NonEmptySlice<f64> {
        &self.times
    }

    /// Get the frequency range covered by this spectrogram.
    ///
    /// # Returns
    ///
    /// A tuple of (minimum frequency, maximum frequency) in Hz.
    #[inline]
    #[must_use]
    pub fn frequency_range(&self) -> (f64, f64) {
        let freqs = &*self.frequencies;
        (freqs[0], freqs[freqs.len().get() - 1])
    }

    /// Get the total duration of this spectrogram.
    ///
    /// # Returns
    ///
    /// The duration in seconds.
    #[inline]
    #[must_use]
    pub fn duration(&self) -> f64 {
        let ts = &*self.times;
        ts[ts.len().get() - 1] - ts[0]
    }

    /// Get a unit label for the data values.
    ///
    /// # Returns
    ///
    /// A static string describing the units.
    #[inline]
    #[must_use]
    pub const fn unit_label() -> &'static str {
        "ITD (seconds)"
    }

    /// Compute a histogram of ITD values over time.
    ///
    /// Creates a 2D histogram where each column represents the distribution of ITD values
    /// for a given time frame, binned into delay bins.
    ///
    /// # Arguments
    ///
    /// * `num_bins` - Number of histogram bins (default: 400)
    /// * `delay_range` - Range of delays in seconds as (min, max) (default: (-0.00088, 0.00088))
    /// * `energy_weighted` - If true, weight histogram by energy (magnitude sum)
    /// * `normalize` - If true, normalize each time frame's histogram to sum to 1
    ///
    /// # Returns
    ///
    /// A 2D array of shape (num_bins, n_frames) containing the histogram.
    #[must_use]
    pub fn histogram(
        &self,
        num_bins: Option<NonZeroUsize>,
        delay_range: Option<(f64, f64)>,
        energy_weighted: bool,
        normalize: bool,
    ) -> Array2<f64> {
        let num_bins = num_bins.unwrap_or_else(|| crate::nzu!(400)).get();
        let (min_delay, max_delay) = delay_range.unwrap_or((-0.00088, 0.00088));
        let bin_width = (max_delay - min_delay) / num_bins as f64;

        let n_frames = self.n_frames().get();
        let n_freq_bins = self.n_bins().get();
        let mut histogram = Array2::zeros((num_bins, n_frames));

        for frame in 0..n_frames {
            for freq_bin in 0..n_freq_bins {
                let itd_value = self.data[(freq_bin, frame)].to_f64().unwrap_or(f64::NAN);

                // Skip NaN or out-of-range values
                if !itd_value.is_finite() || itd_value < min_delay || itd_value > max_delay {
                    continue;
                }

                let bin_idx = ((itd_value - min_delay) / bin_width).floor() as usize;
                let bin_idx = bin_idx.min(num_bins - 1);

                // Energy weighting would require magnitude data; reserved for future use.
                let _ = energy_weighted;
                let weight = 1.0_f64;

                histogram[(bin_idx, frame)] += weight;
            }

            // Normalize if requested
            if normalize {
                let sum: f64 = histogram.column(frame).sum();
                if sum > 0.0 {
                    for bin in 0..num_bins {
                        histogram[(bin, frame)] /= sum;
                    }
                }
            }
        }

        histogram
    }
}

/// Parameters for computing Interaural Time Difference (ITD) spectrograms.
///
/// ITD represents the time difference between when a sound reaches the left and right ears.
/// It is the primary cue for sound localization at low frequencies (typically below 1500 Hz),
/// where the wavelength is large enough that phase differences are unambiguous.
///
/// # Fields
///
/// * `spectrogram_params` - Base STFT parameters (FFT size, hop length, window, etc.)
/// * `start_freq` - Lower frequency bound for ITD analysis (Hz)
/// * `end_freq` - Upper frequency bound for ITD analysis (Hz)
/// * `magphase_power` - Power to raise magnitude-phase product to
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ITDSpectrogramParams {
    pub(crate) spectrogram_params: SpectrogramParams,
    pub(crate) start_freq: f64,
    pub(crate) end_freq: f64,
    pub(crate) magphase_power: NonZeroUsize,
}

impl ITDSpectrogramParams {
    /// Create new ITD spectrogram parameters.
    ///
    /// # Arguments
    ///
    /// * `spec_params` - Base spectrogram parameters
    /// * `start_freq` - Lower frequency bound in Hz
    /// * `stop_freq` - Upper frequency bound in Hz
    /// * `magphase_power` - Optional power for magnitude-phase product (defaults to 1)
    ///
    /// Each frequency rounds to the nearest STFT bin. The output covers the bins from
    /// the start bin up to, but not including, the stop bin (see [`Self::bin_range`]).
    ///
    /// # Errors
    ///
    /// Returns `SpectrogramError::InvalidInput` if:
    /// - The sample rate or either frequency is not positive and finite
    /// - `start_freq >= stop_freq`
    /// - `stop_freq` is above the Nyquist frequency (sample_rate / 2)
    /// - Both frequencies round to the same bin
    /// - `start_freq` rounds to bin 0 (0 Hz), where ITD divides by zero; it must be
    ///   at least half a bin width (`sample_rate / n_fft / 2`)
    pub fn new(
        spec_params: SpectrogramParams,
        start_freq: f64,
        stop_freq: f64,
        magphase_power: Option<NonZeroUsize>,
    ) -> SpectrogramResult<Self> {
        checked_bin_range(&spec_params, start_freq, stop_freq, true)?;
        Ok(Self {
            spectrogram_params: spec_params,
            start_freq,
            end_freq: stop_freq,
            magphase_power: magphase_power.unwrap_or_else(|| crate::nzu!(1)),
        })
    }

    /// Base spectrogram parameters.
    #[inline]
    #[must_use]
    pub const fn spectrogram_params(&self) -> &SpectrogramParams {
        &self.spectrogram_params
    }

    /// Lower frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn start_freq(&self) -> f64 {
        self.start_freq
    }

    /// Upper frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn end_freq(&self) -> f64 {
        self.end_freq
    }

    /// Power the magnitudes are raised to.
    #[inline]
    #[must_use]
    pub const fn magphase_power(&self) -> NonZeroUsize {
        self.magphase_power
    }

    /// STFT bins (rows) the spectrogram covers. Its length is the number of output rows.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`]. Parameters built with `new` always
    /// succeed; deserialized parameters may not.
    #[inline]
    pub fn bin_range(&self) -> SpectrogramResult<Range<usize>> {
        checked_bin_range(
            &self.spectrogram_params,
            self.start_freq,
            self.end_freq,
            true,
        )
    }
}

/// Compute the Interaural Time Difference (ITD) spectrogram for a stereo audio signal.
///
/// The ITD spectrogram shows how the time delay between left and right ear signals varies
/// across frequency and time. This is computed from the phase difference between channels,
/// weighted by the magnitude product and normalized by frequency.
///
/// # Arguments
///
/// * `audio` - Array of two audio channels [left, right] as non-empty slices
/// * `params` - ITD spectrogram parameters
/// * `plan` - Mutable STFT plan for efficient computation (reused across calls)
///
/// # Returns
///
/// An `ItdSpectrogram` containing ITD values in seconds with associated frequency and time axes.
///
/// # Errors
///
/// Returns an error if the STFT computation fails, or if `params` do not pass the
/// checks of their `new` constructor (possible for deserialized parameters).
#[inline]
pub fn compute_itd_spectrogram<T: Sample>(
    audio: [&NonEmptySlice<T>; 2],
    params: &ITDSpectrogramParams,
    plan: &mut StftPlan<T>, // force reuse
) -> SpectrogramResult<ItdSpectrogram<T>> {
    let Range {
        start: start_bin,
        end: stop_bin,
    } = params.bin_range()?;
    let bin_width = params.spectrogram_params.sample_rate_hz
        / params.spectrogram_params.stft().n_fft().get() as f64;

    let left = audio[0];
    let right = audio[1];
    let left_spec = plan.compute(left, &params.spectrogram_params)?;
    let right_spec = plan.compute(right, &params.spectrogram_params)?;

    let (left_mag, left_phase) = magphase(&left_spec, params.magphase_power);
    let (right_mag, right_phase) = magphase(&right_spec, params.magphase_power);

    // Compute intensity only for the frequency range we need
    let num_frames = left_mag.shape()[1];
    let num_bins = stop_bin - start_bin;

    // Slice arrays to only the frequency range of interest for better cache locality
    let left_mag_slice = left_mag.slice(ndarray::s![start_bin..stop_bin, ..]);
    let right_mag_slice = right_mag.slice(ndarray::s![start_bin..stop_bin, ..]);
    let left_phase_slice = left_phase.slice(ndarray::s![start_bin..stop_bin, ..]);
    let right_phase_slice = right_phase.slice(ndarray::s![start_bin..stop_bin, ..]);

    let mut itd_spectrogram = Array2::zeros((num_bins, num_frames));
    let pi = T::PI();
    let two_pi = T::from_f64(2.0) * pi;
    let bin_width_t = T::from_f64(bin_width);

    #[cfg(feature = "rayon")]
    Zip::indexed(itd_spectrogram.view_mut()).par_for_each(|(bin_idx, frame), o| {
        // Compute phase angles on-the-fly instead of allocating arrays
        let left_angle = left_phase_slice[(bin_idx, frame)]
            .im
            .atan2(left_phase_slice[(bin_idx, frame)].re);
        let right_angle = right_phase_slice[(bin_idx, frame)]
            .im
            .atan2(right_phase_slice[(bin_idx, frame)].re);

        // Check intensity (sum of magnitudes should always be >= 0, but check for numerical safety)
        let intensity_val = left_mag_slice[(bin_idx, frame)] + right_mag_slice[(bin_idx, frame)];
        if intensity_val > T::zero() {
            let diff = left_angle - right_angle;
            let wrapped = np_mod(diff + pi, two_pi) - pi;
            let actual_bin = T::from_usize(start_bin + bin_idx);
            *o = wrapped / (two_pi * bin_width_t * actual_bin);
        }
    });

    #[cfg(not(feature = "rayon"))]
    Zip::indexed(itd_spectrogram.view_mut()).for_each(|(bin_idx, frame), o| {
        // Compute phase angles on-the-fly instead of allocating arrays
        let left_angle = left_phase_slice[(bin_idx, frame)]
            .im
            .atan2(left_phase_slice[(bin_idx, frame)].re);
        let right_angle = right_phase_slice[(bin_idx, frame)]
            .im
            .atan2(right_phase_slice[(bin_idx, frame)].re);

        // Check intensity (sum of magnitudes should always be >= 0, but check for numerical safety)
        let intensity_val = left_mag_slice[(bin_idx, frame)] + right_mag_slice[(bin_idx, frame)];
        if intensity_val > T::zero() {
            let diff = left_angle - right_angle;
            let wrapped = np_mod(diff + pi, two_pi) - pi;
            let actual_bin = T::from_usize(start_bin + bin_idx);
            *o = wrapped / (two_pi * bin_width_t * actual_bin);
        }
    });

    // Build frequency axis
    let frequencies: Vec<f64> = (start_bin..stop_bin)
        .map(|bin| bin as f64 * bin_width)
        .collect();
    let (frequencies, times) = axes(frequencies, &params.spectrogram_params, num_frames)?;

    Ok(ItdSpectrogram {
        data: itd_spectrogram,
        params: params.clone(),
        frequencies,
        times,
        _unit: PhantomData,
    })
}

// ============================================================================
// IPD Spectrogram
// ============================================================================

/// Interaural Phase Difference (IPD) spectrogram.
///
/// IPD represents the phase difference in radians between left and right ear signals.
/// It's related to ITD but expressed directly as phase rather than time delay.
///
/// # Units
///
/// Data values are in **radians**.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IpdSpectrogram<T = f64> {
    /// IPD values with shape (n_bins, n_frames) in radians
    pub data: Array2<T>,
    /// Parameters used to compute this spectrogram
    params: IPDSpectrogramParams,
    /// Frequency values for each bin (Hz)
    frequencies: NonEmptyVec<f64>,
    /// Time values for each frame (seconds)
    times: NonEmptyVec<f64>,
    /// Unit type marker
    _unit: PhantomData<IPD>,
}

impl<T> AsRef<Array2<T>> for IpdSpectrogram<T> {
    #[inline]
    fn as_ref(&self) -> &Array2<T> {
        &self.data
    }
}

impl<T> Deref for IpdSpectrogram<T> {
    type Target = Array2<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T: Sample> IpdSpectrogram<T> {
    /// Get the number of frequency bins.
    #[inline]
    #[must_use]
    pub fn n_bins(&self) -> NonZeroUsize {
        // SAFETY: data has at least one row since frequencies is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.nrows()) }
    }

    /// Get the number of time frames.
    #[inline]
    #[must_use]
    pub fn n_frames(&self) -> NonZeroUsize {
        // SAFETY: data has at least one column since times is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.ncols()) }
    }

    /// Get the parameters used to compute this spectrogram.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> &IPDSpectrogramParams {
        &self.params
    }

    /// Get the frequency values for each bin.
    #[inline]
    #[must_use]
    pub fn frequencies(&self) -> &NonEmptySlice<f64> {
        &self.frequencies
    }

    /// Get the time values for each frame.
    #[inline]
    #[must_use]
    pub fn times(&self) -> &NonEmptySlice<f64> {
        &self.times
    }

    /// Get the frequency range covered by this spectrogram.
    #[inline]
    #[must_use]
    pub fn frequency_range(&self) -> (f64, f64) {
        let freqs = &*self.frequencies;
        (freqs[0], freqs[freqs.len().get() - 1])
    }

    /// Get the total duration of this spectrogram.
    #[inline]
    #[must_use]
    pub fn duration(&self) -> f64 {
        let ts = &*self.times;
        ts[ts.len().get() - 1] - ts[0]
    }

    /// Get a unit label for the data values.
    #[inline]
    #[must_use]
    pub const fn unit_label() -> &'static str {
        "IPD (radians)"
    }

    /// Compute a histogram of IPD values over time.
    ///
    /// Creates a 2D histogram where each column represents the distribution of IPD values
    /// for a given time frame, binned into phase bins.
    ///
    /// # Arguments
    ///
    /// * `num_bins` - Number of histogram bins (default: 400)
    /// * `phase_range` - Range of phase in radians as (min, max) (default: (-π, π))
    /// * `energy_weighted` - If true, weight histogram by energy (magnitude sum)
    /// * `normalize` - If true, normalize each time frame's histogram to sum to 1
    ///
    /// # Returns
    ///
    /// A 2D array of shape (num_bins, n_frames) containing the histogram.
    #[must_use]
    pub fn histogram(
        &self,
        num_bins: Option<NonZeroUsize>,
        phase_range: Option<(f64, f64)>,
        energy_weighted: bool,
        normalize: bool,
    ) -> Array2<f64> {
        let num_bins = num_bins.unwrap_or_else(|| crate::nzu!(400)).get();
        let pi = std::f64::consts::PI;
        let (min_phase, max_phase) = phase_range.unwrap_or((-pi, pi));
        let bin_width = (max_phase - min_phase) / num_bins as f64;

        let n_frames = self.n_frames().get();
        let n_freq_bins = self.n_bins().get();
        let mut histogram = Array2::zeros((num_bins, n_frames));

        for frame in 0..n_frames {
            for freq_bin in 0..n_freq_bins {
                let ipd_value = self.data[(freq_bin, frame)].to_f64().unwrap_or(f64::NAN);

                // Skip NaN or out-of-range values
                if !ipd_value.is_finite() || ipd_value < min_phase || ipd_value > max_phase {
                    continue;
                }

                let bin_idx = ((ipd_value - min_phase) / bin_width).floor() as usize;
                let bin_idx = bin_idx.min(num_bins - 1);

                // Energy weighting reserved for future use.
                let _ = energy_weighted;
                let weight = 1.0_f64;

                histogram[(bin_idx, frame)] += weight;
            }

            // Normalize if requested
            if normalize {
                let sum: f64 = histogram.column(frame).sum();
                if sum > 0.0 {
                    for bin in 0..num_bins {
                        histogram[(bin, frame)] /= sum;
                    }
                }
            }
        }

        histogram
    }
}

/// Parameters for computing Interaural Phase Difference (IPD) spectrograms.
///
/// IPD represents the phase difference between left and right ear signals. It's related to ITD
/// but expressed directly as phase rather than time delay. At higher frequencies, phase differences
/// can wrap around (phase ambiguity), so the `wrapped` parameter controls this behavior.
///
/// # Fields
///
/// * `spectrogram_params` - Base STFT parameters
/// * `start_freq` - Lower frequency bound for IPD analysis (Hz)
/// * `end_freq` - Upper frequency bound for IPD analysis (Hz)
/// * `wrapped` - If true, wrap phase to [-π, π]; if false, return unwrapped phase
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IPDSpectrogramParams {
    pub(crate) spectrogram_params: SpectrogramParams,
    pub(crate) start_freq: f64,
    pub(crate) end_freq: f64,
    pub(crate) wrapped: bool,
}

impl IPDSpectrogramParams {
    /// Create new IPD spectrogram parameters.
    ///
    /// # Arguments
    ///
    /// * `spec_params` - Base spectrogram parameters
    /// * `start_freq` - Lower frequency bound in Hz
    /// * `stop_freq` - Upper frequency bound in Hz
    /// * `wrapped` - Whether to wrap phase difference to [-π, π]
    ///
    /// Each frequency rounds to the nearest STFT bin. The output covers the bins from
    /// the start bin up to, but not including, the stop bin (see [`Self::bin_range`]).
    ///
    /// # Errors
    ///
    /// Returns `SpectrogramError::InvalidInput` if:
    /// - The sample rate or either frequency is not positive and finite
    /// - `start_freq >= stop_freq`
    /// - `stop_freq` is above the Nyquist frequency (sample_rate / 2)
    /// - Both frequencies round to the same bin
    pub fn new(
        spec_params: SpectrogramParams,
        start_freq: f64,
        stop_freq: f64,
        wrapped: bool,
    ) -> SpectrogramResult<Self> {
        checked_bin_range(&spec_params, start_freq, stop_freq, false)?;
        Ok(Self {
            spectrogram_params: spec_params,
            start_freq,
            end_freq: stop_freq,
            wrapped,
        })
    }

    /// Base spectrogram parameters.
    #[inline]
    #[must_use]
    pub const fn spectrogram_params(&self) -> &SpectrogramParams {
        &self.spectrogram_params
    }

    /// Lower frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn start_freq(&self) -> f64 {
        self.start_freq
    }

    /// Upper frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn end_freq(&self) -> f64 {
        self.end_freq
    }

    /// Whether the phase difference is wrapped to [-π, π].
    #[inline]
    #[must_use]
    pub const fn wrapped(&self) -> bool {
        self.wrapped
    }

    /// STFT bins (rows) the spectrogram covers. Its length is the number of output rows.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`]. Parameters built with `new` always
    /// succeed; deserialized parameters may not.
    #[inline]
    pub fn bin_range(&self) -> SpectrogramResult<Range<usize>> {
        checked_bin_range(
            &self.spectrogram_params,
            self.start_freq,
            self.end_freq,
            false,
        )
    }
}

/// Compute the Interaural Phase Difference (IPD) spectrogram for a stereo audio signal.
///
/// IPD captures the phase difference between left and right channels across frequency and time.
/// This is closely related to ITD but expressed in radians rather than seconds.
///
/// # Arguments
///
/// * `audio` - Array of two audio channels [left, right]
/// * `params` - IPD spectrogram parameters
/// * `plan` - Mutable STFT plan for efficient computation
///
/// # Returns
///
/// An `IpdSpectrogram` containing IPD values in radians with associated frequency and time axes.
///
/// # Errors
///
/// Returns an error if the STFT computation fails, or if `params` do not pass the
/// checks of their `new` constructor (possible for deserialized parameters).
#[inline]
pub fn compute_ipd_spectrogram<T: Sample>(
    audio: [&NonEmptySlice<T>; 2],
    params: &IPDSpectrogramParams,
    plan: &mut StftPlan<T>,
) -> SpectrogramResult<IpdSpectrogram<T>> {
    let Range {
        start: start_bin,
        end: stop_bin,
    } = params.bin_range()?;
    let bin_width = params.spectrogram_params.sample_rate_hz
        / params.spectrogram_params.stft().n_fft().get() as f64;

    let left = audio[0];
    let right = audio[1];
    let left_spec = plan.compute(left, &params.spectrogram_params)?;
    let right_spec = plan.compute(right, &params.spectrogram_params)?;

    // We only need phase, not magnitude
    let (_, left_phase) = magphase(&left_spec, crate::nzu!(1));
    let (_, right_phase) = magphase(&right_spec, crate::nzu!(1));

    let num_frames = left_phase.shape()[1];
    let num_bins = stop_bin - start_bin;

    // Slice to frequency range
    let left_phase_slice = left_phase.slice(ndarray::s![start_bin..stop_bin, ..]);
    let right_phase_slice = right_phase.slice(ndarray::s![start_bin..stop_bin, ..]);

    let mut ipd_spectrogram = Array2::zeros((num_bins, num_frames));
    let pi = T::PI();
    let two_pi = T::from_f64(2.0) * pi;

    #[cfg(feature = "rayon")]
    Zip::indexed(ipd_spectrogram.view_mut()).par_for_each(|(bin_idx, frame), o| {
        let left_angle = left_phase_slice[(bin_idx, frame)]
            .im
            .atan2(left_phase_slice[(bin_idx, frame)].re);
        let right_angle = right_phase_slice[(bin_idx, frame)]
            .im
            .atan2(right_phase_slice[(bin_idx, frame)].re);

        let diff = left_angle - right_angle;

        if params.wrapped {
            *o = np_mod(diff + pi, two_pi) - pi;
        } else {
            *o = diff;
        }
    });

    #[cfg(not(feature = "rayon"))]
    Zip::indexed(ipd_spectrogram.view_mut()).for_each(|(bin_idx, frame), o| {
        let left_angle = left_phase_slice[(bin_idx, frame)]
            .im
            .atan2(left_phase_slice[(bin_idx, frame)].re);
        let right_angle = right_phase_slice[(bin_idx, frame)]
            .im
            .atan2(right_phase_slice[(bin_idx, frame)].re);

        let diff = left_angle - right_angle;

        if params.wrapped {
            *o = np_mod(diff + pi, two_pi) - pi;
        } else {
            *o = diff;
        }
    });

    // Build frequency axis
    let frequencies: Vec<f64> = (start_bin..stop_bin)
        .map(|bin| bin as f64 * bin_width)
        .collect();
    let (frequencies, times) = axes(frequencies, &params.spectrogram_params, num_frames)?;

    Ok(IpdSpectrogram {
        data: ipd_spectrogram,
        params: params.clone(),
        frequencies,
        times,
        _unit: PhantomData,
    })
}

// ============================================================================
// ILD Spectrogram
// ============================================================================

/// Interaural Level Difference (ILD) spectrogram.
///
/// ILD represents the sound intensity difference in decibels (dB) between
/// the left and right ears. It's the primary cue for high-frequency localization.
///
/// # Units
///
/// Data values are in **decibels (dB)**.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IldSpectrogram<T = f64> {
    /// ILD values with shape (n_bins, n_frames) in dB
    pub data: Array2<T>,
    /// Parameters used to compute this spectrogram
    params: ILDSpectrogramParams,
    /// Frequency values for each bin (Hz)
    frequencies: NonEmptyVec<f64>,
    /// Time values for each frame (seconds)
    times: NonEmptyVec<f64>,
    /// Unit type marker
    _unit: PhantomData<ILD>,
}

impl<T> AsRef<Array2<T>> for IldSpectrogram<T> {
    #[inline]
    fn as_ref(&self) -> &Array2<T> {
        &self.data
    }
}

impl<T> Deref for IldSpectrogram<T> {
    type Target = Array2<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T: Sample> IldSpectrogram<T> {
    /// Get the number of frequency bins.
    #[inline]
    #[must_use]
    pub fn n_bins(&self) -> NonZeroUsize {
        // SAFETY: data has at least one row since frequencies is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.nrows()) }
    }

    /// Get the number of time frames.
    #[inline]
    #[must_use]
    pub fn n_frames(&self) -> NonZeroUsize {
        // SAFETY: data has at least one column since times is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.ncols()) }
    }

    /// Get the parameters used to compute this spectrogram.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> &ILDSpectrogramParams {
        &self.params
    }

    /// Get the frequency values for each bin.
    #[inline]
    #[must_use]
    pub fn frequencies(&self) -> &NonEmptySlice<f64> {
        &self.frequencies
    }

    /// Get the time values for each frame.
    #[inline]
    #[must_use]
    pub fn times(&self) -> &NonEmptySlice<f64> {
        &self.times
    }

    /// Get the frequency range covered by this spectrogram.
    #[inline]
    #[must_use]
    pub fn frequency_range(&self) -> (f64, f64) {
        let freqs = &*self.frequencies;
        (freqs[0], freqs[freqs.len().get() - 1])
    }

    /// Get the total duration of this spectrogram.
    #[inline]
    #[must_use]
    pub fn duration(&self) -> f64 {
        let ts = &*self.times;
        ts[ts.len().get() - 1] - ts[0]
    }

    /// Get a unit label for the data values.
    #[inline]
    #[must_use]
    pub const fn unit_label() -> &'static str {
        "ILD (dB)"
    }

    /// Compute a histogram of ILD values over time.
    ///
    /// Creates a 2D histogram where each column represents the distribution of ILD values
    /// for a given time frame, binned into dB bins. Values are raised to a power (exponent)
    /// to enhance peaks in the distribution.
    ///
    /// # Arguments
    ///
    /// * `num_bins` - Number of histogram bins (default: 400)
    /// * `db_range` - Range of dB values as (min, max) (default: (-24, 24))
    /// * `exponent` - Power to raise histogram values to enhance peaks (default: 3)
    /// * `energy_weighted` - If true, weight histogram by energy (magnitude sum)
    /// * `normalize` - If true, normalize each time frame's histogram to sum to 1
    ///
    /// # Returns
    ///
    /// A 2D array of shape (num_bins, n_frames) containing the histogram.
    #[must_use]
    pub fn histogram(
        &self,
        num_bins: Option<NonZeroUsize>,
        db_range: Option<(f64, f64)>,
        exponent: Option<i32>,
        energy_weighted: bool,
        normalize: bool,
    ) -> Array2<f64> {
        let num_bins = num_bins.unwrap_or_else(|| crate::nzu!(400)).get();
        let (min_db, max_db) = db_range.unwrap_or((-24.0, 24.0));
        let exponent = exponent.unwrap_or(3);
        let bin_width = (max_db - min_db) / num_bins as f64;

        let n_frames = self.n_frames().get();
        let n_freq_bins = self.n_bins().get();
        let mut histogram = Array2::zeros((num_bins, n_frames));

        for frame in 0..n_frames {
            for freq_bin in 0..n_freq_bins {
                let ild_value = self.data[(freq_bin, frame)].to_f64().unwrap_or(f64::NAN);

                // Skip NaN or out-of-range values
                if !ild_value.is_finite() || ild_value < min_db || ild_value > max_db {
                    continue;
                }

                let bin_idx = ((ild_value - min_db) / bin_width).floor() as usize;
                let bin_idx = bin_idx.min(num_bins - 1);

                // Energy weighting reserved for future use.
                let _ = energy_weighted;
                let weight = 1.0_f64;

                histogram[(bin_idx, frame)] += weight;
            }

            // Apply exponent to enhance peaks
            if exponent != 1 {
                for bin in 0..num_bins {
                    let val: f64 = histogram[(bin, frame)];
                    histogram[(bin, frame)] = val.powi(exponent);
                }
            }

            // Normalize if requested
            if normalize {
                let sum: f64 = histogram.column(frame).sum();
                if sum > 0.0 {
                    for bin in 0..num_bins {
                        histogram[(bin, frame)] /= sum;
                    }
                }
            }
        }

        histogram
    }
}

/// Parameters for computing Interaural Level Difference (ILD) spectrograms.
///
/// ILD represents the difference in sound intensity (in dB) between the left and right ears.
/// It is the primary cue for sound localization at high frequencies (typically above 1500 Hz),
/// where the head creates a significant acoustic shadow.
///
/// # Fields
///
/// * `spectrogram_params` - Base STFT parameters
/// * `start_freq` - Lower frequency bound (typically 1700 Hz for ILD)
/// * `end_freq` - Upper frequency bound (typically 4600 Hz for ILD)
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ILDSpectrogramParams {
    pub(crate) spectrogram_params: SpectrogramParams,
    pub(crate) start_freq: f64,
    pub(crate) end_freq: f64,
}

impl ILDSpectrogramParams {
    /// Create new ILD spectrogram parameters.
    ///
    /// # Arguments
    ///
    /// * `spec_params` - Base spectrogram parameters
    /// * `start_freq` - Lower frequency bound in Hz
    /// * `stop_freq` - Upper frequency bound in Hz
    ///
    /// Each frequency rounds to the nearest STFT bin. The output covers the bins from
    /// the start bin up to, but not including, the stop bin (see [`Self::bin_range`]).
    ///
    /// # Errors
    ///
    /// Returns `SpectrogramError::InvalidInput` if:
    /// - The sample rate or either frequency is not positive and finite
    /// - `start_freq >= stop_freq`
    /// - `stop_freq` is above the Nyquist frequency (sample_rate / 2)
    /// - Both frequencies round to the same bin
    pub fn new(
        spec_params: SpectrogramParams,
        start_freq: f64,
        stop_freq: f64,
    ) -> SpectrogramResult<Self> {
        checked_bin_range(&spec_params, start_freq, stop_freq, false)?;
        Ok(Self {
            spectrogram_params: spec_params,
            start_freq,
            end_freq: stop_freq,
        })
    }

    /// Base spectrogram parameters.
    #[inline]
    #[must_use]
    pub const fn spectrogram_params(&self) -> &SpectrogramParams {
        &self.spectrogram_params
    }

    /// Lower frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn start_freq(&self) -> f64 {
        self.start_freq
    }

    /// Upper frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn end_freq(&self) -> f64 {
        self.end_freq
    }

    /// STFT bins (rows) the spectrogram covers. Its length is the number of output rows.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`]. Parameters built with `new` always
    /// succeed; deserialized parameters may not.
    #[inline]
    pub fn bin_range(&self) -> SpectrogramResult<Range<usize>> {
        checked_bin_range(
            &self.spectrogram_params,
            self.start_freq,
            self.end_freq,
            false,
        )
    }
}

/// Compute the Interaural Level Difference (ILD) spectrogram in dB.
///
/// ILD is computed as -20 * log10(right/left), representing the intensity difference
/// between ears in decibels. Positive values indicate the left channel is louder,
/// negative values indicate the right channel is louder.
///
/// # Arguments
///
/// * `audio` - Array of two audio channels [left, right]
/// * `params` - ILD spectrogram parameters
/// * `plan` - Mutable STFT plan for efficient computation
///
/// # Returns
///
/// An `IldSpectrogram` containing ILD values in dB with associated frequency and time axes.
///
/// # Errors
///
/// Returns an error if the STFT computation fails, or if `params` do not pass the
/// checks of their `new` constructor (possible for deserialized parameters).
#[inline]
pub fn compute_ild_spectrogram<T: Sample>(
    audio: [&NonEmptySlice<T>; 2],
    params: &ILDSpectrogramParams,
    plan: &mut StftPlan<T>,
) -> SpectrogramResult<IldSpectrogram<T>> {
    let Range {
        start: start_bin,
        end: stop_bin,
    } = params.bin_range()?;
    let bin_width = params.spectrogram_params.sample_rate_hz
        / params.spectrogram_params.stft().n_fft().get() as f64;

    let left = audio[0];
    let right = audio[1];
    let left_spec = plan.compute(left, &params.spectrogram_params)?;
    let right_spec = plan.compute(right, &params.spectrogram_params)?;

    let (left_mag, _) = magphase(&left_spec, crate::nzu!(1));
    let (right_mag, _) = magphase(&right_spec, crate::nzu!(1));

    let num_frames = left_mag.shape()[1];
    let num_bins = stop_bin - start_bin;

    // Slice to frequency range
    let left_mag_slice = left_mag.slice(ndarray::s![start_bin..stop_bin, ..]);
    let right_mag_slice = right_mag.slice(ndarray::s![start_bin..stop_bin, ..]);

    let mut ild_spectrogram = Array2::from_elem((num_bins, num_frames), T::nan());

    #[cfg(feature = "rayon")]
    Zip::indexed(ild_spectrogram.view_mut()).par_for_each(|(bin_idx, frame), o| {
        let left_val = left_mag_slice[(bin_idx, frame)];
        let right_val = right_mag_slice[(bin_idx, frame)];

        // Mask out low intensity (sum < 0, though this shouldn't happen with magnitudes)
        let intensity = left_val + right_val;
        if intensity > T::zero() && left_val > T::zero() && right_val > T::zero() {
            // ILD = 20 * log10(right / left), then negated as per binaspect
            *o = T::from_f64(-20.0) * (right_val / left_val).log10();
        }
    });

    #[cfg(not(feature = "rayon"))]
    Zip::indexed(ild_spectrogram.view_mut()).for_each(|(bin_idx, frame), o| {
        let left_val = left_mag_slice[(bin_idx, frame)];
        let right_val = right_mag_slice[(bin_idx, frame)];

        let intensity = left_val + right_val;
        if intensity > T::zero() && left_val > T::zero() && right_val > T::zero() {
            *o = T::from_f64(-20.0) * (right_val / left_val).log10();
        }
    });

    // Build frequency axis
    let frequencies: Vec<f64> = (start_bin..stop_bin)
        .map(|bin| bin as f64 * bin_width)
        .collect();
    let (frequencies, times) = axes(frequencies, &params.spectrogram_params, num_frames)?;

    Ok(IldSpectrogram {
        data: ild_spectrogram,
        params: params.clone(),
        frequencies,
        times,
        _unit: PhantomData,
    })
}

// ============================================================================
// ILR Spectrogram
// ============================================================================

/// Interaural Level Ratio (ILR) spectrogram.
///
/// ILR is a normalized measure of level differences between ears, providing
/// values in the range [-1, 1] rather than decibels.
///
/// # Units
///
/// Data values are **dimensionless** in the range [-1, 1].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IlrSpectrogram<T = f64> {
    /// ILR values with shape (n_bins, n_frames) in range [-1, 1]
    pub data: Array2<T>,
    /// Parameters used to compute this spectrogram
    params: ILRSpectrogramParams,
    /// Frequency values for each bin (Hz)
    frequencies: NonEmptyVec<f64>,
    /// Time values for each frame (seconds)
    times: NonEmptyVec<f64>,
    /// Unit type marker
    _unit: PhantomData<ILR>,
}

impl<T> AsRef<Array2<T>> for IlrSpectrogram<T> {
    #[inline]
    fn as_ref(&self) -> &Array2<T> {
        &self.data
    }
}

impl<T> Deref for IlrSpectrogram<T> {
    type Target = Array2<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T: Sample> IlrSpectrogram<T> {
    /// Get the number of frequency bins.
    #[inline]
    #[must_use]
    pub fn n_bins(&self) -> NonZeroUsize {
        // SAFETY: data has at least one row since frequencies is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.nrows()) }
    }

    /// Get the number of time frames.
    #[inline]
    #[must_use]
    pub fn n_frames(&self) -> NonZeroUsize {
        // SAFETY: data has at least one column since times is NonEmpty
        unsafe { NonZeroUsize::new_unchecked(self.data.ncols()) }
    }

    /// Get the parameters used to compute this spectrogram.
    #[inline]
    #[must_use]
    pub const fn params(&self) -> &ILRSpectrogramParams {
        &self.params
    }

    /// Get the frequency values for each bin.
    #[inline]
    #[must_use]
    pub fn frequencies(&self) -> &NonEmptySlice<f64> {
        &self.frequencies
    }

    /// Get the time values for each frame.
    #[inline]
    #[must_use]
    pub fn times(&self) -> &NonEmptySlice<f64> {
        &self.times
    }

    /// Get the frequency range covered by this spectrogram.
    #[inline]
    #[must_use]
    pub fn frequency_range(&self) -> (f64, f64) {
        let freqs = &*self.frequencies;
        (freqs[0], freqs[freqs.len().get() - 1])
    }

    /// Get the total duration of this spectrogram.
    #[inline]
    #[must_use]
    pub fn duration(&self) -> f64 {
        let ts = &*self.times;
        ts[ts.len().get() - 1] - ts[0]
    }

    /// Get a unit label for the data values.
    #[inline]
    #[must_use]
    pub const fn unit_label() -> &'static str {
        "ILR (normalized)"
    }

    /// Compute a histogram of ILR values over time.
    ///
    /// Creates a 2D histogram where each column represents the distribution of ILR values
    /// for a given time frame, binned into ratio bins. Values are raised to a power (exponent)
    /// to enhance peaks in the distribution.
    ///
    /// # Arguments
    ///
    /// * `num_bins` - Number of histogram bins (default: 400)
    /// * `ratio_range` - Range of ratio values as (min, max) (default: (-1, 1))
    /// * `exponent` - Power to raise histogram values to enhance peaks (default: 3)
    /// * `energy_weighted` - If true, weight histogram by energy (magnitude sum)
    /// * `normalize` - If true, normalize each time frame's histogram to sum to 1
    ///
    /// # Returns
    ///
    /// A 2D array of shape (num_bins, n_frames) containing the histogram.
    #[must_use]
    pub fn histogram(
        &self,
        num_bins: Option<NonZeroUsize>,
        ratio_range: Option<(f64, f64)>,
        exponent: Option<i32>,
        energy_weighted: bool,
        normalize: bool,
    ) -> Array2<f64> {
        let num_bins = num_bins.unwrap_or_else(|| crate::nzu!(400)).get();
        let (min_ratio, max_ratio) = ratio_range.unwrap_or((-1.0, 1.0));
        let exponent = exponent.unwrap_or(3);
        let bin_width = (max_ratio - min_ratio) / num_bins as f64;

        let n_frames = self.n_frames().get();
        let n_freq_bins = self.n_bins().get();
        let mut histogram = Array2::zeros((num_bins, n_frames));

        for frame in 0..n_frames {
            for freq_bin in 0..n_freq_bins {
                let ilr_value = self.data[(freq_bin, frame)].to_f64().unwrap_or(f64::NAN);

                // Skip NaN or out-of-range values
                if !ilr_value.is_finite() || ilr_value < min_ratio || ilr_value > max_ratio {
                    continue;
                }

                let bin_idx = ((ilr_value - min_ratio) / bin_width).floor() as usize;
                let bin_idx = bin_idx.min(num_bins - 1);

                // Energy weighting reserved for future use.
                let _ = energy_weighted;
                let weight = 1.0_f64;

                histogram[(bin_idx, frame)] += weight;
            }

            // Apply exponent to enhance peaks
            if exponent != 1 {
                for bin in 0..num_bins {
                    let val: f64 = histogram[(bin, frame)];
                    histogram[(bin, frame)] = val.powi(exponent);
                }
            }

            // Normalize if requested
            if normalize {
                let sum: f64 = histogram.column(frame).sum();
                if sum > 0.0 {
                    for bin in 0..num_bins {
                        histogram[(bin, frame)] /= sum;
                    }
                }
            }
        }

        histogram
    }
}

/// Parameters for computing Interaural Level Ratio (ILR) spectrograms.
///
/// ILR is a normalized measure of level differences between ears, providing values
/// in the range [-1, 1] rather than decibels. This can be more intuitive for
/// certain applications and avoids logarithmic scaling issues.
///
/// # Fields
///
/// * `spectrogram_params` - Base STFT parameters
/// * `start_freq` - Lower frequency bound
/// * `end_freq` - Upper frequency bound
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ILRSpectrogramParams {
    pub(crate) spectrogram_params: SpectrogramParams,
    pub(crate) start_freq: f64,
    pub(crate) end_freq: f64,
}

impl ILRSpectrogramParams {
    /// Create new ILR spectrogram parameters.
    ///
    /// # Arguments
    ///
    /// * `spec_params` - Base spectrogram parameters
    /// * `start_freq` - Lower frequency bound in Hz
    /// * `stop_freq` - Upper frequency bound in Hz
    ///
    /// Each frequency rounds to the nearest STFT bin. The output covers the bins from
    /// the start bin up to, but not including, the stop bin (see [`Self::bin_range`]).
    ///
    /// # Errors
    ///
    /// Returns `SpectrogramError::InvalidInput` if:
    /// - The sample rate or either frequency is not positive and finite
    /// - `start_freq >= stop_freq`
    /// - `stop_freq` is above the Nyquist frequency (sample_rate / 2)
    /// - Both frequencies round to the same bin
    pub fn new(
        spec_params: SpectrogramParams,
        start_freq: f64,
        stop_freq: f64,
    ) -> SpectrogramResult<Self> {
        checked_bin_range(&spec_params, start_freq, stop_freq, false)?;
        Ok(Self {
            spectrogram_params: spec_params,
            start_freq,
            end_freq: stop_freq,
        })
    }

    /// Base spectrogram parameters.
    #[inline]
    #[must_use]
    pub const fn spectrogram_params(&self) -> &SpectrogramParams {
        &self.spectrogram_params
    }

    /// Lower frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn start_freq(&self) -> f64 {
        self.start_freq
    }

    /// Upper frequency bound in Hz.
    #[inline]
    #[must_use]
    pub const fn end_freq(&self) -> f64 {
        self.end_freq
    }

    /// STFT bins (rows) the spectrogram covers. Its length is the number of output rows.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`]. Parameters built with `new` always
    /// succeed; deserialized parameters may not.
    #[inline]
    pub fn bin_range(&self) -> SpectrogramResult<Range<usize>> {
        checked_bin_range(
            &self.spectrogram_params,
            self.start_freq,
            self.end_freq,
            false,
        )
    }
}

/// Compute the Interaural Level Ratio (ILR) spectrogram.
///
/// ILR provides a normalized measure of level differences in the range [-1, 1].
/// The transformation is:
/// - If right/left < 1: ILR = 1 - right/left (positive, left louder)
/// - If right/left ≥ 1: ILR = -(1 - left/right) (negative, right louder)
///
/// # Arguments
///
/// * `audio` - Array of two audio channels [left, right]
/// * `params` - ILR spectrogram parameters
/// * `plan` - Mutable STFT plan for efficient computation
///
/// # Returns
///
/// An `IlrSpectrogram` containing ILR values in [-1, 1] with associated frequency and time axes.
///
/// # Errors
///
/// Returns an error if the STFT computation fails, or if `params` do not pass the
/// checks of their `new` constructor (possible for deserialized parameters).
#[inline]
pub fn compute_ilr_spectrogram<T: Sample>(
    audio: [&NonEmptySlice<T>; 2],
    params: &ILRSpectrogramParams,
    plan: &mut StftPlan<T>,
) -> SpectrogramResult<IlrSpectrogram<T>> {
    let Range {
        start: start_bin,
        end: stop_bin,
    } = params.bin_range()?;
    let bin_width = params.spectrogram_params.sample_rate_hz
        / params.spectrogram_params.stft().n_fft().get() as f64;

    let left = audio[0];
    let right = audio[1];
    let left_spec = plan.compute(left, &params.spectrogram_params)?;
    let right_spec = plan.compute(right, &params.spectrogram_params)?;

    let (left_mag, _) = magphase(&left_spec, crate::nzu!(1));
    let (right_mag, _) = magphase(&right_spec, crate::nzu!(1));

    let num_frames = left_mag.shape()[1];
    let num_bins = stop_bin - start_bin;

    // Slice to frequency range
    let left_mag_slice = left_mag.slice(ndarray::s![start_bin..stop_bin, ..]);
    let right_mag_slice = right_mag.slice(ndarray::s![start_bin..stop_bin, ..]);

    let mut ilr_spectrogram = Array2::from_elem((num_bins, num_frames), T::nan());

    #[cfg(feature = "rayon")]
    Zip::indexed(ilr_spectrogram.view_mut()).par_for_each(|(bin_idx, frame), o| {
        let left_val = left_mag_slice[(bin_idx, frame)];
        let right_val = right_mag_slice[(bin_idx, frame)];

        let intensity = left_val + right_val;
        if intensity > T::zero() && left_val > T::zero() && right_val > T::zero() {
            let ratio = right_val / left_val;

            // Transform: values < 1 => 1 - ratio, values >= 1 => -(1 - 1/ratio)
            if ratio < T::one() {
                *o = T::one() - ratio;
            } else {
                *o = -(T::one() - T::one() / ratio);
            }
        }
    });

    #[cfg(not(feature = "rayon"))]
    Zip::indexed(ilr_spectrogram.view_mut()).for_each(|(bin_idx, frame), o| {
        let left_val = left_mag_slice[(bin_idx, frame)];
        let right_val = right_mag_slice[(bin_idx, frame)];

        let intensity = left_val + right_val;
        if intensity > T::zero() && left_val > T::zero() && right_val > T::zero() {
            let ratio = right_val / left_val;

            if ratio < T::one() {
                *o = T::one() - ratio;
            } else {
                *o = -(T::one() - T::one() / ratio);
            }
        }
    });

    // Build frequency axis
    let frequencies: Vec<f64> = (start_bin..stop_bin)
        .map(|bin| bin as f64 * bin_width)
        .collect();
    let (frequencies, times) = axes(frequencies, &params.spectrogram_params, num_frames)?;

    Ok(IlrSpectrogram {
        data: ilr_spectrogram,
        params: params.clone(),
        frequencies,
        times,
        _unit: PhantomData,
    })
}

// ============================================================================
// Diff Functions
// ============================================================================

#[inline]
pub(crate) fn median<T: Sample>(arr: &Array1<T>) -> T {
    let mut sorted: Vec<T> = arr.iter().filter(|x| x.is_finite()).copied().collect();
    // Only finite values remain, so `partial_cmp` always returns `Some`.
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let len = sorted.len();
    if len == 0 {
        return T::nan();
    }
    if len.is_multiple_of(2) {
        (sorted[len / 2 - 1] + sorted[len / 2]) / T::from_f64(2.0)
    } else {
        sorted[len / 2]
    }
}

/// Compute the difference between two ITD spectrograms.
///
/// # Returns
///
/// A tuple of `(itd_time_diff, mean_diff_degrees, mean_diff_itd)` where:
/// - `itd_time_diff` is a 1D array of mean ITD differences per frame
/// - `mean_diff_degrees` is the mean absolute difference converted to degrees
/// - `mean_diff_itd` is the median ITD difference across frames
///
/// # Errors
///
/// Returns an error if either ITD spectrogram computation fails.
#[inline]
pub fn compute_itd_spectrogram_diff<T: Sample>(
    reference: [&NonEmptySlice<T>; 2],
    test: [&NonEmptySlice<T>; 2],
    params: &ITDSpectrogramParams,
    plan: &mut StftPlan<T>,
) -> SpectrogramResult<(Array1<T>, T, T)> {
    let ref_itd = compute_itd_spectrogram(reference, params, plan)?;
    let test_itd = compute_itd_spectrogram(test, params, plan)?;

    let diff = &test_itd.data - &ref_itd.data;

    // Mean over frequency bins (axis 0) for each frame; computed manually as
    // sum / count to avoid requiring `FromPrimitive` on `T` (matches `mean_axis`).
    let n_bins = T::from_usize(diff.nrows());
    let col_means: Array1<T> = diff.sum_axis(Axis(0)).mapv(|s| s / n_bins);

    let mapped = col_means.mapv(|x| x.abs() * T::from_f64(1.0 / 0.00086) * T::from_f64(90.0));
    let mean_diff_degrees = mapped.sum() / T::from_usize(mapped.len());

    let mean_diff_itd = median(&col_means);

    Ok((col_means, mean_diff_degrees, mean_diff_itd))
}

/// Compute the difference between two ILR spectrograms.
///
/// # Returns
///
/// A tuple of `(ilr_time_diff, mean_diff)` where:
/// - `ilr_time_diff` is a 1D array of mean ILR differences per frame
/// - `mean_diff` is the mean absolute difference across frames
///
/// # Errors
///
/// Returns an error if either ILR spectrogram computation fails.
#[inline]
pub fn compute_ilr_spectrogram_diff<T: Sample>(
    reference: [&NonEmptySlice<T>; 2],
    test: [&NonEmptySlice<T>; 2],
    params: &ILRSpectrogramParams,
    plan: &mut StftPlan<T>,
) -> SpectrogramResult<(Array1<T>, T)> {
    let ref_ilr = compute_ilr_spectrogram(reference, params, plan)?;
    let test_ilr = compute_ilr_spectrogram(test, params, plan)?;

    let diff = &test_ilr.data - &ref_ilr.data;

    let n_frames = diff.ncols();
    let col_means: Array1<T> = (0..n_frames)
        .map(|frame| {
            let col = diff.column(frame);
            let (sum, count) = col
                .iter()
                .filter(|x| !x.is_nan())
                .fold((T::zero(), 0usize), |(s, c), x| (s + *x, c + 1));
            if count == 0 {
                T::nan()
            } else {
                sum / T::from_usize(count)
            }
        })
        .collect();

    let mean_diff = {
        let (sum, count) = col_means
            .iter()
            .filter(|x| !x.is_nan())
            .fold((T::zero(), 0usize), |(s, c), x| (s + x.abs(), c + 1));
        if count == 0 {
            T::nan()
        } else {
            sum / T::from_usize(count)
        }
    };

    Ok((col_means, mean_diff))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StftParams, StftPlan, WindowType};

    fn stereo<T: Sample>(n: usize) -> (Vec<T>, Vec<T>) {
        // Deterministic, slightly decorrelated L/R signals.
        let left: Vec<T> = (0..n)
            .map(|i| T::from_f64((i as f64 * 0.05).sin()))
            .collect();
        let right: Vec<T> = (0..n)
            .map(|i| T::from_f64((i as f64).mul_add(0.05, 0.3).sin()))
            .collect();
        (left, right)
    }

    fn itd_params() -> ITDSpectrogramParams {
        let stft = StftParams::new(
            crate::nzu!(512),
            crate::nzu!(256),
            WindowType::Hanning,
            true,
        )
        .unwrap();
        let params = SpectrogramParams::new(stft, 16000.0).unwrap();
        ITDSpectrogramParams::new(params, 100.0, 4000.0, None).unwrap()
    }

    fn run_itd<T: Sample>() -> ItdSpectrogram<T> {
        let (l, r) = stereo::<T>(4096);
        let ls = NonEmptySlice::new(&l).unwrap();
        let rs = NonEmptySlice::new(&r).unwrap();
        let params = itd_params();
        let mut plan = StftPlan::<T>::new(&params.spectrogram_params).unwrap();
        compute_itd_spectrogram([ls, rs], &params, &mut plan).unwrap()
    }

    #[test]
    fn itd_generic_f64_matches_finite() {
        let spec = run_itd::<f64>();
        assert!(spec.data.iter().all(|v| v.is_finite()));
        assert_eq!(spec.data.nrows(), spec.frequencies().len().get());
    }

    #[cfg(feature = "realfft")] // f32 needs the realfft backend
    #[test]
    fn itd_generic_f32_smoke() {
        let spec = run_itd::<f32>();
        assert!(spec.data.iter().all(|v| v.is_finite()));
        assert_eq!(spec.data.nrows(), spec.frequencies().len().get());
    }

    /// n_fft 512 at 16 kHz: bins are 31.25 Hz wide.
    fn spec_params_512() -> SpectrogramParams {
        let stft = StftParams::new(
            crate::nzu!(512),
            crate::nzu!(256),
            WindowType::Hanning,
            true,
        )
        .unwrap();
        SpectrogramParams::new(stft, 16000.0).unwrap()
    }

    #[test]
    fn params_reject_range_inside_one_bin() {
        // 100 Hz and 101 Hz both round to bin 3.
        let p = spec_params_512();
        assert!(ITDSpectrogramParams::new(p.clone(), 100.0, 101.0, None).is_err());
        assert!(IPDSpectrogramParams::new(p.clone(), 100.0, 101.0, false).is_err());
        assert!(ILDSpectrogramParams::new(p.clone(), 100.0, 101.0).is_err());
        assert!(ILRSpectrogramParams::new(p, 100.0, 101.0).is_err());
    }

    #[test]
    fn itd_params_reject_start_at_dc_bin() {
        // 10 Hz rounds to bin 0, where the ITD divides by zero.
        let p = spec_params_512();
        assert!(ITDSpectrogramParams::new(p.clone(), 10.0, 1000.0, None).is_err());
        assert!(ITDSpectrogramParams::new(p.clone(), 15.625, 1000.0, None).is_ok());
        // The other cues are defined at bin 0.
        assert!(IPDSpectrogramParams::new(p, 10.0, 1000.0, false).is_ok());
    }

    #[test]
    fn params_reject_non_finite_frequencies() {
        let p = spec_params_512();
        assert!(ITDSpectrogramParams::new(p.clone(), f64::NAN, 1000.0, None).is_err());
        assert!(IPDSpectrogramParams::new(p.clone(), 100.0, f64::NAN, false).is_err());
        assert!(ILDSpectrogramParams::new(p.clone(), f64::NAN, f64::NAN).is_err());
        assert!(ILRSpectrogramParams::new(p, 100.0, f64::INFINITY).is_err());
    }

    #[test]
    fn compute_returns_error_for_unchecked_params() {
        // Params built without `new` (as deserialization can) must not panic.
        let (l, r) = stereo::<f64>(4096);
        let ls = NonEmptySlice::new(&l).unwrap();
        let rs = NonEmptySlice::new(&r).unwrap();
        let p = spec_params_512();
        let mut plan = StftPlan::<f64>::new(&p).unwrap();

        let itd_one_bin = ITDSpectrogramParams {
            spectrogram_params: p.clone(),
            start_freq: 100.0,
            end_freq: 101.0,
            magphase_power: crate::nzu!(1),
        };
        assert!(compute_itd_spectrogram([ls, rs], &itd_one_bin, &mut plan).is_err());

        let itd_dc = ITDSpectrogramParams {
            spectrogram_params: p.clone(),
            start_freq: 10.0,
            end_freq: 1000.0,
            magphase_power: crate::nzu!(1),
        };
        assert!(compute_itd_spectrogram([ls, rs], &itd_dc, &mut plan).is_err());

        let ipd = IPDSpectrogramParams {
            spectrogram_params: p.clone(),
            start_freq: 100.0,
            end_freq: 101.0,
            wrapped: true,
        };
        assert!(compute_ipd_spectrogram([ls, rs], &ipd, &mut plan).is_err());

        let ild = ILDSpectrogramParams {
            spectrogram_params: p.clone(),
            start_freq: 100.0,
            end_freq: 101.0,
        };
        assert!(compute_ild_spectrogram([ls, rs], &ild, &mut plan).is_err());

        let ilr = ILRSpectrogramParams {
            spectrogram_params: p.clone(),
            start_freq: 100.0,
            end_freq: 101.0,
        };
        assert!(compute_ilr_spectrogram([ls, rs], &ilr, &mut plan).is_err());

        // Above Nyquist would slice past the last STFT row.
        let ilr_high = ILRSpectrogramParams {
            spectrogram_params: p,
            start_freq: 100.0,
            end_freq: 20000.0,
        };
        assert!(compute_ilr_spectrogram([ls, rs], &ilr_high, &mut plan).is_err());
    }

    #[test]
    #[allow(clippy::float_cmp)] // getters return the stored value unchanged
    fn params_getters_return_inputs() {
        let p = spec_params_512();
        let itd =
            ITDSpectrogramParams::new(p.clone(), 100.0, 4000.0, Some(crate::nzu!(2))).unwrap();
        assert_eq!(itd.start_freq(), 100.0);
        assert_eq!(itd.end_freq(), 4000.0);
        assert_eq!(itd.magphase_power().get(), 2);
        assert_eq!(itd.spectrogram_params().sample_rate_hz(), 16000.0);
        assert_eq!(itd.bin_range().unwrap(), 3..128);

        let ipd = IPDSpectrogramParams::new(p.clone(), 100.0, 4000.0, true).unwrap();
        assert_eq!(
            (ipd.start_freq(), ipd.end_freq(), ipd.wrapped()),
            (100.0, 4000.0, true)
        );
        assert_eq!(ipd.spectrogram_params().stft().n_fft().get(), 512);
        assert_eq!(ipd.bin_range().unwrap(), 3..128);

        let ild = ILDSpectrogramParams::new(p.clone(), 1700.0, 4600.0).unwrap();
        assert_eq!((ild.start_freq(), ild.end_freq()), (1700.0, 4600.0));
        assert_eq!(ild.spectrogram_params().sample_rate_hz(), 16000.0);
        assert_eq!(ild.bin_range().unwrap(), 54..147);

        let ilr = ILRSpectrogramParams::new(p, 1700.0, 4600.0).unwrap();
        assert_eq!((ilr.start_freq(), ilr.end_freq()), (1700.0, 4600.0));
        assert_eq!(ilr.spectrogram_params().sample_rate_hz(), 16000.0);
        assert_eq!(ilr.bin_range().unwrap(), 54..147);
    }

    #[cfg(feature = "realfft")] // f32 needs the realfft backend
    #[test]
    fn itd_f32_approximates_f64() {
        // The f32 and f64 paths run the same algorithm; results should agree
        // to within f32 precision over the masked region.
        let s64 = run_itd::<f64>();
        let s32 = run_itd::<f32>();
        assert_eq!(s64.data.dim(), s32.data.dim());
        for (a, b) in s64.data.iter().zip(s32.data.iter()) {
            assert!((a - f64::from(*b)).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
