use num_complex::Complex;

use crate::{SpectrogramError, SpectrogramResult};

/// Output size for a real-to-complex FFT of length `n`.
///
/// # Arguments
///
/// * `n` - Length of the real input
///
/// # Returns
///
/// Length of the complex output slice required for the FFT.
#[inline]
#[must_use]
pub const fn r2c_output_size(n: usize) -> usize {
    n / 2 + 1
}
/// A planned real-to-complex FFT for a fixed transform length.
///
/// Plans must:
/// - own any internal scratch buffers
/// - be reusable across many calls
/// - perform no heap allocation during `process`
pub trait R2cPlan<T = f64> {
    fn n_fft(&self) -> usize;
    fn output_len(&self) -> usize;

    /// Process real input to complex output.
    ///
    /// # Arguments
    ///
    /// * `input` - Real time domain input
    /// * `output` - Complex frequency domain output
    ///
    /// # Returns
    ///
    /// Ok(()) if successful, or SpectrogramError if dimensions are invalid.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
    fn process(&mut self, input: &[T], output: &mut [Complex<T>]) -> SpectrogramResult<()>;
}

/// Planner that can construct FFT plans.
pub trait R2cPlanner<T = f64> {
    type Plan: R2cPlan<T>;

    /// Plan a real-to-complex FFT.
    ///
    /// # Arguments
    ///
    /// * `n_fft` - FFT size
    ///
    /// # Returns
    ///
    /// A plan that can perform the FFT.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError if planning fails.
    fn plan_r2c(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan>;
}

/// A planned complex-to-real inverse FFT for a fixed transform length.
pub trait C2rPlan<T = f64> {
    /// FFT size
    ///
    /// # Returns
    ///
    /// Length of the FFT.
    fn n_fft(&self) -> usize;

    /// Input length for complex-to-real inverse FFT is r2c_output_size(n_fft)
    ///
    /// # Returns
    ///
    /// Length of the complex input slice required for the inverse FFT.
    fn input_len(&self) -> usize;

    /// Process complex input to real output.
    ///
    /// # Arguments
    ///
    /// * `input` - Complex frequency domain input
    /// * `output` - Real time domain output
    ///
    /// # Returns
    ///
    /// Ok(()) if successful, or SpectrogramError if dimensions are invalid.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
    fn process(&mut self, input: &[Complex<T>], output: &mut [T]) -> SpectrogramResult<()>;
}

/// Planner that can construct inverse FFT plans.
pub trait C2rPlanner<T = f64> {
    type Plan: C2rPlan<T>;

    /// Plan a complex-to-real inverse FFT.
    ///
    /// # Arguments
    ///
    /// * `n_fft` - FFT size
    ///
    /// # Returns
    ///
    /// A plan that can perform the inverse FFT.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError if planning fails.
    fn plan_c2r(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan>;
}

/// A planned complex-to-complex FFT for a fixed transform length.
///
/// The transform is **in-place**: input is overwritten with output.
/// Plans must own internal scratch buffers and perform no heap allocation during `forward`/`inverse`.
///
/// Normalization: neither `forward` nor `inverse` normalizes. The caller is responsible
/// for dividing by N after an inverse transform if a round-trip is desired.
pub trait C2cPlan<T = f64>: Send {
    fn n_fft(&self) -> usize;
    /// Forward DFT: `X[k] = Σ x[n] exp(−2πi·k·n/N)`
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer length doesn't match the plan size.
    fn forward(&mut self, buf: &mut [Complex<T>]) -> SpectrogramResult<()>;
    /// Inverse DFT (unnormalized): `x[n] = Σ X[k] exp(+2πi·k·n/N)`
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer length doesn't match the plan size.
    fn inverse(&mut self, buf: &mut [Complex<T>]) -> SpectrogramResult<()>;
}

// ============================================================================
// 2D FFT Traits
// ============================================================================

/// Output size for a 2D real-to-complex FFT of dimensions (nrows, ncols).
/// The output has shape (nrows, ncols/2 + 1) due to Hermitian symmetry.
///
/// # Arguments
///
/// * `nrows` - Number of rows in the input
/// * `ncols` - Number of columns in the input
///
/// # Returns
///
/// A tuple (out_rows, out_cols) representing the output dimensions.
#[inline]
#[must_use]
pub const fn r2c_output_size_2d(nrows: usize, ncols: usize) -> (usize, usize) {
    (nrows, ncols / 2 + 1)
}

/// A planned 2D real-to-complex FFT for fixed dimensions.
///
/// Plans must:
/// - own any internal scratch buffers
/// - be reusable across many calls
/// - perform no heap allocation during `process`
pub trait R2cPlan2d<T = f64> {
    /// Process 2D real input to complex output.
    ///
    /// # Arguments
    ///
    /// * `input` - nrows x ncols real values (row-major, flat slice)
    /// * `output` - nrows x (ncols/2 + 1) complex values (row-major, flat slice)
    ///
    /// # Returns
    ///
    /// Ok(()) if successful, or SpectrogramError if dimensions are invalid.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
    fn process(&mut self, input: &[T], output: &mut [Complex<T>]) -> SpectrogramResult<()>;
}

/// Planner that can construct 2D FFT plans.
pub trait R2cPlanner2d<T = f64> {
    type Plan: R2cPlan2d<T>;

    /// Plan a 2D real-to-complex FFT.
    ///
    ///  # Arguments
    ///
    /// * `nrows` - Number of rows in the input
    /// * `ncols` - Number of columns in the input
    ///
    /// # Returns
    ///
    /// A plan that can perform the 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError if planning fails.
    fn plan_r2c_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan>;
}

/// A planned 2D complex-to-real inverse FFT for fixed dimensions.
pub trait C2rPlan2d<T = f64> {
    /// Process 2D complex input to real output.
    ///
    /// # Arguments
    ///
    /// * `input` - nrows x (ncols/2 + 1) complex values (row-major, flat slice)
    /// * `output` - nrows x ncols real values (row-major, flat slice)
    ///
    /// # Returns
    ///
    /// Ok(()) if successful, or SpectrogramError if dimensions are invalid.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
    fn process(&mut self, input: &[Complex<T>], output: &mut [T]) -> SpectrogramResult<()>;
}

/// Planner that can construct 2D inverse FFT plans.
pub trait C2rPlanner2d<T = f64> {
    type Plan: C2rPlan2d<T>;

    /// Plan a 2D complex-to-real inverse FFT.
    ///
    /// # Arguments
    ///
    /// * `nrows` - Number of rows in the output
    /// * `ncols` - Number of columns in the output
    ///
    /// # Returns
    ///
    /// A plan that can perform the 2D inverse FFT.
    ///
    /// # Errors
    ///
    /// Returns SpectrogramError if planning fails.
    fn plan_c2r_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan>;
}

/// Validate 1D FFT input/output dimensions.
///
/// # Arguments
///
/// * `n_fft` - FFT size
/// * `input` - Input slice of real values
/// * `output` - Output slice of complex values
///
/// # Returns
///
/// Ok(()) if dimensions are valid, or SpectrogramError if not.
///
/// # Errors
///
/// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
#[inline]
pub const fn validate_fft_io<T>(
    n_fft: usize,
    input: &[T],
    output: &[Complex<T>],
) -> SpectrogramResult<()> {
    if input.len() != n_fft {
        return Err(SpectrogramError::dimension_mismatch(n_fft, input.len()));
    }

    let expected_out = r2c_output_size(n_fft);
    if output.len() != expected_out {
        return Err(SpectrogramError::dimension_mismatch(
            expected_out,
            output.len(),
        ));
    }

    Ok(())
}

/// Validate 2D FFT input/output dimensions.
///
/// # Arguments
///
/// * `nrows` - Number of rows in the input
/// * `ncols` - Number of columns in the input
/// * `input` - Input slice of real values
/// * `output` - Output slice of complex values
///
/// # Returns
///
/// Ok(()) if dimensions are valid, or SpectrogramError if not.
///
/// # Errors
///
/// Returns SpectrogramError::dimension_mismatch if input or output lengths do not match expected sizes.
#[inline]
pub const fn validate_fft_io_2d<T>(
    nrows: usize,
    ncols: usize,
    input: &[T],
    output: &[Complex<T>],
) -> SpectrogramResult<()> {
    let input_len = nrows * ncols;
    if input.len() != input_len {
        return Err(SpectrogramError::dimension_mismatch(input_len, input.len()));
    }

    let (out_rows, out_cols) = r2c_output_size_2d(nrows, ncols);
    let output_len = out_rows * out_cols;
    if output.len() != output_len {
        return Err(SpectrogramError::dimension_mismatch(
            output_len,
            output.len(),
        ));
    }

    Ok(())
}

#[cfg(feature = "realfft")]
pub mod realfft_backend {
    use std::collections::HashMap;
    use std::sync::Arc;

    use num_complex::Complex;
    pub use realfft::{ComplexToReal, FftNum, RealFftPlanner as InnerPlanner, RealToComplex};

    use crate::fft_backend::{
        C2rPlan, C2rPlanner, R2cPlan, R2cPlanner, r2c_output_size, validate_fft_io,
    };
    use crate::{SpectrogramError, SpectrogramResult};

    /// RealFftPlanner
    ///
    /// Wraps the realfft::RealFftPlanner and adds caching for created plans.
    ///
    /// This planner maintains separate caches for forward (real-to-complex)
    /// and inverse (complex-to-real) FFT plans to avoid redundant plan creation.
    pub struct RealFftPlanner<T: FftNum = f64> {
        inner: InnerPlanner<T>,
        cache_r2c: HashMap<usize, Arc<dyn RealToComplex<T>>>,
        cache_c2r: HashMap<usize, Arc<dyn ComplexToReal<T>>>,
    }

    impl<T: FftNum> Default for RealFftPlanner<T> {
        #[inline]
        fn default() -> Self {
            Self {
                inner: InnerPlanner::<T>::new(),
                cache_r2c: HashMap::new(),
                cache_c2r: HashMap::new(),
            }
        }
    }

    impl<T: FftNum> RealFftPlanner<T> {
        /// Create a new RealFftPlanner with empty caches.
        ///
        /// # Returns
        ///
        /// A new instance of `RealFftPlanner` with empty caches.
        #[inline]
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        pub(crate) fn get_or_create(&mut self, n_fft: usize) -> Arc<dyn RealToComplex<T>> {
            if let Some(p) = self.cache_r2c.get(&n_fft) {
                return p.clone();
            }
            let p = self.inner.plan_fft_forward(n_fft);
            self.cache_r2c.insert(n_fft, p.clone());
            p
        }

        pub(crate) fn get_or_create_inverse(&mut self, n_fft: usize) -> Arc<dyn ComplexToReal<T>> {
            if let Some(p) = self.cache_c2r.get(&n_fft) {
                return p.clone();
            }
            let p = self.inner.plan_fft_inverse(n_fft);
            self.cache_c2r.insert(n_fft, p.clone());
            p
        }
    }

    /// Real-to-Complex FFT Plan
    ///
    /// Implements a plan for performing FFTs from real time domain to complex frequency domain.=
    #[derive(Clone)]
    pub struct RealFftPlan<T: FftNum = f64> {
        n_fft: usize,
        plan: Arc<dyn RealToComplex<T>>,
        scratch: Vec<T>,
    }

    impl<T: FftNum> RealFftPlan<T> {
        pub(crate) fn new(n_fft: usize, plan: Arc<dyn RealToComplex<T>>) -> Self {
            Self {
                n_fft,
                plan,
                scratch: vec![T::zero(); n_fft],
            }
        }
    }

    impl<T: FftNum> R2cPlan<T> for RealFftPlan<T> {
        #[inline]
        fn n_fft(&self) -> usize {
            self.n_fft
        }

        #[inline]
        fn output_len(&self) -> usize {
            r2c_output_size(self.n_fft)
        }

        #[inline]
        fn process(&mut self, input: &[T], output: &mut [Complex<T>]) -> SpectrogramResult<()> {
            validate_fft_io(self.n_fft, input, output)?;

            self.scratch.copy_from_slice(input);

            self.plan
                .process(&mut self.scratch, output)
                .map_err(|e| SpectrogramError::fft_backend("realfft", format!("{e:?}")))
        }
    }

    impl<T: FftNum> R2cPlanner<T> for RealFftPlanner<T> {
        type Plan = RealFftPlan<T>;

        #[inline]
        fn plan_r2c(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan> {
            let plan = self.get_or_create(n_fft);
            Ok(RealFftPlan::new(n_fft, plan))
        }
    }

    // ── Complex-to-Complex plans (f64 and f32) ────────────────────────────────

    /// Complex-to-complex FFT plan (f64) backed by rustfft.
    ///
    /// Both forward and inverse directions share a single scratch buffer sized to
    /// the larger of the two inplace scratch requirements.
    pub struct RealFftC2cPlan<T: rustfft::FftNum = f64> {
        n_fft: usize,
        fwd: Arc<dyn rustfft::Fft<T>>,
        inv: Arc<dyn rustfft::Fft<T>>,
        scratch: Vec<Complex<T>>,
    }

    impl<T: rustfft::FftNum> RealFftC2cPlan<T> {
        /// Create a C2c plan for transform size `n_fft`.
        #[must_use]
        pub fn new(n_fft: usize) -> Self {
            let mut p = RustFftPlanner::<T>::new();
            let fwd = p.plan_fft_forward(n_fft);
            let inv = p.plan_fft_inverse(n_fft);
            let scratch_len = fwd
                .get_inplace_scratch_len()
                .max(inv.get_inplace_scratch_len());
            Self {
                n_fft,
                fwd,
                inv,
                scratch: vec![Complex::new(T::zero(), T::zero()); scratch_len],
            }
        }
    }

    impl<T: rustfft::FftNum> crate::fft_backend::C2cPlan<T> for RealFftC2cPlan<T> {
        #[inline]
        fn n_fft(&self) -> usize {
            self.n_fft
        }

        #[inline]
        fn forward(&mut self, buf: &mut [Complex<T>]) -> SpectrogramResult<()> {
            if buf.len() != self.n_fft {
                return Err(SpectrogramError::dimension_mismatch(self.n_fft, buf.len()));
            }
            self.fwd.process_with_scratch(buf, &mut self.scratch);
            Ok(())
        }

        #[inline]
        fn inverse(&mut self, buf: &mut [Complex<T>]) -> SpectrogramResult<()> {
            if buf.len() != self.n_fft {
                return Err(SpectrogramError::dimension_mismatch(self.n_fft, buf.len()));
            }
            self.inv.process_with_scratch(buf, &mut self.scratch);
            Ok(())
        }
    }

    // SAFETY: rustfft::Fft<T> is Send; scratch is owned by the plan.
    unsafe impl<T: rustfft::FftNum> Send for RealFftC2cPlan<T> {}

    /// Complex-to-Real Inverse FFT Plan
    ///
    /// Implements a plan for performing inverse FFTs from complex frequency domain
    /// to real time domain.
    #[derive(Clone)]
    pub struct RealFftInversePlan<T: FftNum = f64> {
        n_fft: usize,
        plan: Arc<dyn ComplexToReal<T>>,
        scratch: Vec<Complex<T>>,
    }

    impl<T: FftNum> RealFftInversePlan<T> {
        pub(crate) fn new(n_fft: usize, plan: Arc<dyn ComplexToReal<T>>) -> Self {
            let scratch_len = r2c_output_size(n_fft);
            Self {
                n_fft,
                plan,
                scratch: vec![Complex::new(T::zero(), T::zero()); scratch_len],
            }
        }
    }

    impl<T: FftNum> C2rPlan<T> for RealFftInversePlan<T> {
        #[inline]
        fn n_fft(&self) -> usize {
            self.n_fft
        }

        #[inline]
        fn input_len(&self) -> usize {
            r2c_output_size(self.n_fft)
        }

        #[inline]
        fn process(&mut self, input: &[Complex<T>], output: &mut [T]) -> SpectrogramResult<()> {
            let expected_in = r2c_output_size(self.n_fft);
            if input.len() != expected_in {
                return Err(SpectrogramError::dimension_mismatch(
                    expected_in,
                    input.len(),
                ));
            }
            if output.len() != self.n_fft {
                return Err(SpectrogramError::dimension_mismatch(
                    self.n_fft,
                    output.len(),
                ));
            }

            self.scratch.copy_from_slice(input);

            self.plan
                .process(&mut self.scratch, output)
                .map_err(|e| SpectrogramError::fft_backend("realfft", format!("{e:?}")))?;

            // RealFFT inverse needs normalization
            let scale = T::one() / T::from_usize(self.n_fft).unwrap_or_else(T::one);
            for val in output.iter_mut() {
                *val = *val * scale;
            }

            Ok(())
        }
    }

    impl<T: FftNum> C2rPlanner<T> for RealFftPlanner<T> {
        type Plan = RealFftInversePlan<T>;

        #[inline]
        fn plan_c2r(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan> {
            let plan = self.get_or_create_inverse(n_fft);
            Ok(RealFftInversePlan::new(n_fft, plan))
        }
    }

    // ========================================================================
    // 2D FFT Implementation (Row-Column Decomposition)
    // ========================================================================

    #[cfg(feature = "realfft")]
    use rustfft::FftPlanner as RustFftPlanner;

    impl<T: FftNum> RealFftPlanner<T> {
        /// Get or create a complex-to-complex FFT plan for column transforms.
        pub(crate) fn get_or_create_complex(n: usize) -> Arc<dyn rustfft::Fft<T>> {
            // Use the inner RealFftPlanner's complex FFT planner
            // Note: realfft::RealFftPlanner wraps rustfft::FftPlanner
            // We need to create a separate planner for complex FFTs
            let mut complex_planner = RustFftPlanner::<T>::new();
            complex_planner.plan_fft_forward(n)
        }

        pub(crate) fn get_or_create_complex_inverse(n: usize) -> Arc<dyn rustfft::Fft<T>> {
            let mut complex_planner = RustFftPlanner::<T>::new();
            complex_planner.plan_fft_inverse(n)
        }
    }

    /// 2D Real-to-Complex FFT Plan
    ///
    /// Implements row-column decomposition:
    ///
    /// 1. Perform 1D real-to-complex FFTs on each row
    /// 2. Perform 1D complex-to-complex FFTs on each column of the intermediate result
    ///
    /// This plan owns scratch buffers for row and column transforms, as well as
    /// an intermediate buffer to hold the results after the row transforms.
    ///
    /// The process method performs the full 2D FFT in-place without additional allocations.
    #[derive(Clone)]
    pub struct RealFftPlan2d<T: FftNum = f64> {
        nrows: usize,
        ncols: usize,
        out_shape: (usize, usize),
        // Plans for row transforms (real -> complex, size ncols)
        row_plan: Arc<dyn RealToComplex<T>>,
        // Plans for column transforms (complex -> complex, size nrows)
        col_plan: Arc<dyn rustfft::Fft<T>>,
        // Scratch buffers
        scratch_row: Vec<T>,
        scratch_col: Vec<Complex<T>>,
        // Intermediate storage after row FFTs
        intermediate: Vec<Complex<T>>,
    }

    impl<T: FftNum> RealFftPlan2d<T> {
        pub(crate) fn new(
            nrows: usize,
            ncols: usize,
            row_plan: Arc<dyn RealToComplex<T>>,
            col_plan: Arc<dyn rustfft::Fft<T>>,
        ) -> Self {
            let out_shape = crate::fft_backend::r2c_output_size_2d(nrows, ncols);
            let intermediate_len = nrows * out_shape.1;

            Self {
                nrows,
                ncols,
                out_shape,
                row_plan,
                col_plan,
                scratch_row: vec![T::zero(); ncols],
                scratch_col: vec![Complex::new(T::zero(), T::zero()); nrows],
                intermediate: vec![Complex::new(T::zero(), T::zero()); intermediate_len],
            }
        }
    }

    impl<T: FftNum> crate::fft_backend::R2cPlan2d<T> for RealFftPlan2d<T> {
        fn process(&mut self, input: &[T], output: &mut [Complex<T>]) -> SpectrogramResult<()> {
            crate::fft_backend::validate_fft_io_2d(self.nrows, self.ncols, input, output)?;

            // Step 1: FFT each row (real -> complex)
            for row_idx in 0..self.nrows {
                let row_start = row_idx * self.ncols;
                let row_end = row_start + self.ncols;
                self.scratch_row.copy_from_slice(&input[row_start..row_end]);

                let out_start = row_idx * self.out_shape.1;
                let out_end = out_start + self.out_shape.1;

                self.row_plan
                    .process(
                        &mut self.scratch_row,
                        &mut self.intermediate[out_start..out_end],
                    )
                    .map_err(|e| SpectrogramError::fft_backend("realfft", format!("{e:?}")))?;
            }

            // Step 2: FFT each column (complex -> complex)
            for col_idx in 0..self.out_shape.1 {
                // Extract column from intermediate buffer
                for row_idx in 0..self.nrows {
                    self.scratch_col[row_idx] =
                        self.intermediate[row_idx * self.out_shape.1 + col_idx];
                }

                // FFT the column
                self.col_plan.process(&mut self.scratch_col);

                // Write column back to output
                for row_idx in 0..self.nrows {
                    output[row_idx * self.out_shape.1 + col_idx] = self.scratch_col[row_idx];
                }
            }

            Ok(())
        }
    }

    impl<T: FftNum> crate::fft_backend::R2cPlanner2d<T> for RealFftPlanner<T> {
        type Plan = RealFftPlan2d<T>;

        fn plan_r2c_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan> {
            let row_plan = self.get_or_create(ncols);
            let col_plan = Self::get_or_create_complex(nrows);
            Ok(RealFftPlan2d::new(nrows, ncols, row_plan, col_plan))
        }
    }

    #[derive(Clone)]
    pub struct RealFftInversePlan2d<T: FftNum = f64> {
        nrows: usize,
        ncols: usize,
        in_shape: (usize, usize),
        // Plans for column inverse transforms (complex -> complex, size nrows)
        col_plan: Arc<dyn rustfft::Fft<T>>,
        // Plans for row inverse transforms (complex -> real, size ncols)
        row_plan: Arc<dyn ComplexToReal<T>>,
        // Scratch buffers
        scratch_col: Vec<Complex<T>>,
        scratch_row: Vec<Complex<T>>,
        // Intermediate storage after column IFFTs
        intermediate: Vec<Complex<T>>,
    }

    impl<T: FftNum> RealFftInversePlan2d<T> {
        pub(crate) fn new(
            nrows: usize,
            ncols: usize,
            col_plan: Arc<dyn rustfft::Fft<T>>,
            row_plan: Arc<dyn ComplexToReal<T>>,
        ) -> Self {
            let in_shape = crate::fft_backend::r2c_output_size_2d(nrows, ncols);
            let intermediate_len = nrows * in_shape.1;

            Self {
                nrows,
                ncols,
                in_shape,
                col_plan,
                row_plan,
                scratch_col: vec![Complex::new(T::zero(), T::zero()); nrows],
                scratch_row: vec![Complex::new(T::zero(), T::zero()); in_shape.1],
                intermediate: vec![Complex::new(T::zero(), T::zero()); intermediate_len],
            }
        }
    }

    impl<T: FftNum> crate::fft_backend::C2rPlan2d<T> for RealFftInversePlan2d<T> {
        fn process(&mut self, input: &[Complex<T>], output: &mut [T]) -> SpectrogramResult<()> {
            let expected_in_len = self.in_shape.0 * self.in_shape.1;
            if input.len() != expected_in_len {
                return Err(SpectrogramError::dimension_mismatch(
                    expected_in_len,
                    input.len(),
                ));
            }

            let expected_out_len = self.nrows * self.ncols;
            if output.len() != expected_out_len {
                return Err(SpectrogramError::dimension_mismatch(
                    expected_out_len,
                    output.len(),
                ));
            }

            // Copy input to intermediate buffer
            self.intermediate.copy_from_slice(input);

            // Step 1: Inverse FFT each column (complex -> complex)
            for col_idx in 0..self.in_shape.1 {
                // Extract column
                for row_idx in 0..self.nrows {
                    self.scratch_col[row_idx] =
                        self.intermediate[row_idx * self.in_shape.1 + col_idx];
                }

                // IFFT the column
                self.col_plan.process(&mut self.scratch_col);

                // Write column back
                for row_idx in 0..self.nrows {
                    self.intermediate[row_idx * self.in_shape.1 + col_idx] =
                        self.scratch_col[row_idx];
                }
            }

            // Enforce Hermitian symmetry: DC (column 0) and Nyquist (last column if even)
            // must have purely real values for each row
            for row_idx in 0..self.nrows {
                // DC component (first column) must be real
                self.intermediate[row_idx * self.in_shape.1].im = T::zero();

                // Nyquist component (last column, if ncols is even) must be real
                if self.ncols.is_multiple_of(2) {
                    let nyquist_col = self.in_shape.1 - 1;
                    self.intermediate[row_idx * self.in_shape.1 + nyquist_col].im = T::zero();
                }
            }

            // Step 2: Inverse FFT each row (complex -> real)
            for row_idx in 0..self.nrows {
                let row_start = row_idx * self.in_shape.1;
                let row_end = row_start + self.in_shape.1;
                self.scratch_row
                    .copy_from_slice(&self.intermediate[row_start..row_end]);

                let out_start = row_idx * self.ncols;
                let out_end = out_start + self.ncols;

                self.row_plan
                    .process(&mut self.scratch_row, &mut output[out_start..out_end])
                    .map_err(|e| SpectrogramError::fft_backend("realfft", format!("{e:?}")))?;
            }

            // RealFFT inverse needs normalization
            let scale = T::one() / T::from_usize(self.nrows * self.ncols).unwrap_or_else(T::one);
            for val in output.iter_mut() {
                *val = *val * scale;
            }

            Ok(())
        }
    }

    impl<T: FftNum> crate::fft_backend::C2rPlanner2d<T> for RealFftPlanner<T> {
        type Plan = RealFftInversePlan2d<T>;

        fn plan_c2r_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan> {
            let col_plan = Self::get_or_create_complex_inverse(nrows);
            let row_plan = self.get_or_create_inverse(ncols);
            Ok(RealFftInversePlan2d::new(nrows, ncols, col_plan, row_plan))
        }
    }

    // ── Sample implementations (realfft backend) ──────────────────────────────
    //
    // Each `plan_*` constructor builds a fresh plan per call.
    // TODO: per-type plan cache to avoid re-planning on every construction.
    macro_rules! impl_sample_realfft {
        ($t:ty) => {
            impl crate::Sample for $t {
                type R2cPlan = RealFftPlan<$t>;
                type C2rPlan = RealFftInversePlan<$t>;
                type C2cPlan = RealFftC2cPlan<$t>;
                type R2cPlan2d = RealFftPlan2d<$t>;
                type C2rPlan2d = RealFftInversePlan2d<$t>;

                fn plan_r2c(n_fft: usize) -> SpectrogramResult<Self::R2cPlan> {
                    let mut planner = InnerPlanner::<$t>::new();
                    let plan = planner.plan_fft_forward(n_fft);
                    Ok(RealFftPlan::new(n_fft, plan))
                }

                fn plan_c2r(n_fft: usize) -> SpectrogramResult<Self::C2rPlan> {
                    let mut planner = InnerPlanner::<$t>::new();
                    let plan = planner.plan_fft_inverse(n_fft);
                    Ok(RealFftInversePlan::new(n_fft, plan))
                }

                fn plan_c2c(n_fft: usize) -> SpectrogramResult<Self::C2cPlan> {
                    Ok(RealFftC2cPlan::<$t>::new(n_fft))
                }

                fn plan_r2c_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::R2cPlan2d> {
                    use crate::fft_backend::R2cPlanner2d;
                    let mut planner = RealFftPlanner::<$t>::new();
                    planner.plan_r2c_2d(nrows, ncols)
                }

                fn plan_c2r_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::C2rPlan2d> {
                    use crate::fft_backend::C2rPlanner2d;
                    let mut planner = RealFftPlanner::<$t>::new();
                    planner.plan_c2r_2d(nrows, ncols)
                }

                #[inline]
                fn from_f64(x: f64) -> Self {
                    x as $t
                }

                #[inline]
                fn from_usize(n: usize) -> Self {
                    n as $t
                }
            }
        };
    }

    impl_sample_realfft!(f32);

    // f64 routes its one-shot R2C/C2R plans through the global plan cache, so
    // repeated `fft`/`irfft`/`fft_convolve` calls reuse precomputed twiddles and
    // `clear_plan_cache`/`cache_stats` stay meaningful. (f32 builds fresh above;
    // the f32 + plan-cache combination is uncommon.)
    impl crate::Sample for f64 {
        type R2cPlan = RealFftPlan<Self>;
        type C2rPlan = RealFftInversePlan<Self>;
        type C2cPlan = RealFftC2cPlan<Self>;
        type R2cPlan2d = RealFftPlan2d<Self>;
        type C2rPlan2d = RealFftInversePlan2d<Self>;

        fn plan_r2c(n_fft: usize) -> SpectrogramResult<Self::R2cPlan> {
            let plan = crate::fft_backend::get_or_create_r2c_plan(n_fft)?;
            Ok((*plan).clone())
        }

        fn plan_c2r(n_fft: usize) -> SpectrogramResult<Self::C2rPlan> {
            let plan = crate::fft_backend::get_or_create_c2r_plan(n_fft)?;
            Ok((*plan).clone())
        }

        fn plan_c2c(n_fft: usize) -> SpectrogramResult<Self::C2cPlan> {
            Ok(RealFftC2cPlan::<Self>::new(n_fft))
        }

        fn plan_r2c_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::R2cPlan2d> {
            use crate::fft_backend::R2cPlanner2d;
            let mut planner = RealFftPlanner::<Self>::new();
            planner.plan_r2c_2d(nrows, ncols)
        }

        fn plan_c2r_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::C2rPlan2d> {
            use crate::fft_backend::C2rPlanner2d;
            let mut planner = RealFftPlanner::<Self>::new();
            planner.plan_c2r_2d(nrows, ncols)
        }

        #[inline]
        fn from_f64(x: f64) -> Self {
            x
        }

        #[inline]
        fn from_usize(n: usize) -> Self {
            n as Self
        }
    }
}

// ============================================================================
// Global Plan Cache (for one-shot FFT functions)
// ============================================================================

#[cfg(feature = "realfft")]
pub mod plan_cache {
    use super::{C2rPlanner, R2cPlanner, SpectrogramError, SpectrogramResult};

    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use crate::fft_backend::realfft_backend::{RealFftInversePlan, RealFftPlan, RealFftPlanner};

    /// Global cache of forward FFT plans, keyed by n_fft size.
    /// Uses Arc for cheap cloning and Mutex for thread safety.
    static R2C_PLAN_CACHE: std::sync::LazyLock<Mutex<HashMap<usize, Arc<RealFftPlan>>>> =
        std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

    /// Global cache of inverse FFT plans, keyed by n_fft size.
    static C2R_PLAN_CACHE: std::sync::LazyLock<Mutex<HashMap<usize, Arc<RealFftInversePlan>>>> =
        std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

    /// Maximum number of cached plans to prevent unbounded memory growth.
    /// Plans are evicted FIFO when this limit is reached.
    const MAX_CACHED_PLANS: usize = 100;

    /// Get or create a forward (real-to-complex) FFT plan from the global cache.
    ///
    /// This function is thread-safe and will return a cached plan if one exists
    /// for the given size, or create a new one and cache it for future use.
    ///
    /// # Arguments
    ///
    /// * `n_fft` - FFT size
    ///
    /// # Returns
    ///
    /// An Arc-wrapped plan that can be cloned cheaply for use across threads.
    pub fn get_or_create_r2c_plan(n_fft: usize) -> SpectrogramResult<Arc<RealFftPlan>> {
        let mut cache = R2C_PLAN_CACHE.lock().map_err(|e| {
            SpectrogramError::fft_backend("plan_cache", format!("mutex poisoned: {e}"))
        })?;

        // Fast path: plan already exists
        if let Some(plan) = cache.get(&n_fft) {
            return Ok(Arc::clone(plan));
        }

        // Slow path: create new plan
        let mut planner = RealFftPlanner::new();
        let plan = planner.plan_r2c(n_fft)?;
        let plan = Arc::new(plan);

        // Evict an arbitrary plan if cache is full (HashMap iteration order)
        if cache.len() >= MAX_CACHED_PLANS {
            if let Some(key) = cache.keys().next().copied() {
                cache.remove(&key);
            }
        }

        cache.insert(n_fft, Arc::clone(&plan));
        drop(cache);
        Ok(plan)
    }

    /// Get or create an inverse (complex-to-real) FFT plan from the global cache.
    ///
    /// This function is thread-safe and will return a cached plan if one exists
    /// for the given size, or create a new one and cache it for future use.
    ///
    /// # Arguments
    ///
    /// * `n_fft` - FFT size
    ///
    /// # Returns
    ///
    /// An Arc-wrapped plan that can be cloned cheaply for use across threads.
    #[inline]
    pub fn get_or_create_c2r_plan(n_fft: usize) -> SpectrogramResult<Arc<RealFftInversePlan>> {
        let mut cache = C2R_PLAN_CACHE.lock().map_err(|e| {
            SpectrogramError::fft_backend("plan_cache", format!("mutex poisoned: {e}"))
        })?;

        // Fast path: plan already exists
        if let Some(plan) = cache.get(&n_fft) {
            return Ok(Arc::clone(plan));
        }

        // Slow path: create new plan
        let mut planner = RealFftPlanner::new();
        let plan = planner.plan_c2r(n_fft)?;
        let plan = Arc::new(plan);

        // Evict an arbitrary plan if cache is full (HashMap iteration order)
        if cache.len() >= MAX_CACHED_PLANS {
            if let Some(key) = cache.keys().next().copied() {
                cache.remove(&key);
            }
        }

        cache.insert(n_fft, Arc::clone(&plan));
        drop(cache); // Release lock before returning
        Ok(plan)
    }

    /// Clear all cached FFT plans.
    ///
    /// This is useful for:
    /// - Testing and benchmarking
    /// - Memory management in long-running applications
    /// - Forcing plan recreation with different settings
    ///
    /// Plans will be automatically recreated on next use.
    #[allow(unused)]
    #[inline]
    pub fn clear_plan_cache() {
        if let Ok(mut cache) = R2C_PLAN_CACHE.lock() {
            cache.clear();
        }
        if let Ok(mut cache) = C2R_PLAN_CACHE.lock() {
            cache.clear();
        }
    }

    /// Get cache statistics (for monitoring/debugging).
    ///
    /// Returns (forward_plans_cached, inverse_plans_cached).
    #[allow(unused)]
    #[inline]
    pub fn cache_stats() -> (usize, usize) {
        let r2c_count = R2C_PLAN_CACHE.lock().map_or(0, |c| c.len());
        let c2r_count = C2R_PLAN_CACHE.lock().map_or(0, |c| c.len());
        (r2c_count, c2r_count)
    }
}

#[cfg(feature = "realfft")]
pub use plan_cache::{get_or_create_c2r_plan, get_or_create_r2c_plan};

#[cfg(all(feature = "realfft", feature = "python"))]
pub use plan_cache::{cache_stats, clear_plan_cache};

#[cfg(feature = "fftw")]
pub mod fftw_backend {
    //! FFTW3 backend (double precision only).
    //!
    //! Plans copy data into FFTW-aligned buffers, run the plan, and copy the result
    //! out. Plans of the same shape share one FFTW plan handle through `Arc`, and
    //! each plan owns its buffers, so every plan type here is `Send`.
    //!
    //! This is sound because of how FFTW handles threads:
    //! - Running a plan with the new-array execute functions
    //!   (`fftw_execute_dft_r2c` and the others) is thread-safe, even for the same
    //!   plan on several threads at once, because execution does not change the plan.
    //! - Creating and destroying plans is not thread-safe. Both happen only while
    //!   holding the global planner lock.
    //!
    //! This module only ever runs plans with the new-array execute functions, on
    //! buffers from `fftw_malloc`. Those buffers all have the alignment FFTW planned
    //! for, which the new-array functions require.

    use std::alloc::Layout;
    use std::collections::HashMap;
    use std::ptr::NonNull;
    use std::sync::{Arc, Mutex};

    use num_complex::Complex;

    use crate::fft_backend::{
        C2rPlan, C2rPlanner, R2cPlan, R2cPlanner, r2c_output_size, validate_fft_io,
    };
    use crate::{SpectrogramError, SpectrogramResult};

    // FFTW plan creation is not thread-safe, so we use a global mutex
    static FFTW_PLANNER_LOCK: Mutex<()> = Mutex::new(());

    /// Take the global FFTW planner lock.
    fn planner_lock() -> SpectrogramResult<std::sync::MutexGuard<'static, ()>> {
        FFTW_PLANNER_LOCK.lock().map_err(|e| {
            SpectrogramError::fft_backend("fftw", format!("FFT planner mutex poisoned: {e}"))
        })
    }

    /// Convert an FFT size to the `i32` FFTW expects.
    fn fftw_size(n: usize, what: &str) -> SpectrogramResult<i32> {
        n.try_into()
            .map_err(|_| SpectrogramError::invalid_input(format!("{what} too large for FFTW")))
    }

    /// Buffer allocated with `fftw_malloc`, so it has the alignment FFTW plans for.
    #[derive(Debug)]
    struct FftwBuffer<T> {
        ptr: NonNull<T>,
        len: usize,
    }

    impl<T> FftwBuffer<T> {
        fn allocate(len: usize) -> SpectrogramResult<Self> {
            if len == 0 {
                return Err(SpectrogramError::invalid_input("buffer length must be > 0"));
            }
            let bytes = core::mem::size_of::<T>()
                .checked_mul(len)
                .ok_or_else(|| SpectrogramError::invalid_input("FFT buffer size overflows"))?;

            // SAFETY: `fftw_malloc` has no preconditions; a null result is handled below.
            let raw = unsafe { fftw_sys::fftw_malloc(bytes) }.cast::<T>();
            let ptr = NonNull::new(raw).ok_or_else(|| {
                SpectrogramError::fft_backend("fftw", "fftw_malloc returned null")
            })?;
            Ok(Self { ptr, len })
        }

        /// Allocate a buffer of the same length. Running out of memory aborts,
        /// as it does when cloning a `Vec`.
        fn allocate_like(&self) -> Self {
            Self::allocate(self.len).unwrap_or_else(|_| {
                std::alloc::handle_alloc_error(
                    Layout::array::<T>(self.len).unwrap_or_else(|_| Layout::new::<T>()),
                )
            })
        }

        #[inline]
        const fn as_ptr(&self) -> *mut T {
            self.ptr.as_ptr()
        }
    }

    // SAFETY: the buffer owns its allocation outright, like a `Box<[T]>`.
    unsafe impl<T: Send> Send for FftwBuffer<T> {}

    impl<T> Drop for FftwBuffer<T> {
        fn drop(&mut self) {
            // SAFETY: `ptr` came from `fftw_malloc` and is freed only here, once.
            unsafe {
                fftw_sys::fftw_free(self.ptr.as_ptr().cast::<core::ffi::c_void>());
            }
        }
    }

    /// An FFTW plan handle, destroyed on drop.
    #[derive(Debug)]
    struct PlanHandle(fftw_sys::fftw_plan);

    impl PlanHandle {
        /// Wrap a plan returned by an `fftw_plan_*` function.
        fn new(plan: fftw_sys::fftw_plan, what: &str) -> SpectrogramResult<Self> {
            if plan.is_null() {
                return Err(SpectrogramError::fft_backend(
                    "fftw",
                    format!("failed to create FFTW {what} plan"),
                ));
            }
            Ok(Self(plan))
        }
    }

    // SAFETY: an FFTW plan is not tied to the thread that made it, and `drop`
    // takes the planner lock before destroying it.
    unsafe impl Send for PlanHandle {}

    // SAFETY: through a shared reference, this module only passes the plan to the
    // new-array execute functions. FFTW documents those as thread-safe, also for
    // the same plan on several threads at once, since execution does not modify
    // the plan. Each caller passes buffers that it alone uses.
    //
    // The plan also keeps the pointers of the buffers it was planned with. Only
    // `fftw_execute` reads those, and this module never calls it. So a shared plan
    // stays valid after the plan that created it, and its buffers, are dropped.
    unsafe impl Sync for PlanHandle {}

    impl Drop for PlanHandle {
        fn drop(&mut self) {
            // Destroying a plan is not thread-safe in FFTW, so it takes the planner lock.
            let _lock = FFTW_PLANNER_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the plan is non-null (checked in `new`) and destroyed only here, once.
            unsafe { fftw_sys::fftw_destroy_plan(self.0) };
        }
    }

    /// An FFTW plan handle, which may be shared with other plans of the same
    /// shape, and the input and output buffers that only this plan uses.
    #[derive(Debug)]
    struct PlanBuffers<I, O> {
        plan: Arc<PlanHandle>,
        input: FftwBuffer<I>,
        output: FftwBuffer<O>,
    }

    impl<I, O> PlanBuffers<I, O> {
        /// Allocate buffers of `in_len` and `out_len` values and create a plan for
        /// them while holding the planner lock. `make` calls the `fftw_plan_*`
        /// function and must plan an out-of-place transform with exactly these lengths.
        fn plan(
            in_len: usize,
            out_len: usize,
            what: &str,
            make: impl FnOnce(*mut I, *mut O) -> fftw_sys::fftw_plan,
        ) -> SpectrogramResult<Self> {
            let input = FftwBuffer::<I>::allocate(in_len)?;
            let output = FftwBuffer::<O>::allocate(out_len)?;
            let lock = planner_lock()?;
            let raw = make(input.as_ptr(), output.as_ptr());
            drop(lock);
            Ok(Self {
                plan: Arc::new(PlanHandle::new(raw, what)?),
                input,
                output,
            })
        }

        /// Share `plan` and allocate new buffers of `in_len` and `out_len` values,
        /// the lengths `plan` was created for.
        fn share(plan: &Arc<PlanHandle>, in_len: usize, out_len: usize) -> SpectrogramResult<Self> {
            Ok(Self {
                plan: Arc::clone(plan),
                input: FftwBuffer::allocate(in_len)?,
                output: FftwBuffer::allocate(out_len)?,
            })
        }
    }

    impl<I, O> Clone for PlanBuffers<I, O> {
        /// Share the plan handle and allocate new buffers for the copy.
        fn clone(&self) -> Self {
            Self {
                plan: Arc::clone(&self.plan),
                input: self.input.allocate_like(),
                output: self.output.allocate_like(),
            }
        }
    }

    /// Planner for FFTW plans. Caches the plan handles of 1D real-to-complex and
    /// complex-to-real plans by size; each plan it returns has its own buffers.
    #[derive(Default)]
    pub struct FftwPlanner {
        cache_r2c: HashMap<usize, Arc<PlanHandle>>,
        cache_c2r: HashMap<usize, Arc<PlanHandle>>,
    }

    impl FftwPlanner {
        /// Create a planner with an empty cache.
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        fn build_plan(n_fft: usize) -> SpectrogramResult<FftwPlan> {
            let n = fftw_size(n_fft, "n_fft")?;
            let inner = PlanBuffers::plan(n_fft, r2c_output_size(n_fft), "r2c", |i, o| {
                // SAFETY: the buffers hold `n_fft` reals and `n_fft / 2 + 1` complex
                // values, as an r2c plan of size `n_fft` requires.
                unsafe { fftw_sys::fftw_plan_dft_r2c_1d(n, i, o, fftw_sys::FFTW_ESTIMATE) }
            })?;
            Ok(FftwPlan { inner })
        }

        fn get_or_create(&mut self, n_fft: usize) -> SpectrogramResult<FftwPlan> {
            if let Some(handle) = self.cache_r2c.get(&n_fft) {
                let inner = PlanBuffers::share(handle, n_fft, r2c_output_size(n_fft))?;
                return Ok(FftwPlan { inner });
            }
            let plan = Self::build_plan(n_fft)?;
            self.cache_r2c.insert(n_fft, Arc::clone(&plan.inner.plan));
            Ok(plan)
        }

        fn build_inverse_plan(n_fft: usize) -> SpectrogramResult<FftwInversePlan> {
            let n = fftw_size(n_fft, "n_fft")?;
            let inner = PlanBuffers::plan(r2c_output_size(n_fft), n_fft, "c2r", |i, o| {
                // SAFETY: the buffers hold `n_fft / 2 + 1` complex values and
                // `n_fft` reals, as a c2r plan of size `n_fft` requires.
                unsafe { fftw_sys::fftw_plan_dft_c2r_1d(n, i, o, fftw_sys::FFTW_ESTIMATE) }
            })?;
            Ok(FftwInversePlan { inner })
        }

        fn get_or_create_inverse(&mut self, n_fft: usize) -> SpectrogramResult<FftwInversePlan> {
            if let Some(handle) = self.cache_c2r.get(&n_fft) {
                let inner = PlanBuffers::share(handle, r2c_output_size(n_fft), n_fft)?;
                return Ok(FftwInversePlan { inner });
            }
            let plan = Self::build_inverse_plan(n_fft)?;
            self.cache_c2r.insert(n_fft, Arc::clone(&plan.inner.plan));
            Ok(plan)
        }
    }

    /// Real-to-complex 1D plan (f64) backed by FFTW3.
    ///
    /// Cloning shares the FFTW plan and allocates new buffers.
    #[derive(Debug, Clone)]
    pub struct FftwPlan {
        inner: PlanBuffers<f64, fftw_sys::fftw_complex>,
    }

    impl FftwPlan {
        /// Build an uncached plan of size `n_fft`.
        pub(crate) fn for_size(n_fft: usize) -> SpectrogramResult<Self> {
            FftwPlanner::build_plan(n_fft)
        }
    }

    impl R2cPlan<f64> for FftwPlan {
        fn n_fft(&self) -> usize {
            self.inner.input.len
        }

        fn output_len(&self) -> usize {
            self.inner.output.len
        }

        fn process(&mut self, input: &[f64], output: &mut [Complex<f64>]) -> SpectrogramResult<()> {
            let p = &self.inner;
            validate_fft_io(p.input.len, input, output)?;

            // SAFETY: `input` and `output` have the lengths of the plan buffers
            // (checked above). `fftw_complex` is `Complex<f64>`. The buffers belong
            // to this plan alone and `&mut self` makes this the only use of them;
            // running a possibly shared plan is thread-safe (see the module docs).
            unsafe {
                core::ptr::copy_nonoverlapping(input.as_ptr(), p.input.as_ptr(), p.input.len);
                fftw_sys::fftw_execute_dft_r2c(p.plan.0, p.input.as_ptr(), p.output.as_ptr());
                core::ptr::copy_nonoverlapping(
                    p.output.as_ptr(),
                    output.as_mut_ptr(),
                    p.output.len,
                );
            }
            Ok(())
        }
    }

    impl R2cPlanner<f64> for FftwPlanner {
        type Plan = FftwPlan;

        fn plan_r2c(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan> {
            self.get_or_create(n_fft)
        }
    }

    /// Complex-to-real 1D plan (f64) backed by FFTW3. Output is scaled by `1 / n_fft`.
    ///
    /// Cloning shares the FFTW plan and allocates new buffers.
    #[derive(Debug, Clone)]
    pub struct FftwInversePlan {
        inner: PlanBuffers<fftw_sys::fftw_complex, f64>,
    }

    impl C2rPlan<f64> for FftwInversePlan {
        fn n_fft(&self) -> usize {
            self.inner.output.len
        }

        fn input_len(&self) -> usize {
            self.inner.input.len
        }

        fn process(&mut self, input: &[Complex<f64>], output: &mut [f64]) -> SpectrogramResult<()> {
            let p = &self.inner;
            if input.len() != p.input.len {
                return Err(SpectrogramError::dimension_mismatch(
                    p.input.len,
                    input.len(),
                ));
            }
            if output.len() != p.output.len {
                return Err(SpectrogramError::dimension_mismatch(
                    p.output.len,
                    output.len(),
                ));
            }

            // SAFETY: lengths match the plan buffers (checked above); see `FftwPlan::process`.
            unsafe {
                core::ptr::copy_nonoverlapping(input.as_ptr(), p.input.as_ptr(), p.input.len);
                fftw_sys::fftw_execute_dft_c2r(p.plan.0, p.input.as_ptr(), p.output.as_ptr());
                core::ptr::copy_nonoverlapping(
                    p.output.as_ptr(),
                    output.as_mut_ptr(),
                    p.output.len,
                );
            }
            let scale = 1.0 / p.output.len as f64;
            for x in output.iter_mut() {
                *x *= scale;
            }
            Ok(())
        }
    }

    impl C2rPlanner<f64> for FftwPlanner {
        type Plan = FftwInversePlan;

        fn plan_c2r(&mut self, n_fft: usize) -> SpectrogramResult<Self::Plan> {
            self.get_or_create_inverse(n_fft)
        }
    }

    // ========================================================================
    // Complex-to-Complex FFT Implementation
    // ========================================================================

    /// Complex-to-complex FFT plan (f64) backed by FFTW3.
    ///
    /// Both directions use the same FFTW-aligned buffer; data is copied in and out
    /// around each call. The inverse is unscaled.
    pub struct FftwC2cPlan {
        n_fft: usize,
        // Declared first so the plans are destroyed before the buffer they refer to.
        fwd: PlanHandle,
        inv: PlanHandle,
        buf: FftwBuffer<fftw_sys::fftw_complex>,
    }

    impl FftwC2cPlan {
        /// Transform `buf` in place, forward or inverse.
        // `&mut self` gives exclusive use of the FFTW buffer, which is written through
        // a raw pointer.
        #[allow(clippy::needless_pass_by_ref_mut)]
        fn execute(&mut self, forward: bool, buf: &mut [Complex<f64>]) -> SpectrogramResult<()> {
            let n = self.n_fft;
            if buf.len() != n {
                return Err(SpectrogramError::dimension_mismatch(n, buf.len()));
            }
            let plan = if forward { self.fwd.0 } else { self.inv.0 };
            let ptr = self.buf.as_ptr();
            // SAFETY: `buf` has `n_fft` values (checked above), matching the plan buffer.
            // `fftw_complex` is `Complex<f64>`. `&mut self` gives exclusive use of the buffer.
            unsafe {
                core::ptr::copy_nonoverlapping(buf.as_ptr(), ptr, n);
                fftw_sys::fftw_execute_dft(plan, ptr, ptr);
                core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), n);
            }
            Ok(())
        }
    }

    impl FftwPlanner {
        /// Build a complex-to-complex plan of size `n_fft`. These plans are not cached.
        ///
        /// # Errors
        ///
        /// Returns an error if `n_fft` is 0 or too large for FFTW, or if FFTW cannot
        /// allocate the buffer or create the plans.
        #[allow(clippy::unused_self)] // same shape as the other `plan_*` methods
        pub fn plan_c2c(&mut self, n_fft: usize) -> SpectrogramResult<FftwC2cPlan> {
            let buf = FftwBuffer::<fftw_sys::fftw_complex>::allocate(n_fft)?;
            let ptr = buf.as_ptr();
            let n = fftw_size(n_fft, "n_fft")?;

            let lock = planner_lock()?;
            // SAFETY: `buf` holds `n_fft` complex values, as an in-place c2c plan of size
            // `n_fft` requires, and outlives both plans (see the field order of `FftwC2cPlan`).
            let (fwd, inv) = unsafe {
                (
                    fftw_sys::fftw_plan_dft_1d(
                        n,
                        ptr,
                        ptr,
                        fftw_sys::FFTW_FORWARD as i32,
                        fftw_sys::FFTW_ESTIMATE,
                    ),
                    fftw_sys::fftw_plan_dft_1d(
                        n,
                        ptr,
                        ptr,
                        fftw_sys::FFTW_BACKWARD as i32,
                        fftw_sys::FFTW_ESTIMATE,
                    ),
                )
            };
            // Release the lock before wrapping: if one plan failed, dropping the other
            // destroys it, and `PlanHandle::drop` takes the lock.
            drop(lock);
            let fwd = PlanHandle::new(fwd, "c2c forward");
            let inv = PlanHandle::new(inv, "c2c inverse");
            Ok(FftwC2cPlan {
                n_fft,
                fwd: fwd?,
                inv: inv?,
                buf,
            })
        }
    }

    impl crate::fft_backend::C2cPlan<f64> for FftwC2cPlan {
        fn n_fft(&self) -> usize {
            self.n_fft
        }

        fn forward(&mut self, buf: &mut [Complex<f64>]) -> SpectrogramResult<()> {
            self.execute(true, buf)
        }

        fn inverse(&mut self, buf: &mut [Complex<f64>]) -> SpectrogramResult<()> {
            self.execute(false, buf)
        }
    }

    // ========================================================================
    // 2D FFT Implementation
    // ========================================================================

    impl FftwPlanner {
        fn build_plan_2d(nrows: usize, ncols: usize) -> SpectrogramResult<FftwPlan2d> {
            let (out_rows, out_cols) = crate::fft_backend::r2c_output_size_2d(nrows, ncols);
            let n0 = fftw_size(nrows, "nrows")?;
            let n1 = fftw_size(ncols, "ncols")?;
            let inner = PlanBuffers::plan(nrows * ncols, out_rows * out_cols, "2D r2c", |i, o| {
                // SAFETY: the buffers hold `nrows * ncols` reals and
                // `nrows * (ncols / 2 + 1)` complex values, as a 2D r2c plan requires.
                unsafe { fftw_sys::fftw_plan_dft_r2c_2d(n0, n1, i, o, fftw_sys::FFTW_ESTIMATE) }
            })?;
            Ok(FftwPlan2d {
                nrows,
                ncols,
                inner,
            })
        }

        fn build_inverse_plan_2d(
            nrows: usize,
            ncols: usize,
        ) -> SpectrogramResult<FftwInversePlan2d> {
            let (in_rows, in_cols) = crate::fft_backend::r2c_output_size_2d(nrows, ncols);
            let n0 = fftw_size(nrows, "nrows")?;
            let n1 = fftw_size(ncols, "ncols")?;
            let inner = PlanBuffers::plan(in_rows * in_cols, nrows * ncols, "2D c2r", |i, o| {
                // SAFETY: the buffers hold `nrows * (ncols / 2 + 1)` complex values
                // and `nrows * ncols` reals, as a 2D c2r plan requires.
                unsafe { fftw_sys::fftw_plan_dft_c2r_2d(n0, n1, i, o, fftw_sys::FFTW_ESTIMATE) }
            })?;
            Ok(FftwInversePlan2d { inner })
        }
    }

    /// 2D real-to-complex plan (f64) backed by FFTW3.
    ///
    /// Cloning shares the FFTW plan and allocates new buffers.
    #[derive(Debug, Clone)]
    pub struct FftwPlan2d {
        nrows: usize,
        ncols: usize,
        inner: PlanBuffers<f64, fftw_sys::fftw_complex>,
    }

    impl crate::fft_backend::R2cPlan2d<f64> for FftwPlan2d {
        fn process(&mut self, input: &[f64], output: &mut [Complex<f64>]) -> SpectrogramResult<()> {
            let p = &self.inner;
            crate::fft_backend::validate_fft_io_2d(self.nrows, self.ncols, input, output)?;

            // SAFETY: lengths match the plan buffers (checked above); see `FftwPlan::process`.
            unsafe {
                core::ptr::copy_nonoverlapping(input.as_ptr(), p.input.as_ptr(), p.input.len);
                fftw_sys::fftw_execute_dft_r2c(p.plan.0, p.input.as_ptr(), p.output.as_ptr());
                core::ptr::copy_nonoverlapping(
                    p.output.as_ptr(),
                    output.as_mut_ptr(),
                    p.output.len,
                );
            }
            Ok(())
        }
    }

    impl crate::fft_backend::R2cPlanner2d<f64> for FftwPlanner {
        type Plan = FftwPlan2d;

        fn plan_r2c_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan> {
            Self::build_plan_2d(nrows, ncols)
        }
    }

    /// 2D complex-to-real plan (f64) backed by FFTW3. Output is scaled by `1 / (nrows * ncols)`.
    ///
    /// Cloning shares the FFTW plan and allocates new buffers.
    #[derive(Debug, Clone)]
    pub struct FftwInversePlan2d {
        inner: PlanBuffers<fftw_sys::fftw_complex, f64>,
    }

    impl crate::fft_backend::C2rPlan2d<f64> for FftwInversePlan2d {
        fn process(&mut self, input: &[Complex<f64>], output: &mut [f64]) -> SpectrogramResult<()> {
            let p = &self.inner;
            if input.len() != p.input.len {
                return Err(SpectrogramError::dimension_mismatch(
                    p.input.len,
                    input.len(),
                ));
            }
            if output.len() != p.output.len {
                return Err(SpectrogramError::dimension_mismatch(
                    p.output.len,
                    output.len(),
                ));
            }

            // SAFETY: lengths match the plan buffers (checked above); see `FftwPlan::process`.
            unsafe {
                core::ptr::copy_nonoverlapping(input.as_ptr(), p.input.as_ptr(), p.input.len);
                fftw_sys::fftw_execute_dft_c2r(p.plan.0, p.input.as_ptr(), p.output.as_ptr());
                core::ptr::copy_nonoverlapping(
                    p.output.as_ptr(),
                    output.as_mut_ptr(),
                    p.output.len,
                );
            }
            let scale = 1.0 / p.output.len as f64;
            for x in output.iter_mut() {
                *x *= scale;
            }
            Ok(())
        }
    }

    impl crate::fft_backend::C2rPlanner2d<f64> for FftwPlanner {
        type Plan = FftwInversePlan2d;

        fn plan_c2r_2d(&mut self, nrows: usize, ncols: usize) -> SpectrogramResult<Self::Plan> {
            Self::build_inverse_plan_2d(nrows, ncols)
        }
    }

    // Every FFTW plan and the planner can move to another thread.
    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<FftwPlanner>();
        assert_send::<FftwPlan>();
        assert_send::<FftwInversePlan>();
        assert_send::<FftwC2cPlan>();
        assert_send::<FftwPlan2d>();
        assert_send::<FftwInversePlan2d>();
    };

    // ── Sample implementation (fftw backend, f64 only) ────────────────────────
    //
    // FFTW here uses the double-precision `fftw_sys` API, so only `f64` is
    // supported. There is intentionally no `Sample for f32` under this backend.
    // Each `plan_*` constructor builds a fresh planner per call.
    // TODO: per-type plan cache to avoid re-planning on every construction.
    impl crate::Sample for f64 {
        type R2cPlan = FftwPlan;
        type C2rPlan = FftwInversePlan;
        type C2cPlan = FftwC2cPlan;
        type R2cPlan2d = FftwPlan2d;
        type C2rPlan2d = FftwInversePlan2d;

        fn plan_r2c(n_fft: usize) -> SpectrogramResult<Self::R2cPlan> {
            FftwPlanner::new().plan_r2c(n_fft)
        }

        fn plan_c2r(n_fft: usize) -> SpectrogramResult<Self::C2rPlan> {
            FftwPlanner::new().plan_c2r(n_fft)
        }

        fn plan_c2c(n_fft: usize) -> SpectrogramResult<Self::C2cPlan> {
            FftwPlanner::new().plan_c2c(n_fft)
        }

        fn plan_r2c_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::R2cPlan2d> {
            use crate::fft_backend::R2cPlanner2d;
            FftwPlanner::new().plan_r2c_2d(nrows, ncols)
        }

        fn plan_c2r_2d(nrows: usize, ncols: usize) -> SpectrogramResult<Self::C2rPlan2d> {
            use crate::fft_backend::C2rPlanner2d;
            FftwPlanner::new().plan_c2r_2d(nrows, ncols)
        }

        #[inline]
        fn from_f64(x: f64) -> Self {
            x
        }

        #[inline]
        fn from_usize(n: usize) -> Self {
            n as Self
        }
    }
}

#[cfg(all(test, feature = "realfft"))]
mod tests_c2c {
    use super::realfft_backend::RealFftC2cPlan;
    use crate::fft_backend::C2cPlan;
    use num_complex::Complex;

    /// DFT of a pure DC signal (all ones): X[0] = N, X[k≠0] = 0.
    #[test]
    fn c2c_f64_dc_signal() {
        let n = 8;
        let mut plan = RealFftC2cPlan::new(n);
        let mut buf: Vec<Complex<f64>> = vec![Complex::new(1.0, 0.0); n];
        plan.forward(&mut buf).unwrap();
        assert!((buf[0].re - n as f64).abs() < 1e-10, "DC bin should be N");
        assert!(buf[0].im.abs() < 1e-10);
        for (k, bin) in buf.iter().enumerate().skip(1) {
            assert!(bin.norm() < 1e-10, "bin {k} should be zero");
        }
    }

    /// Round-trip: forward then inverse (divided by N) recovers the original signal.
    #[test]
    fn c2c_f64_round_trip() {
        let n = 16;
        let original: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new(i as f64, -(i as f64)))
            .collect();
        let mut buf = original.clone();
        let mut plan = RealFftC2cPlan::new(n);
        plan.forward(&mut buf).unwrap();
        plan.inverse(&mut buf).unwrap();
        let scale = 1.0 / n as f64;
        for (a, b) in buf.iter().zip(original.iter()) {
            assert!(a.re.mul_add(scale, -b.re).abs() < 1e-10);
            assert!(a.im.mul_add(scale, -b.im).abs() < 1e-10);
        }
    }

    /// f32 round-trip.
    #[test]
    fn c2c_f32_round_trip() {
        let n = 16;
        let original: Vec<Complex<f32>> = (0..n)
            .map(|i| Complex::new(i as f32, -(i as f32)))
            .collect();
        let mut buf = original.clone();
        let mut plan = RealFftC2cPlan::<f32>::new(n);
        plan.forward(&mut buf).unwrap();
        plan.inverse(&mut buf).unwrap();
        let scale = 1.0f32 / n as f32;
        for (a, b) in buf.iter().zip(original.iter()) {
            assert!(a.re.mul_add(scale, -b.re).abs() < 1e-5);
            assert!(a.im.mul_add(scale, -b.im).abs() < 1e-5);
        }
    }

    /// Dimension mismatch returns an error rather than panicking.
    #[test]
    fn c2c_f64_dimension_mismatch() {
        let mut plan = RealFftC2cPlan::new(8);
        let mut buf = vec![Complex::new(0.0, 0.0); 7]; // wrong size
        assert!(plan.forward(&mut buf).is_err());
        assert!(plan.inverse(&mut buf).is_err());
    }
}

#[cfg(all(test, feature = "fftw"))]
#[allow(
    clippy::unwrap_used,
    reason = "test module; clippy exempts `#[cfg(test)]` modules, not `#[cfg(all(test, ..))]`"
)]
mod tests_fftw_threads {
    use super::fftw_backend::{
        FftwC2cPlan, FftwInversePlan, FftwInversePlan2d, FftwPlan, FftwPlan2d, FftwPlanner,
    };
    use crate::fft_backend::{
        C2rPlan, C2rPlan2d, C2rPlanner, C2rPlanner2d, R2cPlan, R2cPlan2d, R2cPlanner, R2cPlanner2d,
        r2c_output_size, r2c_output_size_2d,
    };
    use num_complex::Complex;

    const THREADS: usize = 4;
    const RUNS: usize = 50;

    const fn assert_send<T: Send>() {}

    #[test]
    fn fftw_plans_are_send() {
        assert_send::<FftwPlanner>();
        assert_send::<FftwPlan>();
        assert_send::<FftwInversePlan>();
        assert_send::<FftwC2cPlan>();
        assert_send::<FftwPlan2d>();
        assert_send::<FftwInversePlan2d>();
    }

    /// A different test signal for each thread.
    fn signal(len: usize, seed: usize) -> Vec<f64> {
        (0..len)
            .map(|i| (seed as f64).mul_add(0.1, ((i * (seed + 1)) as f64 * 0.013).sin()))
            .collect()
    }

    /// Run `run` on `THREADS` threads at once. Each thread gets its own plan
    /// (`make_plan`, which shares one FFTW plan) and its own input, runs the plan
    /// `RUNS` times, and must get the same result as a run on this thread.
    fn check_threads<P: Send, R: PartialEq + std::fmt::Debug + Send>(
        mut make_plan: impl FnMut() -> P,
        run: impl Fn(&mut P, usize) -> R + Sync,
    ) {
        let mut reference = make_plan();
        let expected: Vec<R> = (0..THREADS).map(|t| run(&mut reference, t)).collect();
        let plans: Vec<P> = (0..THREADS).map(|_| make_plan()).collect();
        let run = &run;
        std::thread::scope(|s| {
            let handles: Vec<_> = plans
                .into_iter()
                .enumerate()
                .map(|(t, mut plan)| {
                    s.spawn(move || (0..RUNS).map(|_| run(&mut plan, t)).collect::<Vec<R>>())
                })
                .collect();
            for (t, h) in handles.into_iter().enumerate() {
                for got in h.join().unwrap() {
                    assert_eq!(got, expected[t], "thread {t}");
                }
            }
        });
    }

    #[test]
    fn fftw_r2c_and_c2r_plans_run_on_several_threads() {
        let n = 1000;
        let mut planner = FftwPlanner::new();
        // Plans from the same planner share one cached FFTW plan.
        check_threads(
            || planner.plan_r2c(n).unwrap(),
            |plan: &mut FftwPlan, t| {
                let mut out = vec![Complex::new(0.0, 0.0); r2c_output_size(n)];
                plan.process(&signal(n, t), &mut out).unwrap();
                out
            },
        );
        let mut planner = FftwPlanner::new();
        check_threads(
            || planner.plan_c2r(n).unwrap(),
            |plan: &mut FftwInversePlan, t| {
                let input: Vec<Complex<f64>> = signal(r2c_output_size(n), t)
                    .into_iter()
                    .map(|x| Complex::new(x, 0.0))
                    .collect();
                let mut out = vec![0.0; n];
                plan.process(&input, &mut out).unwrap();
                out
            },
        );
    }

    #[test]
    fn fftw_cloned_plans_run_on_several_threads() {
        let n = 512;
        let original = FftwPlanner::new().plan_r2c(n).unwrap();
        check_threads(
            || original.clone(),
            |plan: &mut FftwPlan, t| {
                let mut out = vec![Complex::new(0.0, 0.0); r2c_output_size(n)];
                plan.process(&signal(n, t), &mut out).unwrap();
                out
            },
        );
    }

    #[test]
    fn fftw_2d_plans_run_on_several_threads() {
        let (rows, cols) = (24, 30);
        let (out_rows, out_cols) = r2c_output_size_2d(rows, cols);
        let forward = FftwPlanner::new().plan_r2c_2d(rows, cols).unwrap();
        check_threads(
            || forward.clone(),
            |plan: &mut FftwPlan2d, t| {
                let mut out = vec![Complex::new(0.0, 0.0); out_rows * out_cols];
                plan.process(&signal(rows * cols, t), &mut out).unwrap();
                out
            },
        );
        let inverse = FftwPlanner::new().plan_c2r_2d(rows, cols).unwrap();
        check_threads(
            || inverse.clone(),
            |plan: &mut FftwInversePlan2d, t| {
                let input: Vec<Complex<f64>> = signal(out_rows * out_cols, t)
                    .into_iter()
                    .map(|x| Complex::new(x, 0.0))
                    .collect();
                let mut out = vec![0.0; rows * cols];
                plan.process(&input, &mut out).unwrap();
                out
            },
        );
    }

    #[test]
    fn fftw_plan_moves_to_another_thread() {
        let n = 256;
        let mut plan = FftwPlanner::new().plan_r2c(n).unwrap();
        let mut expected = vec![Complex::new(0.0, 0.0); r2c_output_size(n)];
        plan.process(&signal(n, 0), &mut expected).unwrap();
        let got = std::thread::spawn(move || {
            let mut out = vec![Complex::new(0.0, 0.0); r2c_output_size(n)];
            plan.process(&signal(n, 0), &mut out).unwrap();
            out
        })
        .join()
        .unwrap();
        assert_eq!(got, expected);
    }
}
