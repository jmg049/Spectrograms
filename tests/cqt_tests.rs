#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]
use non_empty_slice::NonEmptyVec;
use spectrograms::*;
use std::f64::consts::PI;

fn sine_wave(freq: f64, sample_rate: f64, n_samples: usize) -> NonEmptyVec<f64> {
    let v = (0..n_samples)
        .map(|i| (2.0 * PI * freq * i as f64 / sample_rate).sin())
        .collect();
    NonEmptyVec::new(v).unwrap()
}

#[test]
fn test_cqt_integration_basic() {
    let sample_rate = 16000.0;
    let duration = 3.0;
    let n_samples = (sample_rate * duration) as usize;
    let frequency = 440.0; // A4

    let samples = sine_wave(frequency, sample_rate, n_samples);

    // Create CQT parameters: 12 bins/octave, 7 octaves from C1
    let cqt_params = CqtParams::new(nzu!(12), nzu!(7), 32.7).unwrap();

    // Create STFT parameters with large window for good low-frequency resolution
    let stft = StftParams::new(nzu!(16384), nzu!(4096), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    // Create CQT spectrogram plan
    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .cqt_plan::<Power, _>(&params, &cqt_params, None)
        .unwrap();

    // Compute CQT spectrogram
    let spectrogram = plan.compute(&samples).unwrap();

    // Basic checks
    assert_eq!(spectrogram.n_bins().get(), 84); // 12 * 7 = 84 bins

    // Find bin with maximum energy
    let data = spectrogram.data();
    let mut max_energy = 0.0;
    let mut max_bin = 0;

    for bin in 0..spectrogram.n_bins().get() {
        let energy: f64 = (0..spectrogram.n_frames().get())
            .map(|frame| data[[bin, frame]])
            .sum();
        if energy > max_energy {
            max_energy = energy;
            max_bin = bin;
        }
    }

    // Check that detected frequency is close to input frequency
    let detected_freq = cqt_params.bin_frequency(max_bin);
    let freq_error = (detected_freq - frequency).abs();
    let freq_error_pct = (freq_error / frequency) * 100.0;

    // Should detect within 5% error (CQT has coarser resolution than FFT)
    assert!(
        freq_error_pct < 5.0,
        "Detected {} Hz, expected {} Hz (error: {:.2}%)",
        detected_freq,
        frequency,
        freq_error_pct
    );
}

#[test]
fn test_cqt_params_validation() {
    // Valid parameters
    assert!(CqtParams::new(nzu!(12), nzu!(7), 32.7).is_ok());

    // Invalid: negative f_min
    assert!(CqtParams::new(nzu!(12), nzu!(7), -10.0).is_err());

    // Invalid: zero f_min
    assert!(CqtParams::new(nzu!(12), nzu!(7), 0.0).is_err());

    // Invalid: infinite f_min
    assert!(CqtParams::new(nzu!(12), nzu!(7), f64::INFINITY).is_err());
}

#[test]
fn test_cqt_num_bins() {
    let cqt = CqtParams::new(nzu!(12), nzu!(7), 32.7).unwrap();
    assert_eq!(cqt.num_bins().get(), 84); // 12 * 7
    let cqt = CqtParams::new(nzu!(24), nzu!(5), 20.0).unwrap();
    assert_eq!(cqt.num_bins().get(), 120); // 24 * 5
}

#[test]
fn test_cqt_frequencies() {
    let cqt = CqtParams::new(nzu!(12), nzu!(1), 100.0).unwrap();

    // Should have 12 bins (one octave)
    assert_eq!(cqt.num_bins().get(), 12);

    // First frequency should be f_min
    assert!((cqt.bin_frequency(0) - 100.0).abs() < 1e-6);

    // Last frequency in this octave should be just below 2 * f_min
    // Specifically: 100 * 2^(11/12) \approx 189.0 Hz
    let last_freq = cqt.bin_frequency(11);
    let expected_last = 100.0 * 2.0f64.powf(11.0 / 12.0);
    assert!((last_freq - expected_last).abs() < 1e-6);

    // Frequencies should be logarithmically spaced
    let freqs = cqt.frequencies();
    assert_eq!(freqs.len().get(), 12);

    for i in 1..freqs.len().get() {
        let ratio = freqs[i] / freqs[i - 1];
        // Ratio between adjacent bins should be constant (semitone = 2^(1/12))
        assert!((ratio - 2.0f64.powf(1.0 / 12.0)).abs() < 1e-6);
    }
}

#[test]
fn test_cqt_with_power_amplitude() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 16000);

    let cqt_params = CqtParams::new(nzu!(12), nzu!(5), 50.0).unwrap();
    let stft = StftParams::new(nzu!(8192), nzu!(2048), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .cqt_plan::<Power, _>(&params, &cqt_params, None)
        .unwrap();
    let spec = plan.compute(&samples).unwrap();

    // Power values should be non-negative
    for val in spec.data().iter() {
        assert!(*val >= 0.0);
    }
}

#[test]
fn test_cqt_with_magnitude_amplitude() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 16000);

    let cqt_params = CqtParams::new(nzu!(12), nzu!(5), 50.0).unwrap();
    let stft = StftParams::new(nzu!(8192), nzu!(2048), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .cqt_plan::<Magnitude, _>(&params, &cqt_params, None)
        .unwrap();
    let spec = plan.compute(&samples).unwrap();

    // Magnitude values should be non-negative and generally smaller than power
    for val in spec.data().iter() {
        assert!(*val >= 0.0);
    }
}

#[test]
fn test_cqt_with_decibel_amplitude() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 16000);

    let cqt_params = CqtParams::new(nzu!(12), nzu!(5), 50.0).unwrap();
    let stft = StftParams::new(nzu!(8192), nzu!(2048), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let log_params = LogParams::new(-80.0).unwrap();

    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .cqt_plan::<Decibels, _>(&params, &cqt_params, Some(&log_params))
        .unwrap();
    let spec = plan.compute(&samples).unwrap();

    // Decibel values should be floored at -80 dB
    for val in spec.data().iter() {
        assert!(*val >= -80.0);
    }
}

#[test]
fn test_cqt_frame_computation() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 16000);

    let cqt_params = CqtParams::new(nzu!(12), nzu!(5), 50.0).unwrap();
    let stft = StftParams::new(nzu!(8192), nzu!(2048), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .cqt_plan::<Power, _>(&params, &cqt_params, None)
        .unwrap();

    // Compute single frame
    let frame = plan.compute_frame(&samples, 0).unwrap();
    assert_eq!(frame.len().get(), 60); // 12 * 5 = 60 bins

    // Frame values should be non-negative
    for &val in &frame {
        assert!(val >= 0.0);
    }
}

#[test]
fn test_cqt_output_shape() {
    let sample_rate = 16000.0;
    let signal_length = nzu!(16000);

    let cqt_params = CqtParams::new(nzu!(12), nzu!(6), 40.0).unwrap();
    let stft = StftParams::new(nzu!(8192), nzu!(2048), WindowType::Hanning, false).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let planner = SpectrogramPlanner::new();
    let plan = planner
        .cqt_plan::<Power, f64>(&params, &cqt_params, None)
        .unwrap();

    let (n_bins, _) = plan.output_shape(signal_length).unwrap();

    assert_eq!(n_bins, nzu!(72)); // 12 * 6
}

#[test]
fn test_cqt_f_min_at_or_above_nyquist_is_an_error() {
    use spectrograms::source::{CqtSource, SpectrogramSource};

    let sample_rate = 44100.0;
    let samples = NonEmptyVec::new(vec![0.1; 8192]).unwrap();
    let stft = StftParams::new(nzu!(4096), nzu!(512), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    for f_min in [sample_rate / 2.0, 30_000.0] {
        let cqt_params = CqtParams::new(nzu!(12), nzu!(1), f_min).unwrap();

        let direct = cqt(&samples, sample_rate, &cqt_params, nzu!(512));
        assert!(
            matches!(direct, Err(SpectrogramError::InvalidInput(_))),
            "cqt() with f_min={f_min}: {direct:?}"
        );

        let plan = SpectrogramPlanner::new().cqt_plan::<Power, f64>(&params, &cqt_params, None);
        assert!(matches!(plan, Err(SpectrogramError::InvalidInput(_))));

        let mut source = CqtSource::new(sample_rate, nzu!(512), cqt_params);
        let matrix = SpectrogramSource::<f64>::compute_matrix(&mut source, &samples);
        assert!(matches!(matrix, Err(SpectrogramError::InvalidInput(_))));
    }
}

#[test]
fn test_cqt_invalid_sample_rate_is_an_error() {
    let samples = NonEmptyVec::new(vec![0.1; 4096]).unwrap();
    let cqt_params = CqtParams::new(nzu!(12), nzu!(2), 100.0).unwrap();
    for sample_rate in [0.0, -16000.0, f64::NAN, f64::INFINITY] {
        let result = cqt(&samples, sample_rate, &cqt_params, nzu!(512));
        assert!(matches!(result, Err(SpectrogramError::InvalidInput(_))));
    }
}

#[test]
fn test_cqt_drops_bins_above_nyquist() {
    // Two octaves from 6 kHz at 16 kHz: only the bins below 8 kHz are kept.
    let sample_rate = 16000.0;
    let samples = NonEmptyVec::new(vec![0.1; 4096]).unwrap();
    let cqt_params = CqtParams::new(nzu!(12), nzu!(2), 6000.0).unwrap();
    let result = cqt(&samples, sample_rate, &cqt_params, nzu!(512)).unwrap();
    assert!(result.frequencies.iter().all(|&f| f < sample_rate / 2.0));
    assert_eq!(result.n_bins().get(), result.frequencies.len().get());
    assert_eq!(result.n_bins().get(), 5); // 6000 * 2^(k/12) < 8000 for k = 0..=4
}
