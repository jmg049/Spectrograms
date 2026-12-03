#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]
use non_empty_slice::{NonEmptyVec, non_empty_vec};
use spectrograms::{
    LinearDbSpectrogram, LinearMagnitudeSpectrogram, LinearPowerSpectrogram, LogParams,
    MelDbSpectrogram, MelMagnitudeSpectrogram, MelParams, MelPowerSpectrogram, SpectrogramParams,
    SpectrogramPlanner, StftParams, WindowType, nzu,
};
use std::f64::consts::PI;
use std::num::NonZeroUsize;

/// Generate a sine wave at a specific frequency
fn sine_wave(freq: f64, sample_rate: f64, duration: f64) -> NonEmptyVec<f64> {
    let n_samples = (duration * sample_rate) as usize;
    let v = (0..n_samples)
        .map(|i| (2.0 * PI * freq * i as f64 / sample_rate).sin())
        .collect();
    NonEmptyVec::new(v).unwrap()
}

#[test]
fn test_linear_power_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();

    assert_eq!(spec.n_bins(), nzu!(257)); // n_fft/2 + 1
}

#[test]
fn test_linear_magnitude_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let spec = LinearMagnitudeSpectrogram::compute(&samples, &params, None).unwrap();

    assert_eq!(spec.n_bins(), nzu!(257));
}

#[test]
fn test_linear_db_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let db = LogParams::new(-80.0).unwrap();

    let spec = LinearDbSpectrogram::compute(&samples, &params, Some(&db)).unwrap();

    assert_eq!(spec.n_bins(), nzu!(257));

    // Check that all values are >= floor_db
    for &val in spec.data().iter() {
        assert!(val >= -80.0, "Value {} is below floor", val);
    }
}

#[test]
fn test_mel_power_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let mel = MelParams::new(nzu!(80), 0.0, 8000.0).unwrap();

    let spec = MelPowerSpectrogram::compute(&samples, &params, &mel, None).unwrap();

    assert_eq!(spec.n_bins(), nzu!(80));
}

#[test]
fn test_mel_magnitude_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let mel = MelParams::new(nzu!(80), 0.0, 8000.0).unwrap();

    let spec = MelMagnitudeSpectrogram::compute(&samples, &params, &mel, None).unwrap();

    assert_eq!(spec.n_bins(), nzu!(80));
}

#[test]
fn test_mel_db_spectrogram_basic() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let mel = MelParams::new(nzu!(80), 0.0, 8000.0).unwrap();
    let db = LogParams::new(-80.0).unwrap();

    let spec = MelDbSpectrogram::compute(&samples, &params, &mel, Some(&db)).unwrap();

    assert_eq!(spec.n_bins(), nzu!(80));

    // Check that all values are >= floor_db
    for &val in spec.data().iter() {
        assert!(val >= -80.0, "Value {} is below floor", val);
    }
}

#[test]
fn test_spectrogram_short_input() {
    let samples: NonEmptyVec<f64> = non_empty_vec![1.0, 2.0, 3.0, 4.0, 5.0];

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, 16000.0).unwrap();

    // Should still work even with very short input (produces 1 frame)
    let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();
    assert_eq!(spec.n_frames(), nzu!(1));
}

#[test]
fn test_spectrogram_plan_reuse() {
    let sample_rate = 16000.0;
    let samples1 = sine_wave(440.0, sample_rate, 0.5);
    let samples2 = sine_wave(880.0, sample_rate, 0.5);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let planner = SpectrogramPlanner::new();
    let mut plan = planner
        .linear_plan::<spectrograms::Power, _>(&params, None)
        .unwrap();

    let spec1 = plan.compute(&samples1).unwrap();
    let spec2 = plan.compute(&samples2).unwrap();

    // Both should have same structure
    assert_eq!(spec1.n_bins(), spec2.n_bins());

    // But different data
    assert_ne!(spec1.data(), spec2.data());
}

#[test]
fn test_mel_f_max_exceeds_nyquist() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let mel = MelParams::new(nzu!(80), 0.0, 10000.0).unwrap(); // 10kHz > 8kHz Nyquist

    let result = MelPowerSpectrogram::compute(&samples, &params, &mel, None);
    assert!(result.is_err());
}

#[test]
fn test_different_windows() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let windows = non_empty_vec![
        WindowType::Rectangular,
        WindowType::Hanning,
        WindowType::Hamming,
        WindowType::Blackman,
        WindowType::Kaiser { beta: 5.0 },
        WindowType::Gaussian { std: 0.5 },
    ];

    for window in windows {
        let stft = StftParams::new(nzu!(512), nzu!(256), window.clone(), true).unwrap();
        let params = SpectrogramParams::new(stft, sample_rate).unwrap();

        let spec = LinearPowerSpectrogram::compute(&samples, &params, None);
        assert!(spec.is_ok(), "Failed with window: {window}");
    }
}

#[test]
fn test_frequency_axis() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();

    let freqs = spec.axes().frequencies();
    assert_eq!(freqs.len(), spec.n_bins());

    // First frequency should be 0
    assert!((freqs[0] - 0.0).abs() < 1e-6);

    // Last frequency should be close to Nyquist
    let nyquist = sample_rate / 2.0;
    assert!((freqs[freqs.len().get() - 1] - nyquist).abs() < 1e-3);

    // Frequencies should be monotonically increasing
    for i in 1..freqs.len().get() {
        assert!(freqs[i] > freqs[i - 1]);
    }
}

#[test]
fn test_time_axis() {
    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 1.0);

    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();

    let times = spec.axes().times();
    assert_eq!(times.len(), spec.n_frames());

    // First time should be 0
    assert!((times[0] - 0.0).abs() < 1e-6);

    // Times should be monotonically increasing
    for i in 1..times.len().get() {
        assert!(times[i] > times[i - 1]);
    }

    // Time step should be hop_size / sample_rate
    let expected_dt = 256.0 / sample_rate;
    for i in 1..times.len().get() {
        let dt = times[i] - times[i - 1];
        assert!((dt - expected_dt).abs() < 1e-6);
    }
}

/// Mel band centres from `librosa.mel_frequencies(n_mels + 2, fmin, fmax)[1:-1]`
/// (Slaney scale, librosa 0.11.0).
const MEL_8_300_6000: [f64; 8] = [
    570.8243121733832,
    841.6486243467664,
    1122.9854445616181,
    1484.8080533896587,
    1963.20884307759,
    2595.7489607760044,
    3432.091644823245,
    4537.90148294776,
];
const MEL_10_0_4000: [f64; 10] = [
    213.11369887646455,
    426.2273977529291,
    639.3410966293936,
    852.4547955058582,
    1069.9578529953026,
    1332.955212798976,
    1660.597746307455,
    2068.7753411091335,
    2577.283644698391,
    3210.7841065374623,
];

#[test]
fn test_mel_frequencies_follow_f_min_and_f_max() {
    use spectrograms::MelNorm;

    let sample_rate = 16000.0;
    let samples = sine_wave(440.0, sample_rate, 0.25);
    let stft = StftParams::new(nzu!(1024), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();

    let cases: [(NonZeroUsize, f64, f64, &[f64]); 2] = [
        (nzu!(8), 300.0, 6000.0, &MEL_8_300_6000),
        (nzu!(10), 0.0, 4000.0, &MEL_10_0_4000),
    ];
    for (n_mels, f_min, f_max, expected) in cases {
        for norm in [MelNorm::None, MelNorm::Slaney, MelNorm::L1, MelNorm::L2] {
            let mel = MelParams::with_norm(n_mels, f_min, f_max, norm).unwrap();
            let power = MelPowerSpectrogram::compute(&samples, &params, &mel, None).unwrap();
            let db = MelDbSpectrogram::compute(
                &samples,
                &params,
                &mel,
                Some(&LogParams::new(-80.0).unwrap()),
            )
            .unwrap();
            for freqs in [power.frequencies(), db.frequencies()] {
                assert_eq!(freqs.len().get(), expected.len());
                for (got, want) in freqs.iter().zip(expected) {
                    assert!(
                        (got - want).abs() <= 1e-9 * want,
                        "{norm:?} f_min={f_min} f_max={f_max}: {got} != {want}"
                    );
                }
            }
            let (lo, hi) = power.frequency_range();
            assert_eq!(lo, power.frequencies()[0]);
            assert_eq!(hi, *power.frequencies().last());
        }
    }
}

#[test]
fn test_mel_frequencies_match_planner() {
    let sample_rate = 22050.0;
    let samples = sine_wave(1000.0, sample_rate, 0.25);
    let stft = StftParams::new(nzu!(2048), nzu!(512), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sample_rate).unwrap();
    let mel = MelParams::new(nzu!(40), 125.0, 7600.0).unwrap();

    let direct = MelPowerSpectrogram::compute(&samples, &params, &mel, None).unwrap();
    let mut plan = SpectrogramPlanner::new()
        .mel_plan::<spectrograms::Power, f64>(&params, &mel, None)
        .unwrap();
    let planned = plan.compute(&samples).unwrap();
    assert_eq!(direct.frequencies(), planned.frequencies());
    assert!(direct.frequencies()[0] > 125.0);
    assert!(*direct.frequencies().last() < 7600.0);
}

#[test]
fn test_times_are_frame_centres() {
    let sample_rate = 16000.0;
    let n_fft = 512;
    let hop = 128;
    let samples = sine_wave(440.0, sample_rate, 0.5);

    for centre in [true, false] {
        let stft = StftParams::new(nzu!(512), nzu!(128), WindowType::Hanning, centre).unwrap();
        let params = SpectrogramParams::new(stft, sample_rate).unwrap();
        let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();
        let offset = if centre { 0 } else { n_fft / 2 };
        for (i, &t) in spec.times().iter().enumerate() {
            let want = (i * hop + offset) as f64 / sample_rate;
            assert!(
                (t - want).abs() < 1e-12,
                "centre={centre} frame {i}: {t} != {want}"
            );
        }
    }
}

#[test]
fn test_uncentred_impulse_peaks_at_its_time() {
    // A click at a known time must land in the frame whose reported time is
    // closest to it, whether or not the frames are centred.
    let sample_rate = 16000.0;
    let click = 4016usize;
    let mut v = vec![0.0; 8000];
    v[click] = 1.0;
    let samples = NonEmptyVec::new(v).unwrap();

    for centre in [true, false] {
        let stft = StftParams::new(nzu!(512), nzu!(64), WindowType::Hanning, centre).unwrap();
        let params = SpectrogramParams::new(stft, sample_rate).unwrap();
        let spec = LinearPowerSpectrogram::compute(&samples, &params, None).unwrap();
        let energy: Vec<f64> = spec.data().columns().into_iter().map(|c| c.sum()).collect();
        let peak = energy
            .iter()
            .enumerate()
            .fold((0, f64::MIN), |b, (i, &e)| if e > b.1 { (i, e) } else { b })
            .0;
        let click_time = click as f64 / sample_rate;
        assert!(
            (spec.times()[peak] - click_time).abs() <= 0.5 * 64.0 / sample_rate,
            "centre={centre}: peak frame time {} vs click {click_time}",
            spec.times()[peak]
        );
    }
}

#[test]
fn test_binaural_times_match_spectrogram_times() {
    use spectrograms::StftPlan;
    use spectrograms::binaural::{ITDSpectrogramParams, compute_itd_spectrogram};

    let sample_rate = 16000.0;
    let left = sine_wave(500.0, sample_rate, 0.25);
    let right = sine_wave(500.0, sample_rate, 0.25);
    for centre in [true, false] {
        let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, centre).unwrap();
        let params = SpectrogramParams::new(stft, sample_rate).unwrap();
        let itd_params = ITDSpectrogramParams::new(params.clone(), 100.0, 4000.0, None).unwrap();
        let mut plan = StftPlan::<f64>::new(&params).unwrap();
        let itd = compute_itd_spectrogram([&left, &right], &itd_params, &mut plan).unwrap();
        let spec = LinearPowerSpectrogram::compute(&left, &params, None).unwrap();
        assert_eq!(itd.times(), spec.times(), "centre={centre}");
    }
}
