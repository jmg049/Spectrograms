//! Regression tests for numerical bugs, each checked against an independent reference.
use non_empty_slice::NonEmptyVec;
use spectrograms::*;

/// Glasberg & Moore (1990) ERB-number, the scale ERB filters should be evenly spaced on.
fn erb_number(hz: f64) -> f64 {
    21.4 * (1.0 + 0.00437 * hz).log10()
}

#[test]
fn erb_filters_are_evenly_spaced_on_the_erb_number_scale() {
    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, 16000.0).unwrap();
    let erb = ErbParams::new(nzu!(64), 50.0, 8000.0).unwrap();
    let samples = NonEmptyVec::new(vec![0.0_f64; 2048]).unwrap();
    let spec = ErbPowerSpectrogram::compute(&samples, &params, &erb, None).unwrap();
    let freqs = spec.axes().frequencies();

    let step = (erb_number(8000.0) - erb_number(50.0)) / 63.0;
    for (i, &f) in freqs.iter().enumerate() {
        let expected = erb_number(50.0) + i as f64 * step;
        assert!(
            (erb_number(f) - expected).abs() < 0.01,
            "filter {i} at {f:.1} Hz: ERB-number {:.3}, expected {expected:.3}",
            erb_number(f)
        );
    }
}
