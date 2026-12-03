//! Regression tests for numerical bugs, each checked against an independent reference.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]
use ndarray::Array2;
use non_empty_slice::NonEmptyVec;
use spectrograms::image_ops::{bandpass_filter, highpass_filter, lowpass_filter};
use spectrograms::*;
use std::f64::consts::PI;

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

/// A cosine with `ky` cycles vertically and `kx` cycles horizontally.
fn grating(rows: usize, cols: usize, ky: usize, kx: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        (2.0 * PI * (ky as f64 * i as f64 / rows as f64 + kx as f64 * j as f64 / cols as f64)).cos()
    })
}

fn peak(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn highpass_and_lowpass_use_radial_frequency_in_both_directions() {
    // 256x256 with cutoff 0.1: radius = 0.1 * 128 = 12.8 cycles per image.
    for k in [0, 2, 12, 14, 32, 124, 128] {
        for (ky, kx) in [(k, 0), (0, k)] {
            let img = grating(256, 256, ky, kx);
            let pass = if k as f64 > 12.8 { 1.0 } else { 0.0 };
            let hp = peak(&highpass_filter(&img.view(), 0.1).unwrap());
            let lp = peak(&lowpass_filter(&img.view(), 0.1).unwrap());
            assert!(
                (hp - pass).abs() < 1e-9,
                "highpass ky={ky} kx={kx}: gain {hp}"
            );
            assert!(
                (lp - (1.0 - pass)).abs() < 1e-9,
                "lowpass ky={ky} kx={kx}: gain {lp}"
            );
        }
    }
}

#[test]
fn bandpass_treats_both_directions_alike_on_odd_widths() {
    // 128x129 with band (0.2, 0.6): radii 12.8 and 38.4.
    for (k, pass) in [(5, 0.0), (20, 1.0), (36, 1.0), (50, 0.0), (64, 0.0)] {
        for (ky, kx) in [(k, 0), (0, k)] {
            let img = grating(128, 129, ky, kx);
            let got = peak(&bandpass_filter(&img.view(), 0.2, 0.6).unwrap());
            // peak sample of a cosine on an odd-length axis falls just short of 1
            assert!(
                (got - pass).abs() < 1e-2,
                "bandpass ky={ky} kx={kx}: gain {got}"
            );
        }
    }
}

#[test]
fn kaiser_window_matches_the_bessel_series_definition() {
    fn i0(x: f64) -> f64 {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..60 {
            term *= (x / (2.0 * k as f64)).powi(2);
            sum += term;
        }
        sum
    }
    for beta in [2.0, 5.0, 8.0, 14.0] {
        let w = try_make_window::<f64>(WindowType::Kaiser { beta }, nzu!(512)).unwrap();
        for (n, &got) in w.iter().enumerate() {
            let r = 2.0 * n as f64 / 511.0 - 1.0;
            let want = i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0(beta);
            assert!(
                (got - want).abs() < 1e-6,
                "beta {beta}, n {n}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn cqt_frames_are_centred_on_their_timestamps() {
    let sr = 16000.0;
    let stft = StftParams::new(nzu!(2048), nzu!(256), WindowType::Hanning, true).unwrap();
    let params = SpectrogramParams::new(stft, sr).unwrap();
    let cqt = CqtParams::new(nzu!(12), nzu!(6), 55.0).unwrap();
    let mut click = vec![0.0_f64; 32000];
    // on a frame centre (frame 63): short kernels do not cover the gaps between hops
    let at = 63 * 256;
    click[at] = 1.0;
    let samples = NonEmptyVec::new(click).unwrap();
    let spec = CqtPowerSpectrogram::compute(&samples, &params, &cqt, None).unwrap();

    for bin in [24, 36, 48, 60, 71] {
        // energy-weighted mean time of the click in this bin
        let row = spec.data().row(bin);
        let total: f64 = row.iter().sum();
        let mean: f64 = row
            .iter()
            .zip(spec.axes().times())
            .map(|(p, t)| p * t)
            .sum::<f64>()
            / total;
        let want = at as f64 / sr;
        assert!(
            (mean - want).abs() < 0.016,
            "bin {bin}: click at {want:.4} s seen at {mean:.4} s"
        );
    }
}

/// A custom window whose `size` field disagrees with its coefficient count.
fn mismatched_custom_window() -> WindowType {
    WindowType::Custom {
        coefficients: std::sync::Arc::new(vec![1.0; 4]),
        size: nzu!(8),
    }
}

#[test]
fn stft_params_reject_custom_window_with_wrong_coefficient_count() {
    let err = StftParams::new(nzu!(8), nzu!(4), mismatched_custom_window(), false);
    assert!(err.is_err(), "4 coefficients cannot window 8-sample frames");
}

#[test]
fn try_make_window_rejects_custom_window_of_wrong_size() {
    assert!(try_make_window::<f64>(mismatched_custom_window(), nzu!(8)).is_err());
    let w = WindowType::custom(vec![1.0; 4]).unwrap();
    assert!(try_make_window::<f64>(w.clone(), nzu!(8)).is_err());
    assert_eq!(try_make_window::<f64>(w, nzu!(4)).unwrap().len().get(), 4);
    let hann = try_make_window::<f64>(WindowType::Hanning, nzu!(16)).unwrap();
    assert_eq!(hann.len().get(), 16);
}

#[test]
fn mdct_returns_error_for_custom_window_of_wrong_size() {
    let mut params = MdctParams::sine_window(nzu!(8)).unwrap();
    params.window = WindowType::custom(vec![1.0; 4]).unwrap();
    let samples = NonEmptyVec::new(vec![0.0_f64; 32]).unwrap();
    assert!(mdct(&samples, &params).is_err());
}
