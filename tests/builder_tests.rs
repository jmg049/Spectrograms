#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]
use spectrograms::{LogHzParams, MelParams, SpectrogramParams, StftParams, WindowType, nzu};

#[test]
fn test_stft_builder() {
    let stft = StftParams::builder()
        .n_fft(nzu!(1024))
        .hop_size(nzu!(256))
        .window(WindowType::Hamming)
        .centre(false)
        .build()
        .unwrap();

    assert_eq!(stft.n_fft(), nzu!(1024));
    assert_eq!(stft.hop_size(), nzu!(256));
    assert_eq!(stft.window(), WindowType::Hamming);
    assert!(!stft.centre());
}

#[test]
fn test_stft_builder_defaults() {
    let stft = StftParams::builder()
        .n_fft(nzu!(512))
        .hop_size(nzu!(128))
        .build()
        .unwrap();

    assert_eq!(stft.n_fft(), nzu!(512));
    assert_eq!(stft.hop_size(), nzu!(128));
    assert_eq!(stft.window(), WindowType::Hanning); // default
    assert!(stft.centre()); // default
}

#[test]
fn test_stft_builder_missing_n_fft() {
    let result = StftParams::builder().hop_size(nzu!(256)).build();
    assert!(result.is_err());
}

#[test]
fn test_stft_builder_missing_hop_size() {
    let result = StftParams::builder().n_fft(nzu!(512)).build();
    assert!(result.is_err());
}

#[test]
fn test_spectrogram_params_builder() {
    let params = SpectrogramParams::builder()
        .sample_rate(44100.0)
        .n_fft(nzu!(2048))
        .hop_size(nzu!(512))
        .window(WindowType::Blackman)
        .centre(true)
        .build()
        .unwrap();

    assert_eq!(params.sample_rate_hz(), 44100.0);
    assert_eq!(params.stft().n_fft(), nzu!(2048));
    assert_eq!(params.stft().hop_size(), nzu!(512));
}

#[test]
fn test_spectrogram_params_builder_missing_sample_rate() {
    let result = SpectrogramParams::builder()
        .n_fft(nzu!(512))
        .hop_size(nzu!(256))
        .build();
    assert!(result.is_err());
}

#[test]
fn test_spectrogram_params_speech_default() {
    let params = SpectrogramParams::speech_default(16000.0).unwrap();

    assert_eq!(params.sample_rate_hz(), 16000.0);
    assert_eq!(params.stft().n_fft(), nzu!(512));
    assert_eq!(params.stft().hop_size(), nzu!(160));
}

#[test]
fn test_spectrogram_params_music_default() {
    let params = SpectrogramParams::music_default(44100.0).unwrap();

    assert_eq!(params.sample_rate_hz(), 44100.0);
    assert_eq!(params.stft().n_fft(), nzu!(2048));
    assert_eq!(params.stft().hop_size(), nzu!(512));
}

#[test]
fn test_mel_params_standard() {
    let mel = MelParams::try_standard(16000.0).unwrap();

    assert_eq!(mel.n_mels(), nzu!(128));
    assert_eq!(mel.f_min(), 0.0);
    assert_eq!(mel.f_max(), 8000.0);
}

#[test]
fn test_mel_params_speech_standard() {
    let mel = MelParams::speech_standard();

    assert_eq!(mel.n_mels(), nzu!(40));
    assert_eq!(mel.f_min(), 0.0);
    assert_eq!(mel.f_max(), 8000.0);
}

#[test]
fn mel_params_try_standard_rejects_bad_sample_rates() {
    for sr in [0.0, -16000.0, f64::NAN, f64::INFINITY] {
        assert!(MelParams::try_standard(sr).is_err(), "sample rate {sr}");
    }
}

#[test]
fn loghz_params_try_standard_rejects_bad_sample_rates() {
    for sr in [0.0, 40.0, -16000.0, f64::NAN, f64::INFINITY] {
        assert!(LogHzParams::try_standard(sr).is_err(), "sample rate {sr}");
    }
    assert_eq!(
        LogHzParams::try_standard(16000.0).unwrap(),
        LogHzParams::standard(16000.0)
    );
}
