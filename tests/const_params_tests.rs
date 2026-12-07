#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]
use spectrograms::{
    ErbParams, ErbSpacing, GammatoneParams, MelParams, SpectrogramParams, StftParams, WindowType,
    nzu,
};

const STFT: StftParams = StftParams::const_new::<2048, 512>();
const STFT_EQUAL: StftParams = StftParams::const_new::<64, 64>();
const SPEC: SpectrogramParams = SpectrogramParams::const_new::<1280, 320, 16000>();
const MEL: MelParams = MelParams::const_new::<80, 0, 8000>();
const ERB: ErbParams = ErbParams::const_new::<21, 50, 8000>();
const GAMMA: GammatoneParams = ERB.with_spacing(ErbSpacing::AppleTr35).with_db_floor(-45.0);

#[test]
fn stft_const_matches_new() {
    let checked = StftParams::new(nzu!(2048), nzu!(512), WindowType::Hanning, true).unwrap();
    assert_eq!(STFT, checked);
    let checked = StftParams::new(nzu!(64), nzu!(64), WindowType::Hanning, true).unwrap();
    assert_eq!(STFT_EQUAL, checked);
}

#[test]
fn stft_with_centre_matches_new() {
    let checked = StftParams::new(nzu!(2048), nzu!(512), WindowType::Hanning, false).unwrap();
    assert_eq!(STFT.with_centre(false), checked);
}

#[test]
fn spectrogram_const_matches_builder() {
    let checked = SpectrogramParams::builder()
        .sample_rate(16000.0)
        .n_fft(nzu!(1280))
        .hop_size(nzu!(320))
        .window(WindowType::Hanning)
        .centre(true)
        .build()
        .unwrap();
    assert_eq!(SPEC.stft(), checked.stft());
    assert_eq!(SPEC.sample_rate_hz(), checked.sample_rate_hz());
}

#[test]
fn mel_const_matches_new() {
    assert_eq!(MEL, MelParams::new(nzu!(80), 0.0, 8000.0).unwrap());
}

#[test]
fn erb_const_matches_new() {
    assert_eq!(ERB, ErbParams::new(nzu!(21), 50.0, 8000.0).unwrap());
    let checked = ErbParams::new(nzu!(21), 50.0, 8000.0)
        .unwrap()
        .with_spacing(ErbSpacing::AppleTr35)
        .with_db_floor(-45.0);
    assert_eq!(GAMMA, checked);
}
