//! Checks that other binding crates can build this crate's Python classes from
//! Rust through the public `spectrograms::python` path.
#![cfg(feature = "python")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests unwrap and panic to fail fast"
)]

use non_empty_slice::NonEmptySlice;
use pyo3::prelude::*;
use spectrograms::binaural::{
    ILDSpectrogramParams, ILRSpectrogramParams, IPDSpectrogramParams, ITDSpectrogramParams,
    IldSpectrogram, IlrSpectrogram, IpdSpectrogram, ItdSpectrogram, compute_ild_spectrogram,
    compute_ilr_spectrogram, compute_ipd_spectrogram, compute_itd_spectrogram,
};
use spectrograms::python::{
    PyChromagram, PyILDSpectrogramParams, PyILRSpectrogramParams, PyIPDSpectrogramParams,
    PyITDSpectrogramParams, PyIldSpectrogram, PyIlrSpectrogram, PyIpdSpectrogram, PyItdSpectrogram,
    PyMdctParams, PyMfcc, PySpectrogram,
};
use spectrograms::{
    Chromagram, Decibels, LinearHz, MdctParams, Mfcc, Spectrogram, SpectrogramParams, StftParams,
    StftPlan, WindowType, nzu,
};

fn spectrogram_params() -> SpectrogramParams {
    let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
    SpectrogramParams::new(stft, 16000.0).unwrap()
}

fn stereo() -> (Vec<f64>, Vec<f64>) {
    let left = (0..4096).map(|i| (f64::from(i) * 0.05).sin()).collect();
    let right = (0..4096)
        .map(|i| f64::from(i).mul_add(0.05, 0.3).sin())
        .collect();
    (left, right)
}

/// Reads `shape` and `dtype` from a Python object through its Python
/// attributes, as a Python caller would.
fn shape_and_dtype(obj: &Bound<'_, PyAny>) -> ((usize, usize), String) {
    let shape = obj.getattr("shape").unwrap().extract().unwrap();
    let dtype = obj.getattr("dtype").unwrap().extract().unwrap();
    (shape, dtype)
}

#[test]
fn binaural_result_classes_are_built_from_rust() {
    let (l, r) = stereo();
    let audio = [
        NonEmptySlice::new(&l[..]).unwrap(),
        NonEmptySlice::new(&r[..]).unwrap(),
    ];
    let sp = spectrogram_params();
    let mut plan = StftPlan::<f64>::new(&sp).unwrap();

    let itd_params = ITDSpectrogramParams::new(sp.clone(), 100.0, 4000.0, None).unwrap();
    let ipd_params = IPDSpectrogramParams::new(sp.clone(), 100.0, 4000.0, true).unwrap();
    let ild_params = ILDSpectrogramParams::new(sp.clone(), 100.0, 4000.0).unwrap();
    let ilr_params = ILRSpectrogramParams::new(sp, 100.0, 4000.0).unwrap();

    let itd: ItdSpectrogram<f64> = compute_itd_spectrogram(audio, &itd_params, &mut plan).unwrap();
    let ipd: IpdSpectrogram<f64> = compute_ipd_spectrogram(audio, &ipd_params, &mut plan).unwrap();
    let ild: IldSpectrogram<f64> = compute_ild_spectrogram(audio, &ild_params, &mut plan).unwrap();
    let ilr: IlrSpectrogram<f64> = compute_ilr_spectrogram(audio, &ilr_params, &mut plan).unwrap();
    let expected = [
        (itd.n_bins().get(), itd.n_frames().get()),
        (ipd.n_bins().get(), ipd.n_frames().get()),
        (ild.n_bins().get(), ild.n_frames().get()),
        (ilr.n_bins().get(), ilr.n_frames().get()),
    ];

    Python::initialize();
    Python::attach(|py| {
        let objs = [
            Bound::new(py, PyItdSpectrogram::from_result(py, itd))
                .unwrap()
                .into_any(),
            Bound::new(py, PyIpdSpectrogram::from(ipd))
                .unwrap()
                .into_any(),
            Bound::new(py, PyIldSpectrogram::from(ild))
                .unwrap()
                .into_any(),
            Bound::new(py, PyIlrSpectrogram::from(ilr))
                .unwrap()
                .into_any(),
        ];
        for (obj, shape) in objs.iter().zip(expected) {
            assert_eq!(shape_and_dtype(obj), (shape, "float64".to_string()));
        }
    });

    // Parameter classes convert both ways.
    let py_itd = PyITDSpectrogramParams::from(itd_params);
    assert_eq!(py_itd.as_inner().start_freq(), 100.0);
    let _: ITDSpectrogramParams = py_itd.into_inner();
    let _: IPDSpectrogramParams = PyIPDSpectrogramParams::from(ipd_params).into();
    let _: ILDSpectrogramParams = PyILDSpectrogramParams::from(ild_params).into();
    let _: ILRSpectrogramParams = PyILRSpectrogramParams::from(ilr_params).into();
}

#[test]
fn other_result_constructors_are_public() {
    // Compile-time check: these constructors stay public.
    let _: fn(Python<'_>, Spectrogram<LinearHz, Decibels, f64>) -> PySpectrogram =
        PySpectrogram::from_spectrogram;
    let _: fn(Python<'_>, Mfcc<f32>) -> PyMfcc = PyMfcc::from_mfcc;
    let _: fn(Python<'_>, Chromagram<f64>) -> PyChromagram = PyChromagram::from_chromagram;

    let params = MdctParams::sine_window(nzu!(512)).unwrap();
    let py_params = PyMdctParams::from(params);
    assert_eq!(py_params.as_inner().window_size.get(), 512);
    let _: MdctParams = py_params.into();
}
