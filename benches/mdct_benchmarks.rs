//! Benchmarks for MDCT/IMDCT computation.
//!
//! Run with: cargo bench --bench mdct_benchmarks --no-default-features --features realfft

#[macro_use]
mod common;

use common::BenchResult;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use non_empty_slice::NonEmptySlice;
use spectrograms::*;
use std::hint::black_box;

/// Generate a test audio signal (mix of sinusoids)
fn generate_signal(sample_rate: f64, duration: f64) -> Vec<f64> {
    let n_samples = (sample_rate * duration) as usize;
    (0..n_samples)
        .map(|i| {
            let t = i as f64 / sample_rate;
            (440.0 * 2.0 * std::f64::consts::PI * t).sin()
                + 0.5 * (880.0 * 2.0 * std::f64::consts::PI * t).sin()
                + 0.25 * (1760.0 * 2.0 * std::f64::consts::PI * t).sin()
        })
        .collect()
}

/// Benchmark forward MDCT at various window sizes (sine window, 50% hop)
fn bench_mdct_window_sizes(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("mdct_window_sizes");

    let signal = generate_signal(44100.0, 1.0);

    let configs = [
        (nzu!(256), "256"),
        (nzu!(512), "512"),
        (nzu!(1024), "1024"),
        (nzu!(2048), "2048"),
        (nzu!(4096), "4096"),
    ];

    for (window_size, label) in configs {
        let params = MdctParams::sine_window(window_size)?;
        group.throughput(Throughput::Elements(signal.len() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(label),
            &(&signal, &params),
            |b, &(sig, par)| {
                let sig = sig.as_slice();
                let sig = unsafe { NonEmptySlice::from_slice_unchecked(sig) };
                b.iter(|| black_box(mdct(black_box(sig), par)));
            },
        );
    }

    group.finish();
    Ok(())
}

/// Benchmark inverse MDCT (IMDCT) at various window sizes
fn bench_imdct_window_sizes(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("imdct_window_sizes");

    let signal = generate_signal(44100.0, 1.0);
    let signal = NonEmptySlice::new(signal.as_slice()).ok_or("signal is empty")?;
    let configs = [
        (nzu!(256), "256"),
        (nzu!(512), "512"),
        (nzu!(1024), "1024"),
        (nzu!(2048), "2048"),
        (nzu!(4096), "4096"),
    ];

    for (window_size, label) in configs {
        let params = MdctParams::sine_window(window_size)?;
        let coeffs = mdct(signal, &params)?;
        group.throughput(Throughput::Elements(signal.len().get() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(label),
            &(&coeffs, &params),
            |b, &(co, par)| {
                b.iter(|| black_box(imdct(black_box(co), par, None)));
            },
        );
    }

    group.finish();
    Ok(())
}

/// Benchmark full MDCT → IMDCT roundtrip
fn bench_mdct_roundtrip(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("mdct_roundtrip");

    let signal = generate_signal(44100.0, 1.0);
    let signal = NonEmptySlice::new(signal.as_slice()).ok_or("signal is empty")?;
    let orig_len = signal.len();

    let configs = [
        (nzu!(512), "512"),
        (nzu!(1024), "1024"),
        (nzu!(2048), "2048"),
        (nzu!(4096), "4096"),
    ];

    for (window_size, label) in configs {
        let params = MdctParams::sine_window(window_size)?;
        group.throughput(Throughput::Elements(signal.len().get() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(label),
            &(&signal, &params),
            |b, &(sig, par)| {
                b.iter(|| {
                    black_box(
                        mdct(black_box(sig), par)
                            .and_then(|coeffs| imdct(&coeffs, par, Some(orig_len.get()))),
                    )
                });
            },
        );
    }

    group.finish();
    Ok(())
}

/// Benchmark effect of hop size on throughput (window_size=2048)
fn bench_mdct_hop_sizes(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("mdct_hop_sizes");

    let signal = generate_signal(44100.0, 1.0);
    let signal = NonEmptySlice::new(signal.as_slice()).ok_or("signal is empty")?;
    let window_size = nzu!(2048);

    let hop_configs = [
        (nzu!(512), "25pct"),
        (nzu!(1024), "50pct"),
        (nzu!(1536), "75pct"),
    ];

    for (hop_size, label) in hop_configs {
        let params = MdctParams::new(window_size, hop_size, WindowType::Hanning)?;
        group.throughput(Throughput::Elements(signal.len().get() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(label),
            &(&signal, &params),
            |b, &(sig, par)| {
                b.iter(|| black_box(mdct(black_box(sig), par)));
            },
        );
    }

    group.finish();
    Ok(())
}

/// Benchmark different window types (sine vs Hanning vs Blackman), window_size=2048
fn bench_mdct_window_types(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("mdct_window_types");

    let signal = generate_signal(44100.0, 1.0);
    let signal = NonEmptySlice::new(signal.as_slice()).ok_or("signal is empty")?;
    let window_size = nzu!(2048);
    let hop_size = nzu!(1024);

    group.throughput(Throughput::Elements(signal.len().get() as u64));

    // Sine window (perfect-reconstruction)
    let sine_params = MdctParams::sine_window(window_size)?;
    group.bench_function("sine", |b| {
        b.iter(|| black_box(mdct(black_box(signal), &sine_params)));
    });

    // Hanning window
    let hanning_params = MdctParams::new(window_size, hop_size, WindowType::Hanning)?;
    group.bench_function("hanning", |b| {
        b.iter(|| black_box(mdct(black_box(signal), &hanning_params)));
    });

    // Blackman window
    let blackman_params = MdctParams::new(window_size, hop_size, WindowType::Blackman)?;
    group.bench_function("blackman", |b| {
        b.iter(|| black_box(mdct(black_box(signal), &blackman_params)));
    });

    group.finish();
    Ok(())
}

/// Benchmark at typical audio codec window sizes (AAC=2048, MP3=1152, Opus=480)
fn bench_mdct_codec_sizes(c: &mut Criterion) -> BenchResult {
    let mut group = c.benchmark_group("mdct_codec_sizes");

    let signal = generate_signal(44100.0, 1.0);
    let signal = NonEmptySlice::new(signal.as_slice()).ok_or("signal is empty")?;

    // MP3: window_size=1152 (N=576 MDCT coefficients per frame)
    // AAC: window_size=2048 (N=1024)
    // Opus: window_size=480 (N=240)
    // Vorbis: window_size=2048 (N=1024)
    let codec_configs = [
        (nzu!(480), nzu!(240), "opus_480"),
        (nzu!(1152), nzu!(576), "mp3_1152"),
        (nzu!(2048), nzu!(1024), "aac_2048"),
    ];

    for (window_size, hop_size, label) in codec_configs {
        let params = MdctParams::sine_window(window_size)?;
        group.throughput(Throughput::Elements(signal.len().get() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(label),
            &(&signal, &params),
            |b, &(sig, par)| {
                b.iter(|| black_box(mdct(black_box(sig), par)));
            },
        );
        let _ = hop_size; // used only for documentation
    }

    group.finish();
    Ok(())
}

fallible_benches!(
    bench_mdct_window_sizes,
    bench_imdct_window_sizes,
    bench_mdct_roundtrip,
    bench_mdct_hop_sizes,
    bench_mdct_window_types,
    bench_mdct_codec_sizes,
);

criterion_group!(
    benches,
    fallible::bench_mdct_window_sizes,
    fallible::bench_imdct_window_sizes,
    fallible::bench_mdct_roundtrip,
    fallible::bench_mdct_hop_sizes,
    fallible::bench_mdct_window_types,
    fallible::bench_mdct_codec_sizes,
);
criterion_main!(benches);
