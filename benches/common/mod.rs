//! Shared helpers for the benchmarks.

/// The result of a benchmark function whose setup can fail.
pub type BenchResult = Result<(), Box<dyn std::error::Error>>;

/// Wraps fallible benchmark functions for `criterion_group!`.
///
/// For each `name` this defines `fallible::name(c: &mut Criterion)`, which calls
/// `name(c)` and prints the error instead of panicking when the setup fails, so
/// the remaining benchmarks still run.
macro_rules! fallible_benches {
    ($($name:ident),+ $(,)?) => {
        mod fallible {
            $(
                pub fn $name(c: &mut criterion::Criterion) {
                    if let Err(e) = super::$name(c) {
                        eprintln!("{} skipped: {e}", stringify!($name));
                    }
                }
            )+
        }
    };
}
