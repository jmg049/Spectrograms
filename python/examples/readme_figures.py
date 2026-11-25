"""Generate every figure used in README.md.

    python python/examples/readme_figures.py [output_dir]

Requires: spectrograms (2.2.0 or newer; earlier releases have ERB, Kaiser, 2D filter and CQT
timing bugs), numpy, scipy, matplotlib. Output defaults to imgs/readme/.
Figures use the README example parameters where one exists, on signals chosen to
make the output easy to interpret.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage, signal

import spectrograms as sg

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "imgs" / "readme"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- style
BG, PANEL, INK, MUTED, GRID = "#0f1420", "#161d2d", "#e8ecf4", "#8d98b0", "#2a3349"
ACCENT = ["#5cc8ff", "#ff9e64", "#9ece6a", "#bb9af7", "#f7768e", "#e0af68"]
SPEC = LinearSegmentedColormap.from_list(
    "spec", ["#0b1020", "#1b2a6b", "#5b3fa0", "#c5456e", "#ff9e64", "#fff3c4"])
DIV = LinearSegmentedColormap.from_list("div", ["#5cc8ff", "#1b2438", "#ff9e64"])

mpl.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "font.family": "DejaVu Sans", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": mpl.cycler(color=ACCENT), "figure.dpi": 100,
    "savefig.dpi": 160, "lines.linewidth": 1.6,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


def show_spec(ax, data, times, freqs, cmap=SPEC, vmin=None, vmax=None, log_y=False, label=None):
    im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[times[0], times[-1], freqs[0], freqs[-1]], interpolation="nearest")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.015, fraction=0.04)
    cb.outline.set_visible(False)
    if label:
        cb.set_label(label, color=MUTED)
    cb.ax.tick_params(colors=MUTED)
    return im


def edges_to_extent(n, lo, hi):
    return np.linspace(lo, hi, n)


# --------------------------------------------------------------------------- signals
SR = 16000
t = np.arange(SR) / SR
sine = np.sin(2 * np.pi * 440 * t)

# richer 2 s demo signal: rising chirp + vibrato harmonic tone + clicks
T2 = np.arange(2 * SR) / SR
chirp = 0.6 * np.sin(2 * np.pi * (200 * T2 + 1400 * T2**2 / 2))
tone = sum(a * np.sin(2 * np.pi * h * 220 * T2 + 3 * np.sin(2 * np.pi * 5 * T2))
           for h, a in [(1, .5), (2, .3), (3, .2), (4, .12)])
clicks = np.zeros_like(T2)
for c in (0.5, 1.0, 1.5):
    clicks[int(c * SR):int(c * SR) + 40] = 1.0
demo = (chirp + tone + clicks) * 0.6
demo += 0.01 * np.random.default_rng(0).standard_normal(demo.size)

# =========================================================================== 1. quick start
stft = sg.StftParams(n_fft=512, hop_size=256, window=sg.WindowType.hanning, centre=True)
params = sg.SpectrogramParams(stft, sample_rate=SR)
spec = sg.compute_linear_power_spectrogram(sine, params)
data = np.asarray(spec.data)

fig = plt.figure(figsize=(11, 6))
gs = fig.add_gridspec(2, 3, width_ratios=[3, 0.07, 1.1], height_ratios=[1, 2.4], hspace=0.38, wspace=0.28)
ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[1, 0]); cax = fig.add_subplot(gs[1, 1])
ax2 = fig.add_subplot(gs[1, 2], sharey=ax1)
m = t < 0.02
ax0.plot(t[m] * 1000, sine[m], color=ACCENT[0]); ax0.set_xlabel("Time (ms)"); ax0.set_ylabel("Amplitude")
ax0.set_title("Input: 440 Hz sine wave (first 20 ms)")
ddb = 10 * np.log10(data + 1e-10)
im = ax1.imshow(ddb, origin="lower", aspect="auto", cmap=SPEC, vmin=-60,
                extent=[spec.times[0], spec.times[-1], 0, spec.frequencies[-1]], interpolation="nearest")
ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Frequency (Hz)")
for sp in ax1.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.set_title("dB", color=MUTED, fontsize=9)
ax1.set_title(f"Power spectrogram — {spec.n_bins} bins × {spec.n_frames} frames")
ax1.annotate("440 Hz", (0.5, 440), (0.55, 1500), color="white", fontsize=10,
             arrowprops=dict(arrowstyle="->", color="white", lw=.9))
ax2.plot(ddb[:, data.shape[1] // 2], spec.frequencies, color=ACCENT[1])
ax2.set_xlim(-60, None); ax2.set_xlabel("dB"); ax2.set_title("One frame", fontsize=10)
plt.setp(ax2.get_yticklabels(), visible=False)
ax2.grid(color=GRID, lw=.6)
save(fig, "quickstart_spectrogram")

# =========================================================================== 2. mel
mel = sg.MelParams(n_mels=80, f_min=0.0, f_max=8000.0)
db = sg.LogParams(floor_db=-80.0)
lin_db = sg.compute_linear_db_spectrogram(demo, params, db)
mel_db = sg.compute_mel_db_spectrogram(demo, params, mel, db)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
im0 = axs[0].imshow(np.asarray(lin_db.data), origin="lower", aspect="auto", cmap=SPEC, vmin=-80,
                    extent=[0, lin_db.times[-1], 0, lin_db.frequencies[-1]], interpolation="nearest")
axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("Frequency (Hz)")
for s_ in axs[0].spines.values(): s_.set_visible(False)
axs[0].set_title(f"Linear (Hz) — {lin_db.n_bins} bins")
axs[1].imshow(np.asarray(mel_db.data), origin="lower", aspect="auto", cmap=SPEC, vmin=-80,
              extent=[0, mel_db.times[-1], 0, mel_db.n_bins], interpolation="nearest")
axs[1].set_title(f"Mel — {mel_db.n_bins} bands, 0–8 kHz")
axs[1].set_xlabel("Time (s)"); axs[1].set_ylabel("Mel band")
for s in axs[1].spines.values(): s.set_visible(False)
cb = fig.colorbar(im0, ax=axs, pad=0.02, fraction=0.03); cb.outline.set_visible(False); cb.set_label("dB", color=MUTED)
fig.suptitle("Same signal, two frequency axes: the mel scale gives low frequencies more resolution",
             x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold", y=1.02)
save(fig, "mel_spectrogram")

# =========================================================================== 3. frequency scales
planner_params = params
scales = {
    "Linear": sg.compute_linear_db_spectrogram(demo, params, db),
    "Mel": sg.compute_mel_db_spectrogram(demo, params, mel, db),
    "ERB": sg.compute_erb_db_spectrogram(demo, params, sg.ErbParams(n_filters=64, f_min=50.0, f_max=8000.0), db),
    "Log-Hz": sg.compute_loghz_db_spectrogram(demo, params, sg.LogHzParams(n_bins=96, f_min=50.0, f_max=8000.0), db),
}
try:
    cqt_stft = sg.StftParams(n_fft=2048, hop_size=256, window=sg.WindowType.hanning, centre=True)
    scales["CQT"] = sg.compute_cqt_db_spectrogram(
        demo, sg.SpectrogramParams(cqt_stft, sample_rate=SR),
        sg.CqtParams(bins_per_octave=12, n_octaves=6, f_min=55.0), db)
except Exception as e:  # keep going if CQT signature differs
    print("CQT skipped:", e)
fig, axs = plt.subplots(2, 3, figsize=(15, 7.6))
for ax, (name, s) in zip(axs.flat, scales.items()):
    ax.imshow(np.asarray(s.data), origin="lower", aspect="auto", cmap=SPEC, vmin=-80,
              extent=[0, s.times[-1], 0, s.n_bins], interpolation="nearest")
    ax.set_title(f"{name} · {s.n_bins} bins"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    f = np.asarray(s.frequencies); idx = np.linspace(0, len(f) - 1, 6).round().astype(int)
    ax.set_yticks(idx + 0.5); ax.set_yticklabels([f"{v:.0f}" for v in f[idx]])
    for sp in ax.spines.values(): sp.set_visible(False)
for ax in list(axs.flat)[len(scales):]:
    ax.axis("off")
fig.suptitle("Frequency scales — same chirp + harmonic tone + 3 clicks", x=0.01, ha="left",
             color=INK, fontsize=13, fontweight="bold", y=0.97)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "frequency_scales")

# =========================================================================== 4. amplitude scales
pw = sg.compute_linear_power_spectrogram(demo, params)
mg = sg.compute_linear_magnitude_spectrogram(demo, params)
dbs = sg.compute_linear_db_spectrogram(demo, params, db)
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, s, name, lab, vm in [(axs[0], pw, "Power |X|²", "power", None), (axs[1], mg, "Magnitude |X|", "magnitude", None),
                             (axs[2], dbs, "Decibels 10·log₁₀(power)", "dB", -80)]:
    im = ax.imshow(np.asarray(s.data), origin="lower", aspect="auto", cmap=SPEC, vmin=vm,
                   extent=[0, s.times[-1], 0, s.frequencies[-1]])
    ax.set_title(name); ax.set_xlabel("Time (s)")
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False)
axs[0].set_ylabel("Frequency (Hz)")
fig.tight_layout()
save(fig, "amplitude_scales")

# =========================================================================== 5. window functions
N = 512
wins = {
    "Rectangular": np.ones(N),
    "Hanning": sg.WindowType.make_hanning(N),
    "Hamming": sg.WindowType.make_hamming(N),
    "Blackman": sg.WindowType.make_blackman(N),
    "Kaiser β=8": sg.WindowType.make_kaiser(N, beta=8.0),
    "Gaussian σ=77 samples": sg.WindowType.make_gaussian(N, std=77.0),
}
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
nfft = 8192
for i, (name, w) in enumerate(wins.items()):
    w = np.asarray(w, dtype=float)
    a.plot(np.arange(N), w, color=ACCENT[i % 6], label=name)
    H = np.abs(np.fft.rfft(w, nfft)); H = 20 * np.log10(H / H.max() + 1e-12)
    b.plot(np.linspace(0, 0.5, H.size) * N, H, color=ACCENT[i % 6], lw=1.2, label=name)
a.set_title("Time domain"); a.set_xlabel("Sample"); a.set_ylabel("Amplitude")
b.set_title("Frequency response"); b.set_xlabel("Frequency (bins)"); b.set_ylabel("dB")
b.set_xlim(0, 20); b.set_ylim(-120, 3)
fig.legend(*a.get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="upper center",
           bbox_to_anchor=(0.5, 0.02), fontsize=9, ncols=len(wins))
for ax in (a, b): ax.grid(color=GRID, lw=.6)
fig.tight_layout()
save(fig, "window_functions")

# window effect on spectrogram of two close tones with different amplitudes
f_strong = 64.5 * SR / 1024  # halfway between FFT bins: worst-case leakage
two = np.sin(2 * np.pi * f_strong * t) + 10 ** (-50 / 20) * np.sin(2 * np.pi * 1406.25 * t)
fig, ax = plt.subplots(figsize=(9, 4))
for i, (name, wt) in enumerate([("Rectangular", sg.WindowType.rectangular), ("Hanning", sg.WindowType.hanning),
                                ("Blackman", sg.WindowType.blackman)]):
    p = sg.SpectrogramParams(sg.StftParams(1024, 512, wt, True), sample_rate=SR)
    s = sg.compute_linear_db_spectrogram(two, p, sg.LogParams(-140.0))
    frame = np.asarray(s.data)[:, s.n_frames // 2]
    ax.plot(s.frequencies, frame - frame.max(), color=ACCENT[i], label=name, lw=1.3)
ax.set_xlim(500, 2000); ax.set_ylim(-110, 5); ax.grid(color=GRID, lw=.6)
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("dB relative to peak")
ax.set_title("Spectral leakage: a 1008 Hz tone and a −50 dB tone at 1406 Hz")
ax.annotate("weak tone", (1406.25, -50), (1520, -30), color=INK, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=INK, lw=.9))
ax.legend(frameon=False, labelcolor=INK)
save(fig, "window_leakage")

# =========================================================================== 6. 2D FFT / image
n = 256
yy, xx = np.mgrid[0:n, 0:n]
# a more illustrative test image: shapes + fine stripes
shapes = np.zeros((n, n))
shapes[40:120, 40:120] = 1.0
shapes[150:220, 130:230] = 0.6
shapes[((yy - 170) ** 2 + (xx - 70) ** 2) < 30**2] = 0.9
shapes += 0.15 * (np.sin(2 * np.pi * xx / 8) > 0)

spectrum = sg.fft2d(shapes)
blurred = np.asarray(sg.convolve_fft(shapes, sg.gaussian_kernel_2d(9, 2.0)))
edges = np.asarray(sg.highpass_filter(shapes, 0.1))
power = np.fft.fftshift(np.log10(np.asarray(sg.power_spectrum_2d(shapes)) + 1), axes=0)
fig, axs = plt.subplots(1, 4, figsize=(15, 4.3))
axs[0].imshow(shapes, cmap="gray"); axs[0].set_title("Input image")
axs[1].imshow(power, cmap=SPEC, aspect="auto", extent=[0, 0.5, -0.5, 0.5])
axs[1].set_title(f"Power spectrum (log) {spectrum.shape}")
axs[1].set_xlabel("Horizontal frequency (cycles/px)"); axs[1].set_ylabel("Vertical", labelpad=0)
axs[2].imshow(blurred, cmap="gray"); axs[2].set_title("convolve_fft · Gaussian 9×9, σ=2")
v = np.abs(edges).max()
axs[3].imshow(edges, cmap=DIV, vmin=-v, vmax=v); axs[3].set_title("highpass_filter · cutoff 0.1")
for i, ax in enumerate(axs):
    if i != 1:
        ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout()
save(fig, "fft2d")

# =========================================================================== 7. MFCC
stft_m = sg.StftParams(512, 160, sg.WindowType.hanning, True)
mfccs = np.asarray(sg.compute_mfcc(demo, stft_m, sample_rate=SR, n_mels=40, mfcc_params=sg.MfccParams(n_mfcc=13)))
mel40 = sg.compute_mel_db_spectrogram(demo, sg.SpectrogramParams(stft_m, SR), sg.MelParams(40, 0.0, 8000.0), db)
fig, grid = plt.subplots(2, 2, figsize=(10.5, 6.2), gridspec_kw=dict(width_ratios=[1, 0.02], hspace=0.3, wspace=0.03))
axs = grid[:, 0]; grid[0, 1].axis("off")
ext = [0, 2, 0, 1]
axs[0].imshow(np.asarray(mel40.data), origin="lower", aspect="auto", cmap=SPEC, vmin=-80,
              extent=[0, 2, 0, 40]); axs[0].set_ylabel("Mel band"); axs[0].set_title("40-band mel spectrogram of the same signal")
v = np.percentile(np.abs(mfccs[1:]), 98)
axs[1].imshow(mfccs, origin="lower", aspect="auto", cmap=DIV, vmin=-v, vmax=v,
              extent=[0, 2, 0, 13], interpolation="nearest")
axs[1].set_ylabel("Coefficient"); axs[1].set_xlabel("Time (s)")
cb = fig.colorbar(axs[1].images[0], cax=grid[1, 1]); cb.outline.set_visible(False)
axs[1].set_title(f"MFCCs — shape {mfccs.shape}, one column per frame")
for ax in axs:
    for sp in ax.spines.values(): sp.set_visible(False)
save(fig, "mfcc")

# =========================================================================== 8. chromagram
SR2 = 22050
notes = [("C4", 261.63), ("E4", 329.63), ("G4", 392.00), ("A4", 440.0), ("F4", 349.23), ("D4", 293.66)]
seg = int(0.5 * SR2)
melody = np.concatenate([
    sum(a * np.sin(2 * np.pi * f * h * np.arange(seg) / SR2) for h, a in [(1, 1), (2, .4), (3, .2)])
    * np.hanning(seg) ** 0.3 for _, f in notes])
st = sg.StftParams(4096, 512, sg.WindowType.hanning, True)
chroma = sg.compute_chromagram(melody, st, sample_rate=SR2, chroma_params=sg.ChromaParams.music_standard())
cd = np.asarray(chroma.data); labels = list(chroma.labels)
fig, axs = plt.subplots(2, 1, figsize=(10, 5.8), gridspec_kw=dict(height_ratios=[1, 2.2]), sharex=True)
dur = len(melody) / SR2
tm = np.arange(len(melody)) / SR2
axs[0].plot(tm, melody, color=ACCENT[0], lw=.5)
for i, (nm, _) in enumerate(notes):
    axs[0].text((i + .5) * .5, 1.85, nm, ha="center", va="top", color=INK, fontsize=9)
axs[0].set_ylim(-1.5, 1.9); axs[0].set_ylabel("Amplitude"); axs[0].set_title("Input: C4 – E4 – G4 – A4 – F4 – D4 (0.5 s each, with harmonics)")
axs[1].imshow(cd, origin="lower", aspect="auto", cmap=SPEC, extent=[0, dur, -.5, 11.5], interpolation="nearest")
axs[1].set_yticks(range(12)); axs[1].set_yticklabels(labels); axs[1].set_xlabel("Time (s)"); axs[1].set_ylabel("Pitch class")
axs[1].set_title(f"Chromagram — shape {cd.shape}: one row per pitch class")
for ax in axs:
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout()
save(fig, "chromagram")

# =========================================================================== 9. binaural
SRB = 44100
Tb = np.arange(4 * SRB) / SRB
rng = np.random.default_rng(1)
src = ndimage.gaussian_filter1d(rng.standard_normal(Tb.size), 0.7)

# upsample before reading at fractional delays, so interpolation does not colour the spectrum
UP = 8
src_up = signal.resample_poly(src, UP, 1)
def delayed(d):
    """src delayed by d seconds (scalar or per-sample array)."""
    return np.interp((Tb - d) * SRB * UP, np.arange(src_up.size), src_up)

# the source pans from left to right: positive values favour the left ear
pan = np.linspace(1.0, -1.0, Tb.size)
true_itd = 0.6e-3 * pan   # seconds; below 1 / (2 * 620 Hz) so the phase never wraps
true_ild = 9.0 * pan      # dB
stereo = np.stack([src, delayed(true_itd) * 10 ** (-true_ild / 20)])
bp = sg.SpectrogramParams(sg.StftParams(4096, 1024, sg.WindowType.hanning, True), sample_rate=SRB)

specs = {
    "itd": sg.compute_itd_spectrogram(stereo, sg.ITDSpectrogramParams(bp, start_freq=50.0, end_freq=620.0)),
    "ipd": sg.compute_ipd_spectrogram(stereo, sg.IPDSpectrogramParams(bp, start_freq=50.0, end_freq=620.0, wrapped=True)),
    "ild": sg.compute_ild_spectrogram(stereo, sg.ILDSpectrogramParams(bp, start_freq=1700.0, end_freq=4600.0)),
    "ilr": sg.compute_ilr_spectrogram(stereo, sg.ILRSpectrogramParams(bp, start_freq=1700.0, end_freq=4600.0)),
}
# name, title, band, display scale, colour limit
info = {"itd": ("ITD — time difference (ms)", 50, 620, 1e3, 0.7), "ipd": ("IPD — phase difference (rad)", 50, 620, 1, 2.4),
        "ild": ("ILD — level difference (dB)", 1700, 4600, 1, 10), "ilr": ("ILR — level ratio [-1, 1]", 1700, 4600, 1, 0.7)}
fig, axs = plt.subplots(2, 2, figsize=(12.5, 7), layout="constrained")
for ax, (k, (title, lo, hi, scale, lim)) in zip(axs.flat, info.items()):
    s = specs[k]; d = np.asarray(s.data) * scale
    im = ax.imshow(d, origin="lower", aspect="auto", cmap=DIV, vmin=-lim, vmax=lim,
                   extent=[0, s.times[-1], lo, hi], interpolation="nearest")
    ax.set_title(f"{title} · {d.shape[0]} bins"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False)
fig.suptitle("A noise source panning left → right: ITD +0.6 → −0.6 ms, level difference +9 → −9 dB",
             x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
save(fig, "binaural")

# compare measured per-frame medians with what was imposed (skip the zero-padded edge frames)
frames = np.arange(specs["itd"].n_frames) * 1024 / SRB
sel = (frames > 0.1) & (frames < 3.9)
want_itd = np.interp(frames, Tb, true_itd); want_ild = np.interp(frames, Tb, true_ild)
f_ipd = np.asarray(specs["ipd"].frequencies)
print("binaural max error: ITD %.4f ms, ILD %.3f dB, IPD %.3f rad" % (
    np.abs(np.median(specs["itd"].data, axis=0) - want_itd)[sel].max() * 1e3,
    np.abs(np.median(specs["ild"].data, axis=0) - want_ild)[sel].max(),
    np.abs(np.median(np.asarray(specs["ipd"].data) - 2 * np.pi * f_ipd[:, None] * want_itd, axis=0))[sel].max()))

# diff example: two static sources whose delays differ
base = int(round(0.4e-3 * SRB)); other = base * 3 // 2
ref = np.stack([src, np.roll(src, base) * 0.5])
test = np.stack([src, np.roll(src, other) * 0.5])
print("expected ITD diff (ms)", (other - base) / SRB * 1e3)
itd_params = sg.ITDSpectrogramParams(bp, start_freq=50.0, end_freq=620.0)
dif, mean_deg, mean_itd = sg.compute_itd_spectrogram_diff(ref, test, itd_params)
fig, ax = plt.subplots(figsize=(9, 3.6))
dd = np.asarray(dif) * 1e3
tt = np.arange(dd.size) * 1024 / SRB
ax.plot(tt, dd, color=ACCENT[1]); ax.fill_between(tt, 0, dd, color=ACCENT[1], alpha=.15)
ax.set_ylim(0, dd.max() * 1.25)
ax.set_xlabel("Time (s)"); ax.set_ylabel("ITD difference (ms)")
ax.set_title(f"compute_itd_spectrogram_diff — mean difference {mean_deg:.2f}° ({mean_itd*1e3:.2f} ms)")
for sp in ax.spines.values(): sp.set_visible(False)
print("measured ITD diff (ms)", mean_itd * 1e3, "deg", mean_deg)
save(fig, "binaural_itd_diff")

# =========================================================================== 10. MDCT
SRM = 44100
tm_ = np.arange(SRM) / SRM
sig = np.sin(2 * np.pi * 440 * tm_)
sig2 = 0.7 * np.sin(2 * np.pi * (300 * tm_ + 3000 * tm_**2 / 2)) + 0.3 * np.sin(2 * np.pi * 440 * tm_)
mp = sg.MdctParams.sine_window(window_size=1024)
coef = np.asarray(sg.mdct(sig2, mp))
rec = np.asarray(sg.imdct(coef, mp, original_length=len(sig2)))
L = min(len(rec), len(sig2))  # note: imdct may return fewer samples than original_length
rec, sig2 = rec[:L], sig2[:L]; tm_ = tm_[:L]
err = rec - sig2
print('mdct recon len', L, 'max err', np.abs(err).max(), 'interior', np.abs(err[1024:-1024]).max())
fig = plt.figure(figsize=(11, 6.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=.45, wspace=.18)
ax = fig.add_subplot(gs[0, :])
v = np.percentile(np.abs(coef), 99)
im = ax.imshow(np.sign(coef) * np.log1p(np.abs(coef)), origin="lower", aspect="auto", cmap=DIV,
               extent=[0, coef.shape[1] * mp.hop_size / SRM, 0, SRM / 2], interpolation="nearest")
ax.set_ylim(0, 5000)
ax.set_title(f"MDCT coefficients — {coef.shape[0]} bins × {coef.shape[1]} frames (signed, log-compressed)")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, pad=.01); cb.outline.set_visible(False)
a2 = fig.add_subplot(gs[1, 0]); a3 = fig.add_subplot(gs[1, 1])
m = slice(22050, 22050 + 400)
a2.plot((tm_[m] - tm_[m][0]) * 1000, sig2[m], color=ACCENT[0], label="original")
a2.plot((tm_[m] - tm_[m][0]) * 1000, rec[m], color=ACCENT[1], ls="--", label="IMDCT")
a2.set_xlabel("Time (ms)"); a2.set_title("Mid-signal: IMDCT lies on the original"); a2.set_ylim(-1.15, 1.7); a2.legend(frameon=False, labelcolor=INK, fontsize=9, ncols=2, loc="upper center")
a3.plot(tm_ * 1000, err, color=ACCENT[4], lw=.8)
a3.set_title(f"Error: {np.abs(err[1024:-1024]).max():.0e} inside, edge frames lack overlap"); a3.set_xlabel("Time (ms)")
a3.set_ylim(-1, 1)
save(fig, "mdct")

print("done ->", OUT)
