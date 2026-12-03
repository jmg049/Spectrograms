"""Tests for ``ChromaNorm`` and its use in ``ChromaParams``."""

import numpy as np
import pytest
import spectrograms as sg


@pytest.fixture
def signal():
    sr = 16000
    t = np.arange(sr) / sr
    return np.sin(2 * np.pi * 440.0 * t) + 0.5 * np.sin(2 * np.pi * 660.0 * t), sr


@pytest.fixture
def stft():
    return sg.StftParams(n_fft=4096, hop_size=1024, window=sg.WindowType.hanning)


def chroma(signal, stft, norm):
    samples, sr = signal
    params = sg.ChromaParams(norm=norm) if norm is not None else sg.ChromaParams()
    return np.asarray(sg.compute_chromagram(samples, stft, sr, params))


def test_chroma_norm_is_exported():
    assert "ChromaNorm" in sg.__all__
    for name in ("none", "l1", "l2", "max"):
        assert isinstance(getattr(sg.ChromaNorm, name), sg.ChromaNorm)


def test_l1_frames_sum_to_one(signal, stft):
    data = chroma(signal, stft, sg.ChromaNorm.l1)
    np.testing.assert_allclose(data.sum(axis=0), 1.0, rtol=1e-9)


def test_l2_frames_have_unit_norm(signal, stft):
    data = chroma(signal, stft, sg.ChromaNorm.l2)
    np.testing.assert_allclose(np.linalg.norm(data, axis=0), 1.0, rtol=1e-9)


def test_max_frames_peak_at_one(signal, stft):
    data = chroma(signal, stft, sg.ChromaNorm.max)
    np.testing.assert_allclose(data.max(axis=0), 1.0, rtol=1e-9)


def test_default_norm_is_l2(signal, stft):
    np.testing.assert_array_equal(
        chroma(signal, stft, None), chroma(signal, stft, sg.ChromaNorm.l2)
    )


def test_none_leaves_frames_unnormalised(signal, stft):
    data = chroma(signal, stft, sg.ChromaNorm.none)
    assert not np.allclose(np.linalg.norm(data, axis=0), 1.0)
