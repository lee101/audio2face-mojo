"""Reference log-mel front end. The Mojo runtime (mojo/mel.mojo) implements
exactly the same computation; tests check the two agree.

  sample rate 16 kHz, frame hop 160 (10 ms -> 100 frames/s), window 400
  (25 ms, periodic Hann) zero-padded to a 512-point real FFT, power spectrum,
  64 HTK-mel triangular filters 20-8000 Hz, log(mel + 1e-6).

Frame t is centred on sample t*hop (samples outside the clip are zero), and a
clip of N samples has N // hop + 1 frames.
"""
from __future__ import annotations

import math

import numpy as np

SR = 16000
HOP = 160
WIN = 400
NFFT = 512
NMELS = 64
FMIN = 20.0
FMAX = 8000.0
LOG_EPS = 1e-6
FPS = SR / HOP  # 100 feature frames / s


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(n_mels=NMELS, n_fft=NFFT, sr=SR, fmin=FMIN, fmax=FMAX) -> np.ndarray:
    """[n_fft//2+1, n_mels] triangular HTK filters (unnormalised, peak 1)."""
    nb = n_fft // 2 + 1
    freqs = np.arange(nb, dtype=np.float64) * sr / n_fft
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((nb, n_mels), dtype=np.float64)
    for m in range(n_mels):
        lo, ce, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (freqs - lo) / (ce - lo)
        down = (hi - freqs) / (hi - ce)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


def hann(n=WIN) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * k / n)).astype(np.float32)


def num_frames(n_samples: int) -> int:
    return n_samples // HOP + 1


def frames(audio: np.ndarray) -> np.ndarray:
    """[T, NFFT] windowed, zero-padded frames."""
    audio = np.asarray(audio, dtype=np.float32)
    T = num_frames(len(audio))
    half = WIN // 2
    padded = np.concatenate([np.zeros(half, np.float32), audio, np.zeros(WIN, np.float32)])
    idx = np.arange(T)[:, None] * HOP + np.arange(WIN)[None, :]
    fr = padded[idx] * hann()[None, :]
    out = np.zeros((T, NFFT), dtype=np.float32)
    out[:, :WIN] = fr
    return out


def log_mel(audio: np.ndarray) -> np.ndarray:
    """[T, NMELS] float32 log-mel features."""
    spec = np.fft.rfft(frames(audio).astype(np.float64), n=NFFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ mel_filterbank()
    return np.log(mel + LOG_EPS).astype(np.float32)


def load_wav(path) -> np.ndarray:
    """Mono float32 at 16 kHz (resampled with scipy if needed)."""
    import soundfile as sf

    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        g = math.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a
