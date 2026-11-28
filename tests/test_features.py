"""Fast checks that need neither the dataset nor Mojo."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f import features as F  # noqa: E402
from a2f.blendshapes import ARKIT52, JAW_OPEN, LIP_CHANNELS  # noqa: E402
from a2f.metrics import evaluate  # noqa: E402
from a2f.model import A2FNet, n_params, out_frames  # noqa: E402


def test_log_mel_matches_direct_dft():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(4000).astype(np.float32) * 0.1
    ref = F.log_mel(audio)
    fr = F.frames(audio).astype(np.float64)
    k = np.arange(F.NFFT // 2 + 1)
    n = np.arange(F.NFFT)
    dft = np.exp(-2j * np.pi * np.outer(n, k) / F.NFFT)
    power = np.abs(fr @ dft) ** 2
    direct = np.log(power @ F.mel_filterbank().astype(np.float64) + F.LOG_EPS)
    assert ref.shape == (4000 // F.HOP + 1, F.NMELS)
    np.testing.assert_allclose(ref, direct, atol=1e-4)


def test_filterbank_covers_range():
    fb = F.mel_filterbank()
    assert fb.shape == (F.NFFT // 2 + 1, F.NMELS)
    assert (fb.max(0) > 0).all(), "every mel band has at least one non-zero bin"
    assert fb.max() <= 1.0 + 1e-6


def test_model_is_small_and_shapes():
    m = A2FNet().eval()
    assert n_params(m) < 1_000_000
    for t in (8, 101, 300):
        with torch.no_grad():
            y = m(torch.randn(1, F.NMELS, t))
        assert y.shape == (1, out_frames(t), 52)


def test_blendshape_names():
    assert len(ARKIT52) == 52 and ARKIT52[JAW_OPEN] == "jawOpen"
    assert all(ARKIT52[i].startswith(("jaw", "mouth")) for i in LIP_CHANNELS)


def test_metrics_perfect_prediction():
    rng = np.random.default_rng(0)
    t = [rng.random((50, 52)).astype(np.float32) for _ in range(3)]
    m = evaluate(t, t)
    assert m["l1_all"] == 0 and m["l2_all"] == 0
    assert abs(m["jawOpen_corr"] - 1) < 1e-6 and abs(m["lip_corr"] - 1) < 1e-6
