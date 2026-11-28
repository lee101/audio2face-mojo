"""Mojo runtime vs PyTorch on held-out clips (needs the data and a built CLI).

Run `bash scripts/download_data.sh && python scripts/prepare_data.py` and
`python scripts/export_mojo.py` first; tests are skipped otherwise.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.features import load_wav, log_mel  # noqa: E402

A2F = ROOT / "build/a2f"
MEL = ROOT / "build/mel_dump"
CKPT = ROOT / "weights/a2f_student.pt"
WAVS = ROOT / "data/raw/data/AudioWAV"
SAMPLE = ROOT / "samples/sample.wav"


def held_out_wavs(n=6):
    from a2f.data import PREPARED, load_archive, split_indices

    if not PREPARED.exists():
        return [SAMPLE] if SAMPLE.exists() else []
    z = load_archive()
    sp = split_indices(z)
    ids = list(z["clip_id"][sp["test_unseen_speaker"][:n // 2]]) + \
        list(z["clip_id"][sp["test_unseen_speaker_sentence"][:n // 2]])
    return [WAVS / f"{i}.wav" for i in ids if (WAVS / f"{i}.wav").exists()]


needs_build = pytest.mark.skipif(not (A2F.exists() and MEL.exists() and CKPT.exists()),
                                 reason="build the Mojo CLI with scripts/export_mojo.py first")


def _read(path):
    from mojo_torch.weights import read_tensors

    return read_tensors(path)[0][1]


@needs_build
@pytest.mark.parametrize("wav", held_out_wavs())
def test_mel_matches_python(wav, tmp_path):
    subprocess.run([str(MEL), str(wav), str(tmp_path / "m.bin")], check=True, capture_output=True)
    m = _read(tmp_path / "m.bin")[0].T
    r = log_mel(load_wav(wav))
    assert m.shape == r.shape
    np.testing.assert_allclose(m, r, atol=2e-3, rtol=0)


@needs_build
@pytest.mark.parametrize("wav", held_out_wavs())
def test_blendshapes_match_pytorch(wav, tmp_path):
    from scripts.export_mojo import load_model

    model = load_model(CKPT)
    r = subprocess.run([str(A2F), str(wav), "--weights", str(ROOT / "mojo/net/weights.bin"),
                        "--dump", str(tmp_path / "y.bin")], check=True, capture_output=True, text=True)
    y = _read(tmp_path / "y.bin")
    with torch.no_grad():
        ref = model(torch.from_numpy(log_mel(load_wav(wav)).T[None].copy())).numpy()
    assert y.shape == ref.shape
    np.testing.assert_allclose(y, ref, atol=1e-3, rtol=0)
    assert "rtf" in r.stdout


STREAM = ROOT / "build/a2f_stream"


@pytest.mark.skipif(not (A2F.exists() and STREAM.exists()), reason="build with scripts/export_mojo.py first")
@pytest.mark.parametrize("wav", held_out_wavs(4))
def test_streaming_matches_offline(wav, tmp_path):
    """Chunked streaming (40 ms steps, carried GRU state) == offline network."""
    subprocess.run([str(A2F), str(wav), "--weights", str(ROOT / "mojo/net/weights.bin"),
                    "--dump", str(tmp_path / "off.bin")], check=True, capture_output=True)
    r = subprocess.run([str(STREAM), str(wav), "--weights", str(ROOT / "mojo/net_stream/weights.bin"),
                        "--dump", str(tmp_path / "st.bin")], check=True, capture_output=True, text=True)
    off, st = _read(tmp_path / "off.bin"), _read(tmp_path / "st.bin")
    assert off.shape == st.shape
    np.testing.assert_allclose(st, off, atol=1e-4, rtol=0)
    assert "algorithmic_latency_ms" in r.stdout
