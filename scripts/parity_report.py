"""Measure Mojo-vs-PyTorch parity and Mojo latency on held-out clips.

Writes results/parity.json. Needs data/prepared + built binaries.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.data import load_archive, split_indices  # noqa: E402
from a2f.features import load_wav, log_mel  # noqa: E402
from mojo_torch.weights import read_tensors  # noqa: E402
from scripts.export_mojo import load_model  # noqa: E402

B = ROOT / "build"


def run(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def main(n_per_split=20):
    z = load_archive()
    sp = split_indices(z)
    model = load_model(ROOT / "weights/a2f_student.pt")
    clips = []
    for split in ("test_unseen_speaker", "test_unseen_speaker_sentence"):
        clips += [(split, str(c)) for c in z["clip_id"][sp[split][:: max(1, len(sp[split]) // n_per_split)]][:n_per_split]]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for split, cid in clips:
            wav = ROOT / "data/raw/data/AudioWAV" / f"{cid}.wav"
            run([B / "mel_dump", wav, td / "m.bin"])
            mel_mojo = read_tensors(td / "m.bin")[0][1][0].T
            mel_py = log_mel(load_wav(wav))
            out = run([B / "a2f", wav, "--weights", ROOT / "mojo/net/weights.bin", "--dump", td / "y.bin",
                       "--bench", 20])
            y = read_tensors(td / "y.bin")[0][1]
            sout = run([B / "a2f_stream", wav, "--weights", ROOT / "mojo/net_stream/weights.bin",
                        "--dump", td / "s.bin"])
            ys = read_tensors(td / "s.bin")[0][1]
            with torch.no_grad():
                ref = model(torch.from_numpy(mel_py.T[None].copy())).numpy()
                ref_on_mojo_mel = model(torch.from_numpy(mel_mojo.T[None].copy())).numpy()
            f = lambda k: float(re.search(rf"{k} ([\d.e+-]+)", out).group(1))  # noqa: E731
            g = lambda k: float(re.search(rf"{k} ([\d.e+-]+)", sout).group(1))  # noqa: E731
            rows.append({
                "clip": cid, "split": split, "audio_s": f("audio_s"),
                "mel_max_abs": float(np.abs(mel_mojo - mel_py).max()),
                "mel_mean_abs": float(np.abs(mel_mojo - mel_py).mean()),
                "bs_max_abs_vs_torch": float(np.abs(y - ref).max()),
                "net_max_abs_same_input": float(np.abs(y - ref_on_mojo_mel).max()),
                "stream_vs_offline_max_abs": float(np.abs(ys - y).max()),
                "mel_ms": f("mel_ms"), "net_ms": f("net_ms"), "total_ms": f("total_ms"), "rtf": f("rtf"),
                "per_frame_us": f("per_frame_us"),
                "stream_step_ms_median": float(re.search(r"median ([\d.e+-]+)", sout).group(1)),
                "stream_step_ms_p99": g("p99"), "stream_rtf": g("rtf"),
            })
    keys = [k for k in rows[0] if k not in ("clip", "split")]
    summary = {}
    for k in keys:
        v = np.array([r[k] for r in rows])
        summary[k] = {"max": float(v.max()), "mean": float(v.mean()), "median": float(np.median(v))}
    out = {"clips": len(rows), "summary": summary, "rows": rows}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/parity.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in keys:
        print(f"{k:28s} max {summary[k]['max']:.3g}  mean {summary[k]['mean']:.3g}  median {summary[k]['median']:.3g}")


if __name__ == "__main__":
    main()
