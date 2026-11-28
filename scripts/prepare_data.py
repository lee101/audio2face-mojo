"""Join teacher blendshape labels with CREMA-D audio and precompute features.

Writes data/prepared/crema_a2f.npz with, for every clip, log-mel features at
100 fps and the teacher's ARKit-52 weights linearly resampled from 30 fps to
the same 100 fps grid (frame t <-> time t/100 s).
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.features import FPS, load_wav, log_mel  # noqa: E402

TEACHER_FPS = 30.0


def process(row):
    wav = ROOT / "data/raw/data" / row["audio_path_hint"]
    if not wav.exists():
        return None
    audio = load_wav(wav)
    mel = log_mel(audio)
    bs = np.asarray(row["nim_bs"], dtype=np.float32)  # [T30, 52]
    t_feat = np.arange(len(mel)) / FPS
    t_lab = np.arange(len(bs)) / TEACHER_FPS
    lab = np.stack([np.interp(t_feat, t_lab, bs[:, c]) for c in range(bs.shape[1])], axis=1)
    return row["clip_id"], mel.astype(np.float16), lab.astype(np.float16), len(audio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/prepared/crema_a2f.npz"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = []
    for split in ("train", "validation", "test"):
        t = pq.read_table(ROOT / f"data/teacher/{split}.parquet",
                          columns=["clip_id", "source", "actor_id", "emotion_label", "audio_path_hint", "nim_bs"])
        rows.extend(r for r in t.to_pylist() if r["source"] == "cremad")
    print("teacher rows (cremad):", len(rows))
    meta = {r["clip_id"]: r for r in rows}
    with Pool(args.workers) as pool:
        res = [r for r in pool.imap(process, rows, chunksize=16) if r is not None]
    res.sort(key=lambda r: r[0])
    ids = [r[0] for r in res]
    lens = np.array([len(r[1]) for r in res])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             mel=np.concatenate([r[1] for r in res]),
             lab=np.concatenate([r[2] for r in res]),
             offsets=offsets,
             n_samples=np.array([r[3] for r in res]),
             clip_id=np.array(ids),
             actor=np.array([meta[i]["actor_id"] for i in ids]),
             sentence=np.array([i.split("_")[1] for i in ids]),
             emotion=np.array([meta[i]["emotion_label"] for i in ids]))
    print(f"wrote {out}: {len(ids)} clips, {offsets[-1]} frames ({offsets[-1] / FPS / 3600:.2f} h)")


if __name__ == "__main__":
    main()
