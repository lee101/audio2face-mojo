"""Dataset splits over the prepared CREMA-D + teacher-label archive."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data/prepared/crema_a2f.npz"
# Sentences never seen in training ("I wonder what this is about",
# "The airplane is almost full"), used for the unseen-sentence test split.
HELD_OUT_SENTENCES = ("IWW", "TAI")


@dataclass
class Clips:
    mel: list[np.ndarray]  # [T, 64] float32
    lab: list[np.ndarray]  # [T, 52] float32 (100 fps)
    ids: list[str]


def load_archive(path=PREPARED):
    return np.load(path, allow_pickle=False)


def split_indices(z) -> dict[str, np.ndarray]:
    actors = np.array(sorted(set(z["actor"].tolist())))
    test_actors = set(actors[::9].tolist())
    val_actors = set(actors[4::9].tolist())
    a = z["actor"]
    s = z["sentence"]
    held = np.isin(s, HELD_OUT_SENTENCES)
    is_test = np.isin(a, list(test_actors))
    is_val = np.isin(a, list(val_actors))
    is_train = ~is_test & ~is_val
    return {
        "train": np.where(is_train & ~held)[0],
        "val": np.where(is_val & ~held)[0],
        "test_unseen_speaker": np.where(is_test & ~held)[0],
        "test_unseen_speaker_sentence": np.where(is_test & held)[0],
    }


def gather(z, idx) -> Clips:
    off = z["offsets"]
    mel, lab = z["mel"], z["lab"]
    ids = z["clip_id"]
    return Clips([mel[off[i]:off[i + 1]].astype(np.float32) for i in idx],
                 [lab[off[i]:off[i + 1]].astype(np.float32) for i in idx],
                 [str(ids[i]) for i in idx])
