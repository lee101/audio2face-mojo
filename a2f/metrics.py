"""Evaluation metrics: L1 / L2 per blendshape and lip-sync correlation."""
from __future__ import annotations

import numpy as np

from .blendshapes import ARKIT52, JAW_OPEN, LIP_CHANNELS


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else np.nan


def evaluate(preds: list[np.ndarray], targets: list[np.ndarray]) -> dict:
    """preds/targets: lists of [T, 52] arrays on the same frame grid."""
    P = np.concatenate(preds)
    T = np.concatenate(targets)
    err = P - T
    l1 = np.abs(err).mean(0)
    l2 = (err ** 2).mean(0)
    jaw_r = [_pearson(p[:, JAW_OPEN], t[:, JAW_OPEN]) for p, t in zip(preds, targets) if len(p) > 3]
    lip_r = []
    for p, t in zip(preds, targets):
        rs = [_pearson(p[:, c], t[:, c]) for c in LIP_CHANNELS if t[:, c].std() > 1e-3]
        rs = [r for r in rs if not np.isnan(r)]
        if rs:
            lip_r.append(np.mean(rs))
    # velocity error (smoothness / timing)
    vel = np.concatenate([np.abs(np.diff(p, axis=0) - np.diff(t, axis=0)).mean(0, keepdims=True)
                          for p, t in zip(preds, targets) if len(p) > 1]).mean(0)
    return {
        "l1_all": float(l1.mean()),
        "l2_all": float(l2.mean()),
        "l1_lip": float(l1[LIP_CHANNELS].mean()),
        "l2_lip": float(l2[LIP_CHANNELS].mean()),
        "jawOpen_l1": float(l1[JAW_OPEN]),
        "jawOpen_corr": float(np.nanmean(jaw_r)),
        "lip_corr": float(np.nanmean(lip_r)),
        "vel_l1_lip": float(vel[LIP_CHANNELS].mean()),
        "per_channel_l1": {n: float(v) for n, v in zip(ARKIT52, l1)},
        "per_channel_l2": {n: float(v) for n, v in zip(ARKIT52, l2)},
    }
