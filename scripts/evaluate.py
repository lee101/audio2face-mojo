"""Evaluate the trained student and two baselines on the held-out splits.

Baselines:
  * mean pose: the training-set mean of every blendshape, constant in time;
  * energy ridge: ridge regression from frame log-energy (+-5 frame context,
    i.e. a loudness-driven "lip flap" rig) to all 52 weights.
All numbers are on the 50 fps output grid against the Audio2Face-3D teacher.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.data import gather, load_archive, split_indices  # noqa: E402
from a2f.metrics import evaluate  # noqa: E402
from a2f.model import A2FNet, n_params  # noqa: E402

CTX = 5


def energy_feats(mel):
    e = np.log(np.exp(mel.astype(np.float64)).sum(1))[::2]  # 50 fps
    e = (e - 0.0) / 10.0
    pad = np.pad(e, CTX, mode="edge")
    X = np.stack([pad[i:i + len(e)] for i in range(2 * CTX + 1)], 1)
    return np.concatenate([X, np.ones((len(e), 1))], 1)


def fit_ridge(clips, lam=1e-2):
    X = np.concatenate([energy_feats(m) for m in clips.mel])
    Y = np.concatenate([l[::2] for l in clips.lab])
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def ema(p, a):
    if a <= 0:
        return p
    out = p.copy()
    for t in range(1, len(p)):
        out[t] = a * out[t - 1] + (1 - a) * p[t]
    return out


@torch.no_grad()
def student_preds(model, clips):
    out = []
    for m in clips.mel:
        out.append(model(torch.from_numpy(m.T[None].copy()))[0].numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/a2f/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "results/metrics.json"))
    args = ap.parse_args()
    z = load_archive()
    sp = split_indices(z)
    train = gather(z, sp["train"])
    mean_pose = np.concatenate([l[::2] for l in train.lab]).mean(0)
    W = fit_ridge(train)
    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    model = A2FNet(channels=a["channels"], hidden=a["hidden"])
    model.load_state_dict(ck["model"])
    model.eval()
    # choose the EMA smoothing factor on the validation split
    val = gather(z, sp["val"])
    vp = student_preds(model, val)
    vt = [l[::2][: len(p)] for l, p in zip(val.lab, vp)]
    best_a, best_l1 = 0.0, None
    for a_ in (0.0, 0.2, 0.4, 0.6):
        l1 = evaluate([ema(p[: len(t)], a_) for p, t in zip(vp, vt)], vt)["l1_lip"]
        if best_l1 is None or l1 < best_l1:
            best_a, best_l1 = a_, l1
    results = {"params": n_params(model), "epoch": ck["epoch"], "ema_alpha": best_a, "splits": {}}
    for split in ("val", "test_unseen_speaker", "test_unseen_speaker_sentence"):
        c = gather(z, sp[split])
        tg = [l[::2] for l in c.lab]
        sp_ = student_preds(model, c)
        sp_ = [p[: len(t)] for p, t in zip(sp_, tg)]
        res = {
            "clips": len(tg),
            "student": evaluate(sp_, tg),
            "student_ema": evaluate([ema(p, best_a) for p in sp_], tg),
            "mean_pose": evaluate([np.tile(mean_pose, (len(t), 1)) for t in tg], tg),
            "energy_ridge": evaluate([energy_feats(m)[: len(t)] @ W for m, t in zip(c.mel, tg)], tg),
        }
        results["splits"][split] = res
        print(f"\n== {split} ({len(tg)} clips)")
        print(f"{'method':14s} {'L1 all':>8s} {'L2 all':>9s} {'L1 lip':>8s} {'L2 lip':>9s} {'jaw r':>6s} {'lip r':>6s}")
        for k in ("mean_pose", "energy_ridge", "student", "student_ema"):
            m = res[k]
            print(f"{k:14s} {m['l1_all']:8.4f} {m['l2_all']:9.5f} {m['l1_lip']:8.4f} {m['l2_lip']:9.5f} "
                  f"{m['jawOpen_corr']:6.3f} {m['lip_corr']:6.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
