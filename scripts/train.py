"""Train the tiny audio2face student on Audio2Face-3D teacher labels."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.blendshapes import LIP_CHANNELS  # noqa: E402
from a2f.data import gather, load_archive, split_indices  # noqa: E402
from a2f.metrics import evaluate  # noqa: E402
from a2f.model import A2FNet, n_params, out_frames  # noqa: E402

PAD_LOGMEL = math.log(1e-6)


def make_batch(clips, idx, crop, rng):
    mels, labs = [], []
    for i in idx:
        m, l = clips.mel[i], clips.lab[i]
        if len(m) > crop:
            s = rng.integers(0, len(m) - crop + 1)
            s -= s % 2  # keep the 50 fps output grid aligned with the 100 fps labels
            m, l = m[s:s + crop], l[s:s + crop]
        mels.append(m)
        labs.append(l)
    T = max(len(m) for m in mels)
    T += T % 2 == 0  # odd length -> exact 2x decimation
    To = out_frames(T)
    mel = np.full((len(idx), T, mels[0].shape[1]), PAD_LOGMEL, np.float32)
    lab = np.zeros((len(idx), To, labs[0].shape[1]), np.float32)
    mask = np.zeros((len(idx), To), np.float32)
    for b, (m, l) in enumerate(zip(mels, labs)):
        mel[b, :len(m)] = m
        lo = l[::2]
        lab[b, :len(lo)] = lo
        mask[b, :len(lo)] = 1
    return torch.from_numpy(mel).transpose(1, 2), torch.from_numpy(lab), torch.from_numpy(mask)


def loss_fn(pred, lab, mask, w):
    m = mask[..., None]
    l1 = (torch.abs(pred - lab) * w * m).sum() / (m.sum() * lab.shape[-1])
    dm = (mask[:, 1:] * mask[:, :-1])[..., None]
    vp = pred[:, 1:] - pred[:, :-1]
    vl = lab[:, 1:] - lab[:, :-1]
    vel = (torch.abs(vp - vl) * w * dm).sum() / (dm.sum() * lab.shape[-1])
    return l1 + 2.0 * vel, l1.detach(), vel.detach()


@torch.no_grad()
def predict(model, clips, device, batch=64):
    """Batched inference (clips sorted by length, padded at the end; the
    network is causal after an 8-frame look-ahead, so end padding only
    touches frames that are cropped away)."""
    model.eval()
    order = np.argsort([len(m) for m in clips.mel])
    preds = [None] * len(clips.mel)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        T = max(len(clips.mel[i]) for i in idx)
        x = np.full((len(idx), T, clips.mel[0].shape[1]), PAD_LOGMEL, np.float32)
        for b, i in enumerate(idx):
            x[b, :len(clips.mel[i])] = clips.mel[i]
        p = model(torch.from_numpy(x).transpose(1, 2).to(device)).cpu().numpy()
        for b, i in enumerate(idx):
            preds[i] = p[b, :out_frames(len(clips.mel[i]))]
    targs = [l[::2][: len(p)] for l, p in zip(clips.lab, preds)]
    return [p[: len(t)] for p, t in zip(preds, targs)], targs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=301)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=str(ROOT / "runs/a2f"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max_minutes", type=float, default=55)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--val_clips", type=int, default=250)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:  # store a repo-relative path in checkpoints
        args.out = str(out.resolve().relative_to(ROOT))
    except ValueError:
        pass
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    if args.threads:
        torch.set_num_threads(args.threads)

    z = load_archive()
    sp = split_indices(z)
    print({k: len(v) for k, v in sp.items()}, flush=True)
    train = gather(z, sp["train"])
    val = gather(z, sp["val"][:: max(1, len(sp["val"]) // args.val_clips)])
    allm = np.concatenate(train.mel)
    model = A2FNet(channels=args.channels, hidden=args.hidden)
    model.mel_mean.copy_(torch.from_numpy(allm.mean(0)).view(1, -1, 1))
    model.mel_std.copy_(torch.from_numpy(allm.std(0) + 1e-3).view(1, -1, 1))
    del allm
    print("params", n_params(model), "device", args.device, "threads", torch.get_num_threads(), flush=True)
    dev = torch.device(args.device)
    model.to(dev)
    w = torch.ones(52)
    w[LIP_CHANNELS] = 2.0
    w = w.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train.mel) / args.batch)
    total_steps = args.epochs * steps_per_epoch

    def progress(step):
        # schedule progress = max(step fraction, wall-clock fraction of the budget),
        # so the warmup+cosine schedule always completes within --max_minutes even
        # when the machine is heavily loaded.
        return min(1.0, max(step / total_steps, (time.time() - t0) / 60 / args.max_minutes))

    def lr_at(p):
        return args.lr * (p / 0.05 if p < 0.05 else 0.5 * (1 + math.cos(math.pi * (p - 0.05) / 0.95)))
    best, hist = None, []
    t0 = time.time()
    gstep = 0
    done = False
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(train.mel))
        tl = tv = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            mel, lab, mask = make_batch(train, idx, args.crop, rng)
            mel, lab, mask = mel.to(dev), lab.to(dev), mask.to(dev)
            # light augmentation: random gain (shifts log-mel) + feature noise
            mel = mel + torch.empty(mel.shape[0], 1, 1, device=dev).uniform_(-1.5, 1.5)
            pred = model(mel)
            loss, l1, vel = loss_fn(pred, lab, mask, w)
            p = progress(gstep)
            for gr in opt.param_groups:
                gr["lr"] = lr_at(p)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            gstep += 1
            if p >= 1.0:
                done = True
            tl += l1.item()
            tv += vel.item()
            if s % 20 == 0:
                print(f"  ep {ep} step {s}/{steps_per_epoch} l1 {l1.item():.4f} lr {lr_at(p):.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if done:
                break
        p, t = predict(model, val, dev)
        m = evaluate(p, t)
        rec = {"epoch": ep, "steps": gstep, "train_l1": tl / max(1, s + 1), "train_vel": tv / max(1, s + 1),
               "val_l1_all": m["l1_all"], "val_l1_lip": m["l1_lip"], "val_jaw_corr": m["jawOpen_corr"],
               "val_lip_corr": m["lip_corr"], "minutes": (time.time() - t0) / 60}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, out / "last.pt")
        if best is None or m["l1_lip"] < best:
            best = m["l1_lip"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, out / "best.pt")
        if done:
            print("schedule complete (step or time budget)")
            break
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val l1_lip {best:.4f}")


if __name__ == "__main__":
    main()
