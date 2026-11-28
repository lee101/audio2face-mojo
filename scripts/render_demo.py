"""Render blendshape output as (a) a 2-D cartoon face animation and (b) curves.

    python scripts/render_demo.py out.csv --wav input.wav --gif docs/demo.gif \
        [--mp4 demo.mp4] [--curves docs/curves.png] [--teacher-clip CLIP_ID]

The face is deliberately simple: jawOpen / mouthLowerDown / mouthUpperUp open
the mouth, mouthSmile / mouthStretch widen it, mouthFunnel / mouthPucker
narrow and round it, mouthPress / mouthClose / mouthRollLower thin the lips,
brows follow browInnerUp / browOuterUp / browDown and the eyes follow
eyeWide / eyeSquint / eyeBlink.
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a2f.blendshapes import ARKIT52  # noqa: E402

W = H = 256


def load_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        rows = np.array([[float(v) for v in row] for row in r], dtype=np.float32)
    names = header[1:]
    return rows[:, 0], {n: rows[:, i + 1] for i, n in enumerate(names)}


def g(bs, name, t):
    return float(np.clip(bs[name][t], 0.0, 1.0)) if name in bs else 0.0


def draw_face(bs, t):
    im = Image.new("RGB", (W, H), (236, 240, 245))
    d = ImageDraw.Draw(im)
    cx, cy = W // 2, H // 2 + 6
    d.ellipse([cx - 92, cy - 112, cx + 92, cy + 108], fill=(250, 214, 180), outline=(120, 90, 70), width=3)
    # eyes
    for side, sx in (("Left", -1), ("Right", 1)):
        ex, ey = cx + sx * 38, cy - 30
        wide = g(bs, f"eyeWide{side}", t)
        squint = g(bs, f"eyeSquint{side}", t)
        blink = g(bs, f"eyeBlink{side}", t)
        h = 11 * (1 + 0.6 * wide - 0.5 * squint) * (1 - 0.95 * blink)
        d.ellipse([ex - 15, ey - h, ex + 15, ey + h], fill="white", outline=(60, 60, 60), width=2)
        if h > 3:
            d.ellipse([ex - 6, ey - min(6, h), ex + 6, ey + min(6, h)], fill=(50, 70, 110))
        # brows
        inner = g(bs, "browInnerUp", t)
        outer = g(bs, f"browOuterUp{side}", t)
        down = g(bs, f"browDown{side}", t)
        by = ey - 22 - 30 * inner + 14 * down  # inner end (towards the nose)
        bo = ey - 22 - 30 * outer + 8 * down  # outer end
        d.line([(ex - sx * 16, by), (ex + sx * 18, bo)], fill=(90, 60, 40), width=5)
    # nose
    sneer = 0.5 * (g(bs, "noseSneerLeft", t) + g(bs, "noseSneerRight", t))
    d.line([(cx, cy - 18), (cx - 8, cy + 14 - 3 * sneer), (cx + 6, cy + 16 - 3 * sneer)], fill=(150, 100, 80), width=3)
    # mouth
    jaw = g(bs, "jawOpen", t)
    lower = 0.5 * (g(bs, "mouthLowerDownLeft", t) + g(bs, "mouthLowerDownRight", t))
    upper = 0.5 * (g(bs, "mouthUpperUpLeft", t) + g(bs, "mouthUpperUpRight", t))
    smile = 0.5 * (g(bs, "mouthSmileLeft", t) + g(bs, "mouthSmileRight", t))
    stretch = 0.5 * (g(bs, "mouthStretchLeft", t) + g(bs, "mouthStretchRight", t))
    funnel = g(bs, "mouthFunnel", t)
    pucker = g(bs, "mouthPucker", t)
    press = 0.5 * (g(bs, "mouthPressLeft", t) + g(bs, "mouthPressRight", t))
    close = g(bs, "mouthClose", t)
    my = cy + 50
    # gains are calibrated for Audio2Face-3D (James) output, whose weights are
    # small (jawOpen rarely exceeds ~0.3)
    half_w = 30 * (1 + 1.5 * smile + 0.8 * stretch - 2.2 * pucker - 1.5 * funnel)
    open_lo = 3 + 120 * jaw + 25 * lower - 20 * close
    open_hi = 1 + 35 * upper + 25 * funnel
    lip = max(2, 6 - 10 * press)
    corner_lift = 40 * smile
    top = [(cx - half_w, my - corner_lift), (cx, my - open_hi), (cx + half_w, my - corner_lift)]
    bot = [(cx + half_w, my - corner_lift), (cx, my + open_lo), (cx - half_w, my - corner_lift)]
    pts = _curve(top) + _curve(bot)
    d.polygon(pts, fill=(120, 30, 40), outline=(160, 60, 60))
    d.line(_curve(top), fill=(190, 80, 90), width=int(lip))
    d.line(_curve(bot), fill=(190, 80, 90), width=int(lip))
    return im


def _curve(p, n=16):
    (x0, y0), (x1, y1), (x2, y2) = p
    out = []
    for i in range(n + 1):
        s = i / n
        out.append(((1 - s) ** 2 * x0 + 2 * (1 - s) * s * x1 + s ** 2 * x2,
                    (1 - s) ** 2 * y0 + 2 * (1 - s) * s * y1 + s ** 2 * y2))
    return out


def plot_curves(times, bs, path, teacher=None, names=("jawOpen", "mouthFunnel", "mouthSmileLeft", "mouthPucker")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(names), 1, figsize=(8, 1.8 * len(names)), sharex=True)
    for ax, n in zip(axes, names):
        ax.plot(times, bs[n], label="student (Mojo)", color="#2563eb", lw=1.6)
        if teacher is not None:
            tt = np.arange(len(teacher)) / 30.0
            ax.plot(tt, teacher[:, ARKIT52.index(n)], label="Audio2Face-3D teacher", color="#9ca3af", lw=1.4, ls="--")
        ax.set_ylabel(n, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--wav", default=None)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--mp4", default=None)
    ap.add_argument("--curves", default=None)
    ap.add_argument("--teacher-clip", default=None, help="CREMA-D clip id to overlay teacher curves")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    times, bs = load_csv(args.csv)
    src_fps = 1.0 / (times[1] - times[0]) if len(times) > 1 else 50.0
    step = max(1, int(round(src_fps / args.fps)))
    frames = [draw_face(bs, t) for t in range(0, len(times), step)]
    if args.gif:
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=int(1000 * step / src_fps), loop=0)
        print("wrote", args.gif)
    if args.mp4:
        if not shutil.which("ffmpeg"):
            print("ffmpeg not found; skipping mp4")
        else:
            tmp = Path(args.mp4).with_suffix(".frames")
            tmp.mkdir(exist_ok=True)
            for i, f in enumerate(frames):
                f.save(tmp / f"{i:05d}.png")
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(src_fps / step), "-i", str(tmp / "%05d.png")]
            if args.wav:
                cmd += ["-i", args.wav, "-shortest"]
            cmd += ["-pix_fmt", "yuv420p", args.mp4]
            subprocess.run(cmd, check=True)
            shutil.rmtree(tmp)
            print("wrote", args.mp4)
    if args.curves:
        teacher = None
        if args.teacher_clip:
            import pyarrow.parquet as pq

            for split in ("train", "validation", "test"):
                t = pq.read_table(ROOT / f"data/teacher/{split}.parquet", columns=["clip_id", "nim_bs"]).to_pylist()
                for r in t:
                    if r["clip_id"] == args.teacher_clip:
                        teacher = np.asarray(r["nim_bs"], dtype=np.float32)
                if teacher is not None:
                    break
        plot_curves(times, bs, args.curves, teacher)
        print("wrote", args.curves)


if __name__ == "__main__":
    main()
