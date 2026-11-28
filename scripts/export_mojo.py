"""Export the trained network with mojo-torch (dynamic time axis) and build the CLI."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mojo_torch  # noqa: E402
from a2f.model import CONTEXT, A2FNet, StreamStep  # noqa: E402


def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu")
    a = ck["args"]
    m = A2FNet(channels=a["channels"], hidden=a["hidden"])
    m.load_state_dict(ck["model"])
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "weights/a2f_student.pt"))
    ap.add_argument("--out", default=str(ROOT / "mojo/net"))
    ap.add_argument("--stream-out", default=str(ROOT / "mojo/net_stream"))
    ap.add_argument("--chunk", type=int, default=2, help="output frames (20 ms each) per streaming step")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    model = load_model(args.ckpt)
    T = torch.export.Dim("T", min=8, max=1_000_000)
    res = mojo_torch.export(model, (torch.randn(1, 64, 301),), args.out, name="a2f_net",
                            dynamic_shapes=({2: T},))
    print(json.dumps({k: res.manifest[k] for k in ("parameters", "op_blocks", "op_source_lines")}, indent=1))
    # streaming step: static shapes, K output frames per call
    K = args.chunk
    W = 2 * K + 2 * CONTEXT
    H = model.gru.hidden_size
    sres = mojo_torch.export(StreamStep(model).eval(),
                             (torch.randn(1, 64, W), torch.ones(1, 1, W), torch.zeros(1, 1, H)),
                             args.stream_out, name="a2f_stream_step")
    Path(args.stream_out, "stream_config.mojo").write_text(
        "# Written by scripts/export_mojo.py\n"
        f"comptime CHUNK = {K}  # output frames per streaming step (20 ms each)\n"
        f"comptime CONTEXT = {CONTEXT}  # feature frames of context on each side\n"
        f"comptime HIDDEN = {H}\n")
    print("stream step:", sres.manifest["op_blocks"])
    if not args.no_build:
        mojo = mojo_torch.find_mojo()
        (ROOT / "build").mkdir(exist_ok=True)
        for prog, net in (("a2f", args.out), ("mel_dump", args.out), ("a2f_stream", args.stream_out)):
            cmd = [mojo, "build", "-O3", "-I", str(ROOT / "mojo"), "-I", str(ROOT / "mojo" / "third_party"), "-I", net,
                   str(ROOT / "mojo" / f"{prog}.mojo"), "-o", str(ROOT / "build" / prog)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"build of {prog} failed:\n{r.stderr}")
            print("built", ROOT / "build" / prog)


if __name__ == "__main__":
    main()
