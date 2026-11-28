# audio2face-mojo CLI: wav -> log-mel (Mojo) -> exported net (mojo-torch) -> ARKit-52.
#
#   a2f input.wav [--out out.csv|out.json] [--weights net/weights.bin]
#       [--smooth A] [--bench N] [--dump out.bin]
#
# Output frames are at 50 fps. --smooth A applies an exponential moving
# average y[t] = A*y[t-1] + (1-A)*x[t] (A=0 disables). --dump writes the raw
# network output [1, T, 52] as an MTW1 tensor (used by the parity tests).
from std.sys import argv
from std.time import perf_counter_ns
from tensor import Tensor, shp
from tensor_io import write_tensors
from model import Model
from audio.wav import Wav
from audio.mel import LogMel, NMELS, SR, num_frames
from a2f_io import resample_linear, compute_mel, smooth_inplace, write_csv, write_json, OUT_FPS

comptime LOOKAHEAD_MS = 92.5  # 8 feature frames (80 ms) + half analysis window


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: a2f input.wav [--out out.csv|out.json] [--weights net/weights.bin] [--smooth A] [--bench N] [--dump out.bin]")
        return
    var wav_path = String(args[1])
    var out_path = String("")
    var weights = String("mojo/net/weights.bin")
    var dump = String("")
    var smooth: Float32 = 0
    var bench = 0
    var i = 2
    while i < len(args):
        var a = String(args[i])
        if a == "--out":
            out_path = String(args[i + 1])
        elif a == "--weights":
            weights = String(args[i + 1])
        elif a == "--smooth":
            smooth = Float32(atof(String(args[i + 1])))
        elif a == "--bench":
            bench = Int(String(args[i + 1]))
        elif a == "--dump":
            dump = String(args[i + 1])
        i += 2

    var t_load0 = perf_counter_ns()
    var model = Model(weights)
    var mel = LogMel()
    var wav = Wav(wav_path)
    var audio = resample_linear(wav)
    var t_load1 = perf_counter_ns()
    var dur = Float64(audio.numel) / Float64(SR)

    var t0 = perf_counter_ns()
    var x = compute_mel(mel, audio)
    var t1 = perf_counter_ns()
    var outs = model.forward(x)
    var t2 = perf_counter_ns()
    var y = outs.pop(0)
    if dump != "":
        var d = List[Tensor]()
        d.append(y.copy())
        write_tensors(dump, d)
    smooth_inplace(y, smooth)
    var frames = y.shape[1]

    var mel_ms = Float64(t1 - t0) / 1e6
    var net_ms = Float64(t2 - t1) / 1e6
    if bench > 0:
        var best_mel = mel_ms
        var best_net = net_ms
        for _ in range(bench):
            var b0 = perf_counter_ns()
            var xb = compute_mel(mel, audio)
            var b1 = perf_counter_ns()
            var ob = model.forward(xb)
            var b2 = perf_counter_ns()
            _ = len(ob)
            best_mel = min(best_mel, Float64(b1 - b0) / 1e6)
            best_net = min(best_net, Float64(b2 - b1) / 1e6)
        mel_ms = best_mel
        net_ms = best_net
    var total = mel_ms + net_ms
    print("audio_s", dur, "frames", frames, "fps", OUT_FPS)
    print("mel_ms", mel_ms, "net_ms", net_ms, "total_ms", total)
    print("rtf", total / 1000.0 / dur, "x_realtime", dur * 1000.0 / total)
    print("per_frame_us", total * 1000.0 / Float64(frames), "lookahead_ms", LOOKAHEAD_MS)
    print("load_ms", Float64(t_load1 - t_load0) / 1e6)
    if out_path != "":
        if out_path.endswith(".json"):
            write_json(out_path, y)
        else:
            write_csv(out_path, y)
        print("wrote", out_path)
