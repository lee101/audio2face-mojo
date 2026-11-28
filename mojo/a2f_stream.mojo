# Streaming audio2face: simulated real-time processing in 20*CHUNK ms steps.
#
#   a2f_stream input.wav [--weights mojo/net_stream/weights.bin] [--out out.csv]
#       [--dump out.bin]
#
# Audio "arrives" progressively: each log-mel frame is computed once, as soon
# as the samples it needs exist, and each step runs the exported StreamStep on
# a window of 2*CHUNK + 2*CONTEXT feature frames with the GRU state carried
# over. The output is identical to the offline network (see tests).
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import unsafe_memcpy
from tensor import Tensor, shp
from tensor_io import write_tensors
from model import Model
from stream_config import CHUNK, CONTEXT, HIDDEN
from audio.wav import Wav
from audio.mel import LogMel, NMELS, SR, HOP, WIN, num_frames
from a2f_io import resample_linear, write_csv, write_json

comptime W = 2 * CHUNK + 2 * CONTEXT
comptime NOUT = 52


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: a2f_stream input.wav [--weights mojo/net_stream/weights.bin] [--out out.csv] [--dump out.bin]")
        return
    var weights = String("mojo/net_stream/weights.bin")
    var out_path = String("")
    var dump = String("")
    var i = 2
    while i < len(args):
        var a = String(args[i])
        if a == "--weights":
            weights = String(args[i + 1])
        elif a == "--out":
            out_path = String(args[i + 1])
        elif a == "--dump":
            dump = String(args[i + 1])
        i += 2
    var model = Model(weights)
    var mel = LogMel()
    var wav = Wav(String(args[1]))
    var audio = resample_linear(wav)
    var n = audio.numel
    var T = num_frames(n)
    var To = (T - 1) // 2 + 1
    var feats = Tensor(shp(T, NMELS))  # frame-major cache of computed frames
    var done = 0
    var y = Tensor(shp(1, To, NOUT))
    var h = Tensor.zeros(shp(1, 1, HIDDEN))
    var win = Tensor(shp(1, NMELS, W))
    var valid = Tensor(shp(1, 1, W))
    var lat = List[Float64]()
    var j0 = 0
    var t_all0 = perf_counter_ns()
    while j0 < To:
        var c0 = perf_counter_ns()
        var hi = min(2 * j0 + 2 * CHUNK + CONTEXT, T)
        while done < hi:  # new feature frames that became available
            mel.frame_into(audio.data, n, done, feats.data.unsafe_offset(done * NMELS))
            done += 1
        for k in range(W):
            var f = 2 * j0 - CONTEXT + k
            var ok = f >= 0 and f < T
            valid.set(k, Float32(1.0) if ok else Float32(0.0))
            for m in range(NMELS):
                win.data[unsafe_offset=m * W + k] = feats.data[unsafe_offset=f * NMELS + m] if ok else Float32(0.0)
        var outs = model.forward(win, valid, h)
        h = outs.pop(1)
        var yc = outs.pop(0)
        var take = min(CHUNK, To - j0)
        unsafe_memcpy(dest=y.data.unsafe_offset(j0 * NOUT), src=yc.data, count=take * NOUT)
        _ = yc^  # keep the chunk alive until the raw-pointer copy has run
        var c1 = perf_counter_ns()
        lat.append(Float64(c1 - c0) / 1e6)
        j0 += CHUNK
    var total_ms = Float64(perf_counter_ns() - t_all0) / 1e6
    var dur = Float64(n) / Float64(SR)
    var sorted_lat = lat.copy()
    sort(sorted_lat)
    var mean: Float64 = 0
    for v in lat:
        mean += v
    mean /= Float64(len(lat))
    var p99 = sorted_lat[min(len(sorted_lat) - 1, Int(Float64(len(sorted_lat)) * 0.99))]
    var chunk_ms = Float64(CHUNK) * 20.0
    print("audio_s", dur, "frames", To, "chunk_ms", chunk_ms, "steps", len(lat))
    print("step_ms mean", mean, "median", sorted_lat[len(sorted_lat) // 2], "p99", p99, "max", sorted_lat[len(sorted_lat) - 1])
    print("rtf", total_ms / 1000.0 / dur, "x_realtime", dur * 1000.0 / total_ms)
    # first frame of a chunk waits for the rest of the chunk + CONTEXT frames + half a window
    var algo = (chunk_ms - 20.0) + Float64(CONTEXT) * 10.0 + Float64(WIN // 2) / Float64(SR) * 1000.0
    print("algorithmic_latency_ms", algo, "worst_case_latency_ms", algo + sorted_lat[len(sorted_lat) - 1])
    if dump != "":
        var d = List[Tensor]()
        d.append(y.copy())
        write_tensors(dump, d)
    if out_path != "":
        if out_path.endswith(".json"):
            write_json(out_path, y)
        else:
            write_csv(out_path, y)
        print("wrote", out_path)
