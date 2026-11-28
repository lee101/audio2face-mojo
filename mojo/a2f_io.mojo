# Shared helpers for the audio2face-mojo CLIs: resampling, mel, smoothing, CSV/JSON output.
from tensor import Tensor, shp
from audio.wav import Wav
from audio.mel import LogMel, NMELS, SR, num_frames
from blendshapes import arkit_names

comptime OUT_FPS = 50.0


def resample_linear(w: Wav) -> Tensor:
    """Mono audio as a 1-D tensor at 16 kHz (linear interpolation if needed)."""
    if w.sample_rate == SR:
        var same = Tensor(shp(w.n))
        for i in range(w.n):
            same.set(i, w.samples[unsafe_offset=i])
        return same^
    var n_out = Int(Float64(w.n) * Float64(SR) / Float64(w.sample_rate))
    var ratio = Float64(w.sample_rate) / Float64(SR)
    var out = Tensor(shp(n_out))
    for i in range(n_out):
        var pos = Float64(i) * ratio
        var j = Int(pos)
        var f = Float32(pos - Float64(j))
        var a = w.samples[unsafe_offset=min(j, w.n - 1)]
        var b = w.samples[unsafe_offset=min(j + 1, w.n - 1)]
        out.set(i, a + (b - a) * f)
    return out^


def compute_mel(mel: LogMel, audio: Tensor) -> Tensor:
    var n = audio.numel
    var T = num_frames(n)
    var x = Tensor(shp(1, NMELS, T))
    mel.compute_ncl(audio.data, n, x.data)
    return x^


def smooth_inplace(mut y: Tensor, a: Float32):
    if a <= 0:
        return
    var T = y.shape[1]
    var C = y.shape[2]
    for t in range(1, T):
        for c in range(C):
            var prev = y.data[unsafe_offset=(t - 1) * C + c]
            var cur = y.data[unsafe_offset=t * C + c]
            y.data[unsafe_offset=t * C + c] = a * prev + (1 - a) * cur


def write_csv(path: String, y: Tensor) raises:
    var names = arkit_names()
    var s = String("time_s")
    for n in names:
        s += "," + n
    s += "\n"
    var T = y.shape[1]
    var C = y.shape[2]
    for t in range(T):
        s += String(Float64(t) / OUT_FPS)
        for c in range(C):
            s += "," + String(y.data[unsafe_offset=t * C + c])
        s += "\n"
    var f = open(path, "w")
    f.write_string(s)
    f.close()


def write_json(path: String, y: Tensor) raises:
    var names = arkit_names()
    var s = String('{"fps": 50, "names": [')
    for i in range(len(names)):
        s += ('"' if i == 0 else ', "') + names[i] + '"'
    s += '], "frames": ['
    var T = y.shape[1]
    var C = y.shape[2]
    for t in range(T):
        s += "[" if t == 0 else ", ["
        for c in range(C):
            if c > 0:
                s += ", "
            s += String(y.data[unsafe_offset=t * C + c])
        s += "]"
    s += "]}\n"
    var f = open(path, "w")
    f.write_string(s)
    f.close()
