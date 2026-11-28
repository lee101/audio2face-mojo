# Log-mel features, bit-for-bit the same recipe as a2f/features.py:
# 16 kHz, hop 160, periodic Hann(400) zero-padded to a 512-point rFFT,
# power spectrum, 64 HTK-mel triangles (20-8000 Hz), log(mel + 1e-6).
from std.math import cos, log, log10, pi
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memset_zero
from audio.fft import FPtr
from audio.fft_select import SelectedFFT

comptime SR = 16000
comptime HOP = 160
comptime WIN = 400
comptime NFFT = 512
comptime NMELS = 64
comptime NBINS = NFFT // 2 + 1
comptime FMIN = 20.0
comptime FMAX = 8000.0
comptime LOG_EPS: Float32 = 1e-6


def _hz_to_mel(f: Float64) -> Float64:
    return 2595.0 * log10(1.0 + f / 700.0)


def _mel_to_hz(m: Float64) -> Float64:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def num_frames(n_samples: Int) -> Int:
    return n_samples // HOP + 1


struct LogMel(Movable):
    var fft: SelectedFFT
    var window: FPtr  # [WIN]
    var fb: FPtr  # dense [NMELS, NBINS] filterbank (row per mel band)
    var lo: List[Int]  # first non-zero bin per band
    var hi: List[Int]  # one past the last non-zero bin
    var frame: FPtr  # scratch [NFFT]
    var power: FPtr  # scratch [NBINS]

    def __init__(out self):
        self.fft = SelectedFFT(NFFT)
        self.window = unsafe_alloc[Float32](WIN)
        self.fb = unsafe_alloc[Float32](NMELS * NBINS)
        self.frame = unsafe_alloc[Float32](NFFT)
        self.power = unsafe_alloc[Float32](NBINS)
        self.lo = List[Int]()
        self.hi = List[Int]()
        for k in range(WIN):
            self.window[unsafe_offset=k] = Float32(0.5 - 0.5 * cos(2.0 * pi * Float64(k) / Float64(WIN)))
        var mlo = _hz_to_mel(FMIN)
        var mhi = _hz_to_mel(FMAX)
        var pts = List[Float64]()
        for i in range(NMELS + 2):
            pts.append(_mel_to_hz(mlo + (mhi - mlo) * Float64(i) / Float64(NMELS + 1)))
        for m in range(NMELS):
            var first = NBINS
            var last = 0
            for b in range(NBINS):
                var f = Float64(b) * Float64(SR) / Float64(NFFT)
                var up = (f - pts[m]) / (pts[m + 1] - pts[m])
                var down = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1])
                var w = max(0.0, min(up, down))
                self.fb[unsafe_offset=m * NBINS + b] = Float32(w)
                if w > 0:
                    first = min(first, b)
                    last = max(last, b + 1)
            self.lo.append(first)
            self.hi.append(max(last, first))

    def __deinit__(deinit self):
        self.window.unsafe_free()
        self.fb.unsafe_free()
        self.frame.unsafe_free()
        self.power.unsafe_free()

    def frame_into(self, audio: FPtr, n: Int, t: Int, dst: FPtr):
        """Log-mel of frame t (centred on sample t*HOP) into out[0:NMELS]."""
        unsafe_memset_zero(self.frame, NFFT)
        var start = t * HOP - WIN // 2
        for k in range(WIN):
            var s = start + k
            if s >= 0 and s < n:
                self.frame[unsafe_offset=k] = audio[unsafe_offset=s] * self.window[unsafe_offset=k]
        self.fft.power(self.frame, self.power)
        for m in range(NMELS):
            var acc: Float32 = 0
            var row = self.fb.unsafe_offset(m * NBINS)
            for b in range(self.lo[m], self.hi[m]):
                acc += self.power[unsafe_offset=b] * row[unsafe_offset=b]
            dst[unsafe_offset=m] = log(acc + LOG_EPS)

    def compute_ncl(self, audio: FPtr, n: Int, dst: FPtr):
        """All frames, written channel-major: out[m * T + t] (layout [1, NMELS, T])."""
        var T = num_frames(n)
        var tmp = unsafe_alloc[Float32](NMELS)
        for t in range(T):
            self.frame_into(audio, n, t, tmp)
            for m in range(NMELS):
                dst[unsafe_offset=m * T + t] = tmp[unsafe_offset=m]
        tmp.unsafe_free()
