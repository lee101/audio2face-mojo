# Minimal RIFF/WAVE reader: PCM 16-bit or IEEE float32, any channel count
# (averaged to mono). Returns samples as float32 in [-1, 1] plus the rate.
from std.memory.alloc import unsafe_alloc
from audio.fft import FPtr


struct Wav(Movable):
    var samples: FPtr
    var n: Int
    var sample_rate: Int

    def __init__(out self, path: String) raises:
        var f = open(path, "r")
        var b = f.read_bytes()
        f.close()
        if len(b) < 12 or b[0] != 82 or b[1] != 73 or b[2] != 70 or b[3] != 70:
            raise Error("not a RIFF file: " + path)
        var pos = 12
        var fmt_tag = 0
        var channels = 0
        var rate = 0
        var bits = 0
        var data_pos = -1
        var data_len = 0
        while pos + 8 <= len(b):
            var cid = String(chr(Int(b[pos]))) + chr(Int(b[pos + 1])) + chr(Int(b[pos + 2])) + chr(Int(b[pos + 3]))
            var clen = _u32(b, pos + 4)
            var body = pos + 8
            if cid == "fmt ":
                fmt_tag = _u16(b, body)
                channels = _u16(b, body + 2)
                rate = _u32(b, body + 4)
                bits = _u16(b, body + 14)
                if fmt_tag == 0xFFFE and clen >= 26:  # WAVE_FORMAT_EXTENSIBLE
                    fmt_tag = _u16(b, body + 24)
            elif cid == "data":
                data_pos = body
                data_len = min(clen, len(b) - body)
                break
            pos = body + clen + (clen & 1)
        if data_pos < 0 or channels == 0:
            raise Error("no fmt/data chunk in " + path)
        var bps = bits // 8
        var frames = data_len // (bps * channels)
        self.n = frames
        self.sample_rate = rate
        self.samples = unsafe_alloc[Float32](max(frames, 1))
        var src = b.unsafe_ptr().unsafe_offset(data_pos)
        for i in range(frames):
            var acc: Float32 = 0
            for c in range(channels):
                var o = (i * channels + c) * bps
                if fmt_tag == 1 and bits == 16:
                    var v = Int16(Int(src[unsafe_offset=o]) | (Int(src[unsafe_offset=o + 1]) << 8))
                    acc += Float32(v) / 32768.0
                elif fmt_tag == 3 and bits == 32:
                    acc += src.unsafe_offset(o).unsafe_bitcast[Float32]()[]
                else:
                    raise Error("unsupported WAV encoding (need PCM16 or float32)")
            self.samples[unsafe_offset=i] = acc / Float32(channels)

    def __deinit__(deinit self):
        self.samples.unsafe_free()

    def duration_s(self) -> Float64:
        return Float64(self.n) / Float64(self.sample_rate)


def _u16(b: List[UInt8], p: Int) -> Int:
    return Int(b[p]) | (Int(b[p + 1]) << 8)


def _u32(b: List[UInt8], p: Int) -> Int:
    return Int(b[p]) | (Int(b[p + 1]) << 8) | (Int(b[p + 2]) << 16) | (Int(b[p + 3]) << 24)
