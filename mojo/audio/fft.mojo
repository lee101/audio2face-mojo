# Real-input FFT behind a deliberately small interface.
#
#   var fft = RealFFT(512)
#   fft.power(frame_ptr, out_ptr)   # |rfft(frame)|^2, N/2+1 bins
#
# Implementation: an iterative radix-2 complex FFT of size N/2 on split
# real/imag arrays, plus the standard "two-for-one" post-processing that turns
# it into an N-point real FFT. Anything with the same `power` signature (for
# example a kissfft port produced by a C-to-Mojo translator) can replace it.
from std.math import cos, sin, pi
from std.memory.alloc import unsafe_alloc

comptime FPtr = Pointer[Float32, MutUntrackedOrigin]
comptime DPtr = Pointer[Float64, MutUntrackedOrigin]


struct RealFFT(Movable):
    var n: Int  # real FFT size (power of two)
    var m: Int  # complex FFT size = n / 2
    var log2m: Int
    var cos_m: DPtr  # twiddles for the size-m complex FFT
    var sin_m: DPtr
    var cos_n: DPtr  # twiddles for the real post-processing
    var sin_n: DPtr
    var rev: Pointer[Int, MutUntrackedOrigin]
    var re: DPtr
    var im: DPtr

    def __init__(out self, n: Int):
        self.n = n
        self.m = n // 2
        var l = 0
        while (1 << l) < self.m:
            l += 1
        self.log2m = l
        self.cos_m = unsafe_alloc[Float64](self.m)
        self.sin_m = unsafe_alloc[Float64](self.m)
        self.cos_n = unsafe_alloc[Float64](self.m + 1)
        self.sin_n = unsafe_alloc[Float64](self.m + 1)
        self.rev = unsafe_alloc[Int](self.m)
        self.re = unsafe_alloc[Float64](self.m)
        self.im = unsafe_alloc[Float64](self.m)
        for k in range(self.m):
            var a = -2.0 * pi * Float64(k) / Float64(self.m)
            self.cos_m[unsafe_offset=k] = cos(a)
            self.sin_m[unsafe_offset=k] = sin(a)
        for k in range(self.m + 1):
            var a = -2.0 * pi * Float64(k) / Float64(n)
            self.cos_n[unsafe_offset=k] = cos(a)
            self.sin_n[unsafe_offset=k] = sin(a)
        for i in range(self.m):
            var r = 0
            var x = i
            for _ in range(l):
                r = (r << 1) | (x & 1)
                x >>= 1
            self.rev[unsafe_offset=i] = r

    def __deinit__(deinit self):
        self.cos_m.unsafe_free()
        self.sin_m.unsafe_free()
        self.cos_n.unsafe_free()
        self.sin_n.unsafe_free()
        self.rev.unsafe_free()
        self.re.unsafe_free()
        self.im.unsafe_free()

    def _complex_fft(self):
        """In-place radix-2 DIT FFT of (re, im), size m."""
        var m = self.m
        for i in range(m):
            var j = self.rev[unsafe_offset=i]
            if j > i:
                var tr = self.re[unsafe_offset=i]
                var ti = self.im[unsafe_offset=i]
                self.re[unsafe_offset=i] = self.re[unsafe_offset=j]
                self.im[unsafe_offset=i] = self.im[unsafe_offset=j]
                self.re[unsafe_offset=j] = tr
                self.im[unsafe_offset=j] = ti
        var size = 2
        while size <= m:
            var half = size // 2
            var step = m // size
            var start = 0
            while start < m:
                for k in range(half):
                    var wr = self.cos_m[unsafe_offset=k * step]
                    var wi = self.sin_m[unsafe_offset=k * step]
                    var a = start + k
                    var b = a + half
                    var br = self.re[unsafe_offset=b]
                    var bi = self.im[unsafe_offset=b]
                    var tr = br * wr - bi * wi
                    var ti = br * wi + bi * wr
                    var ar = self.re[unsafe_offset=a]
                    var ai = self.im[unsafe_offset=a]
                    self.re[unsafe_offset=b] = ar - tr
                    self.im[unsafe_offset=b] = ai - ti
                    self.re[unsafe_offset=a] = ar + tr
                    self.im[unsafe_offset=a] = ai + ti
                start += size
            size *= 2

    def power(self, x: FPtr, dst: FPtr):
        """out[k] = |X[k]|^2 for k in 0..n/2, X = rfft(x[0:n])."""
        var m = self.m
        # pack even/odd samples as one complex sequence z[j] = x[2j] + i x[2j+1]
        for j in range(m):
            self.re[unsafe_offset=j] = Float64(x[unsafe_offset=2 * j])
            self.im[unsafe_offset=j] = Float64(x[unsafe_offset=2 * j + 1])
        self._complex_fft()
        for k in range(m + 1):
            var k1 = k % m
            var k2 = (m - k) % m
            var zr = self.re[unsafe_offset=k1]
            var zi = self.im[unsafe_offset=k1]
            var cr = self.re[unsafe_offset=k2]
            var ci = -self.im[unsafe_offset=k2]
            # E = (Z[k] + conj Z[m-k]) / 2 ; O = (Z[k] - conj Z[m-k]) / (2i)
            var er = 0.5 * (zr + cr)
            var ei = 0.5 * (zi + ci)
            var or_ = 0.5 * (zi - ci)
            var oi = -0.5 * (zr - cr)
            var wr = self.cos_n[unsafe_offset=k]
            var wi = self.sin_n[unsafe_offset=k]
            var xr = er + (or_ * wr - oi * wi)
            var xi = ei + (or_ * wi + oi * wr)
            dst[unsafe_offset=k] = Float32(xr * xr + xi * xi)
