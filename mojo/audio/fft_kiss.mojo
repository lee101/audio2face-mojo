# The same `power` interface as audio/fft.mojo's RealFFT, backed by kissfft's real FFT
# (kiss_fftr) translated from C by c-to-mojo (github.com/lee101/c-to-mojo) with
# `-D kiss_fft_scalar=double`. Sources: mojo/third_party/kissfft (BSD-3, Mark Borgerding).
from crt import CPtr, heap_zeroed
from kissfft.kiss_fftr import kiss_fftr_alloc, kiss_fftr
from kissfft._types import kiss_fft_cpx, kiss_fftr_cfg
from audio.fft import FPtr


struct KissRealFFT(Movable):
    var n: Int
    var cfg: kiss_fftr_cfg
    var tin: CPtr[Float64]
    var fout: CPtr[kiss_fft_cpx]

    def __init__(out self, n: Int):
        self.n = n
        self.cfg = kiss_fftr_alloc(Int32(n), 0, CPtr[NoneType](), CPtr[UInt64]())
        self.tin = heap_zeroed[Float64](n)
        self.fout = heap_zeroed[kiss_fft_cpx](n // 2 + 1)

    def power(self, x: FPtr, dst: FPtr):
        """dst[k] = |X[k]|^2 for k in 0..n/2, X = rfft(x[0:n])."""
        for i in range(self.n):
            self.tin[i] = Float64(x[unsafe_offset=i])
        kiss_fftr(self.cfg, self.tin, self.fout)
        for k in range(self.n // 2 + 1):
            var c = self.fout[k]
            dst[unsafe_offset=k] = Float32(c.r * c.r + c.i * c.i)
