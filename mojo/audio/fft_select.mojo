# Picks the FFT behind LogMel at compile time:
#   default            audio/fft.mojo (hand-written radix-2, Float64)
#   -D A2F_KISSFFT     kissfft translated from C by c-to-mojo (mojo/third_party/kissfft)
from std.sys import is_defined
from audio.fft import RealFFT, FPtr
from audio.fft_kiss import KissRealFFT


struct SelectedFFT(Movable):
    var radix: RealFFT
    var kiss: KissRealFFT

    def __init__(out self, n: Int):
        self.radix = RealFFT(n)
        self.kiss = KissRealFFT(n)

    def power(self, x: FPtr, dst: FPtr):
        comptime if is_defined["A2F_KISSFFT"]():
            self.kiss.power(x, dst)
        else:
            self.radix.power(x, dst)
