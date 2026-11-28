# Convolutions lowered to im2col + GEMM (the GEMM micro-kernel is SIMD-tiled).
from std.memory import unsafe_memset_zero
from tensor import Tensor, FPtr, shp
from ops.linear import BIAS_NONE, BIAS_COL, BIAS_ROW, _mm_tile, _mm_scalar, _mm_rows, gemm_into_t, gemm_into

# @op conv1d
def conv1d(
    x: Tensor,
    w: Tensor,
    b: Tensor,
    has_bias: Bool,
    stride: Int,
    padding: Int,
    dilation: Int,
    groups: Int,
) -> Tensor:
    """x [N, Cin, L], w [Cout, Cin/groups, K] -> [N, Cout, Lout]."""
    var N = x.shape[0]
    var Cin = x.shape[1]
    var L = x.shape[2]
    var Cout = w.shape[0]
    var Kw = w.shape[2]
    var cig = Cin // groups
    var cog = Cout // groups
    var Lout = (L + 2 * padding - dilation * (Kw - 1) - 1) // stride + 1
    var y = Tensor(shp(N, Cout, Lout))
    var rows = cig * Kw
    var cols = Tensor(shp(rows, Lout))
    for n in range(N):
        for g in range(groups):
            # im2col for this group: cols[ci*K + k, t] = x[n, g*cig+ci, t*s + k*d - p]
            for ci in range(cig):
                var xrow = x.data.unsafe_offset((n * Cin + g * cig + ci) * L)
                for k in range(Kw):
                    var crow = cols.data.unsafe_offset((ci * Kw + k) * Lout)
                    var off = k * dilation - padding
                    if stride == 1:
                        var t0 = 0
                        var t1 = Lout
                        if off < 0:
                            t0 = min(-off, Lout)
                        if off + Lout > L:
                            t1 = max(L - off, t0)
                        for t in range(t0):
                            crow[unsafe_offset=t] = 0
                        for t in range(t0, t1):
                            crow[unsafe_offset=t] = xrow[unsafe_offset=t + off]
                        for t in range(t1, Lout):
                            crow[unsafe_offset=t] = 0
                    else:
                        for t in range(Lout):
                            var src = t * stride + off
                            if src >= 0 and src < L:
                                crow[unsafe_offset=t] = xrow[unsafe_offset=src]
                            else:
                                crow[unsafe_offset=t] = 0
            var wg = w.data.unsafe_offset(g * cog * rows)
            var yg = y.data.unsafe_offset((n * Cout + g * cog) * Lout)
            if has_bias:
                gemm_into(
                    wg, rows, cols.data, Lout, yg, Lout, cog, Lout, rows,
                    b.data.unsafe_offset(g * cog), BIAS_ROW,
                )
            else:
                gemm_into(
                    wg, rows, cols.data, Lout, yg, Lout, cog, Lout, rows,
                    yg, BIAS_NONE,
                )
    _ = cols^
    return y^


