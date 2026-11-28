# Pointwise activations (SIMD + vectorize).
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from std.math import exp, tanh, erf, log, log1p
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op unary_map
comptime ACT_RELU = 0
comptime ACT_GELU = 1
comptime ACT_GELU_TANH = 2
comptime ACT_SILU = 3
comptime ACT_TANH = 4
comptime ACT_SIGMOID = 5
comptime ACT_ELU = 6
comptime ACT_SOFTPLUS = 7
comptime ACT_HARDSIGMOID = 8
comptime ACT_HARDSWISH = 9
comptime ACT_MISH = 10


@inline(.always)
def _act[OP: Int, w: Int](v: SIMD[F32, w], p: Float32) -> SIMD[F32, w]:
    comptime if OP == ACT_RELU:
        return max(v, SIMD[F32, w](0))
    elif OP == ACT_GELU:
        return 0.5 * v * (1.0 + erf(v * 0.7071067811865476))
    elif OP == ACT_GELU_TANH:
        return 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    elif OP == ACT_SILU:
        return v / (1.0 + exp(-v))
    elif OP == ACT_TANH:
        return tanh(v)
    elif OP == ACT_SIGMOID:
        return 1.0 / (1.0 + exp(-v))
    elif OP == ACT_ELU:
        return v.gt(0).select(v, SIMD[F32, w](p) * (exp(v) - 1.0))
    elif OP == ACT_SOFTPLUS:
        # PyTorch softplus with beta=1, threshold=20
        return v.gt(20).select(v, log1p(exp(v)))
    elif OP == ACT_HARDSIGMOID:
        return min(max(v / 6.0 + 0.5, SIMD[F32, w](0)), SIMD[F32, w](1))
    elif OP == ACT_HARDSWISH:
        return v * min(max(v + 3.0, SIMD[F32, w](0)), SIMD[F32, w](6)) / 6.0
    else:
        var sp = v.gt(20).select(v, log1p(exp(v)))
        return v * tanh(sp)


def unary_map[OP: Int](x: Tensor, p: Float32 = 0) -> Tensor:
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data
    var pp = p

    def body[width: Int](i: Int) {imm}:
        yp.unsafe_store(i, _act[OP, width](xp.unsafe_load[width=width](i), pp))

    vectorize[SW](x.numel, body)
    return y^


# @op gelu
def gelu(x: Tensor) -> Tensor:
    return unary_map[ACT_GELU](x)


def gelu_tanh(x: Tensor) -> Tensor:
    return unary_map[ACT_GELU_TANH](x)


