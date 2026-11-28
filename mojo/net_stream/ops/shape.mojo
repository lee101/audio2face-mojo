# Shape / data-movement ops. All outputs are contiguous.
from std.memory import unsafe_memcpy
from tensor import Tensor, FPtr, norm_dim, shp, contiguous_strides, infer_shape

# @op reshape
def reshape(x: Tensor, shape: List[Int]) -> Tensor:
    """Copying reshape (the exporter uses `x^.reshaped(...)` when x is dead)."""
    var y = Tensor(infer_shape(shape, x.numel))
    unsafe_memcpy(dest=y.data, src=x.data, count=x.numel)
    return y^


def clone(x: Tensor) -> Tensor:
    return x.copy()


# @op permute
def permute(x: Tensor, perm: List[Int]) -> Tensor:
    var r = x.rank()
    var oshape = List[Int]()
    var ist = List[Int]()  # input stride for each output dim
    for i in range(r):
        var p = norm_dim(perm[i], r)
        oshape.append(x.shape[p])
        ist.append(x.strides[p])
    var y = Tensor(oshape)
    if r == 0:
        y.set(0, x.get(0))
        return y^
    var inner = oshape[r - 1]
    var istr = ist[r - 1]
    var outer = y.numel // max(inner, 1)
    var idx = List[Int](length=r, fill=0)
    var src = 0
    for o in range(outer):
        var yp = y.data.unsafe_offset(o * inner)
        var xp = x.data.unsafe_offset(src)
        if istr == 1:
            unsafe_memcpy(dest=yp, src=xp, count=inner)
        else:
            for j in range(inner):
                yp[unsafe_offset=j] = xp[unsafe_offset=j * istr]
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            src += ist[k]
            if idx[k] < oshape[k]:
                break
            src -= ist[k] * oshape[k]
            idx[k] = 0
            k -= 1
    return y^


def transpose(x: Tensor, d0: Int, d1: Int) -> Tensor:
    var r = x.rank()
    var perm = List[Int]()
    for i in range(r):
        perm.append(i)
    var a = norm_dim(d0, r)
    var b = norm_dim(d1, r)
    perm[a] = b
    perm[b] = a
    return permute(x, perm)


# @op slice
def slice_dim(x: Tensor, dim: Int, start_in: Int, end_in: Int, step: Int) -> Tensor:
    """x[..., start:end:step, ...] along `dim` (Python slice semantics)."""
    var d = norm_dim(dim, x.rank())
    var n = x.shape[d]
    var start = start_in
    var end = end_in
    if start < 0:
        start += n
    if end < 0:
        end += n
    start = min(max(start, 0), n)
    end = min(max(end, start), n)
    var cnt = max(0, (end - start + step - 1) // step)
    var oshape = x.shape.copy()
    oshape[d] = cnt
    var inner = 1
    for i in range(d + 1, x.rank()):
        inner *= x.shape[i]
    var outer = x.numel // max(n * inner, 1)
    var y = Tensor(oshape)
    for o in range(outer):
        for k in range(cnt):
            unsafe_memcpy(
                dest=y.data.unsafe_offset((o * cnt + k) * inner),
                src=x.data.unsafe_offset((o * n + start + k * step) * inner),
                count=inner,
            )
    return y^


def select(x: Tensor, dim: Int, index: Int) -> Tensor:
    var d = norm_dim(dim, x.rank())
    var i = index if index >= 0 else index + x.shape[d]
    var y = slice_dim(x, d, i, i + 1, 1)
    var oshape = List[Int]()
    for k in range(x.rank()):
        if k != d:
            oshape.append(x.shape[k])
    return y^.reshaped(oshape)


# @op cat
def cat_into(mut y: Tensor, x: Tensor, dim: Int, offset: Int):
    """Copy x into y at `offset` along `dim` (torch.cat = several calls)."""
    var d = norm_dim(dim, y.rank())
    var inner = 1
    for i in range(d + 1, y.rank()):
        inner *= y.shape[i]
    var ny = y.shape[d]
    var nx = x.shape[d]
    var outer = x.numel // max(nx * inner, 1)
    for o in range(outer):
        unsafe_memcpy(
            dest=y.data.unsafe_offset((o * ny + offset) * inner),
            src=x.data.unsafe_offset(o * nx * inner),
            count=nx * inner,
        )


