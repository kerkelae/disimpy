"""Divide a mesh into subvoxels on the GPU."""

import math

import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import float64, int64

_BLOCK = 128
_TOL = 1e-6  # Include both subvoxels when a triangle touches their common face.


@cuda.jit(device=True)
def _overlap(triangle, x, y, z, size):
    """Test a triangle against a subvoxel with the separating axis theorem."""
    v = cuda.local.array((3, 3), float64)
    edges = cuda.local.array((3, 3), float64)
    h = cuda.local.array(3, float64)
    for j in range(3):
        q = x if j == 0 else (y if j == 1 else z)
        lo = (q - _TOL) * size[j]
        hi = (q + 1 + _TOL) * size[j]
        h[j] = (hi - lo) / 2
        for i in range(3):
            v[i, j] = triangle[i, j] - (lo + hi) / 2
        if (
            min(v[0, j], v[1, j], v[2, j]) > h[j]
            or max(v[0, j], v[1, j], v[2, j]) < -h[j]
        ):
            return False
        for i in range(3):
            edges[i, j] = v[(i + 1) % 3, j] - v[i, j]

    # Only the two extreme corners need testing against the triangle plane.
    low = 0.0
    high = 0.0
    for j in range(3):
        a = (j + 1) % 3
        b = (j + 2) % 3
        normal = edges[0, a] * edges[1, b] - edges[0, b] * edges[1, a]
        corner = math.copysign(h[j], normal)
        low += normal * (v[0, j] - corner)
        high += normal * (v[0, j] + corner)
    if low > 0 or high < 0:
        return False

    # Cross products of the subvoxel axes and the triangle edges.
    for j in range(3):
        a = (j + 1) % 3
        b = (j + 2) % 3
        for i in range(3):
            u = -edges[i, b]
            w = edges[i, a]
            r = h[a] * abs(u) + h[b] * abs(w)
            p = u * v[0, a] + w * v[0, b]
            q = u * v[1, a] + w * v[1, b]
            s = u * v[2, a] + w * v[2, b]
            if min(p, q, s) > r or max(p, q, s) < -r:
                return False
    return True


@cuda.jit
def _assign(vertices, faces, n_sv, size, offsets, indices, n_membrane, lanes):
    """Count triangles per subvoxel or write their indices in the second pass."""
    thread = cuda.grid(1)
    i = thread
    if thread >= n_membrane:
        i = n_membrane + (thread - n_membrane) // lanes
    if i >= faces.shape[0]:
        return
    triangle = cuda.local.array((3, 3), float64)
    lo = cuda.local.array(3, int64)
    hi = cuda.local.array(3, int64)
    axes = 0
    for j in range(3):
        for k in range(3):
            triangle[k, j] = vertices[faces[i, k], j]
        a = min(triangle[0, j], triangle[1, j], triangle[2, j])
        b = max(triangle[0, j], triangle[1, j], triangle[2, j])
        lo[j] = max(0, min(n_sv[j] - 1, math.floor(a / size[j] - _TOL)))
        hi[j] = max(0, min(n_sv[j] - 1, math.floor(b / size[j] + _TOL)))
        if hi[j] > lo[j]:
            axes += 1

    # The voxel walls span a whole face. Give each candidate its own thread.
    if thread >= n_membrane:
        k = (thread - n_membrane) % lanes
        for j in range(2, -1, -1):
            width = hi[j] - lo[j] + 1
            lo[j] += k % width
            hi[j] = lo[j]
            k //= width
        if k > 0:
            return
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                if axes < 2 or _overlap(triangle, x, y, z, size):
                    sv = (x * n_sv[1] + y) * n_sv[2] + z
                    if indices.size == 0:
                        cuda.atomic.add(offsets, sv, int64(1))
                    else:
                        end = cuda.atomic.add(offsets, sv, int64(-1))
                        indices[end - 1] = i


@cuda.jit
def _clear(values):
    """Set the triangle counts to zero."""
    i = cuda.grid(1)
    if i < values.size:
        values[i] = 0


@cuda.jit
def _scan_blocks(values, totals):
    """Calculate the inclusive prefix sum within each block."""
    i = cuda.grid(1)
    j = cuda.threadIdx.x
    buf = cuda.shared.array(_BLOCK, int64)
    buf[j] = values[i] if i < values.size else int64(0)
    cuda.syncthreads()
    step = 1
    while step < _BLOCK:
        inc = buf[j - step] if j >= step else int64(0)
        cuda.syncthreads()
        buf[j] += inc
        cuda.syncthreads()
        step *= 2
    if i < values.size:
        values[i] = buf[j]
    if j == _BLOCK - 1:
        totals[cuda.blockIdx.x] = buf[j]


@cuda.jit
def _add_totals(values, totals):
    """Add the sum of all preceding blocks to each value."""
    i = cuda.grid(1)
    if i < values.size and cuda.blockIdx.x > 0:
        values[i] += totals[cuda.blockIdx.x - 1]


def _scan(values):
    """Calculate the cumulative sum of a device array in place."""
    n_blocks = math.ceil(values.size / _BLOCK)
    totals = cuda.device_array(n_blocks, np.int64)
    _scan_blocks[n_blocks, _BLOCK](values, totals)
    if n_blocks > 1:
        _scan(totals)
        _add_totals[n_blocks, _BLOCK](values, totals)


@cuda.jit
def _sort(indices, offsets):
    """Restore triangle order in each subvoxel with Shellsort."""
    i = cuda.grid(1)
    if i + 1 >= offsets.size:
        return
    start = offsets[i]
    end = offsets[i + 1]
    if end - start < 2:
        return
    gap = 1
    while gap < (end - start) // 3:
        gap = 3 * gap + 1
    while gap > 0:
        for j in range(start + gap, end):
            value = indices[j]
            k = j
            while k >= start + gap and indices[k - gap] > value:
                indices[k] = indices[k - gap]
                k -= gap
            indices[k] = value
        gap //= 3


def subdivide(vertices, faces, voxel_size, n_sv, n_membrane, max_bytes):
    """Return the ordered triangle indices and the start of each subvoxel."""
    n = math.prod(map(int, n_sv))

    def check_size(count):
        required = vertices.nbytes + faces.nbytes + 8 * (n + 1 + count)
        if required > max_bytes:
            raise MemoryError(
                f"The mesh needs at least {required} bytes of GPU memory. "
                f"The GPU has {max_bytes} bytes. Use a coarser grid."
            )

    check_size(len(faces))
    if n == 1:
        return np.arange(len(faces), dtype=np.int64), np.array(
            [0, len(faces)], dtype=np.int64
        )
    lanes = n // int(min(n_sv))
    blocks = math.ceil((n_membrane + (len(faces) - n_membrane) * lanes) / _BLOCK)
    offsets = cuda.device_array(n + 1, np.int64)
    _clear[math.ceil((n + 1) / _BLOCK), _BLOCK](offsets)
    args = (
        cuda.to_device(vertices),
        cuda.to_device(faces),
        cuda.to_device(n_sv),
        cuda.to_device(voxel_size / n_sv),
        offsets,
    )
    _assign[blocks, _BLOCK](*args, cuda.device_array(0, np.int64), n_membrane, lanes)
    _scan(offsets)
    count = int(offsets[-1:].copy_to_host()[0])
    check_size(count)
    indices = cuda.device_array(count, np.int64)
    # Filling backwards turns the end offsets into start offsets in place.
    _assign[blocks, _BLOCK](*args, indices, n_membrane, lanes)
    _sort[math.ceil(n / _BLOCK), _BLOCK](indices, offsets)
    return indices.copy_to_host(), offsets.copy_to_host()
