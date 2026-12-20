"""Simulate diffusion-weighted MR signals with random walks on a GPU."""

import math
import os
import sys
import time
import warnings

import numpy as np
from cuda.pathfinder import DynamicLibNotFoundError

try:
    from numba_cuda_mlir import cuda
except DynamicLibNotFoundError:
    raise ImportError(
        "Disimpy did not find the CUDA libraries. Install disimpy with the `cu12` "
        'or the `cu13` extra, for example `pip install "disimpy[cu13]"`.'
    ) from None
from numba_cuda_mlir.cuda import float64, int64, uint32, uint64

from . import substrates, utils
from .gradients import GAMMA


@cuda.jit(device=True)
def _cuda_dot_product(a, b):
    """Return the dot product of two vectors of length 3."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@cuda.jit(device=True)
def _cuda_cross_product(a, b, c):
    """Write the cross product of `a` and `b` to `c`."""
    c[0] = a[1] * b[2] - a[2] * b[1]
    c[1] = a[2] * b[0] - a[0] * b[2]
    c[2] = a[0] * b[1] - a[1] * b[0]


@cuda.jit(device=True)
def _cuda_normalise_vector(v):
    """Scale a vector of length 3 to unit length."""
    length = math.sqrt(_cuda_dot_product(v, v))
    for i in range(3):
        v[i] = v[i] / length


@cuda.jit(device=True)
def _cuda_triangle_normal(triangle, normal):
    """Write the unit normal vector of `triangle` to `normal`."""
    v = cuda.local.array(3, float64)
    k = cuda.local.array(3, float64)
    for i in range(3):
        v[i] = triangle[0, i] - triangle[1, i]
        k[i] = triangle[0, i] - triangle[2, i]
    _cuda_cross_product(v, k, normal)
    _cuda_normalise_vector(normal)


@cuda.jit(device=True)
def _cuda_get_triangle(i, vertices, faces, triangle):
    """Write the vertices of triangle `i` to `triangle`."""
    for a in range(3):
        for b in range(3):
            triangle[a, b] = vertices[faces[i, a], b]


@cuda.jit(device=True)
def _philox(c0, c1, c2, c3, seed):
    """Return four random 32-bit integers from the Philox4x32-10 generator."""
    x0 = uint32(c0)
    x1 = uint32(c1)
    x2 = uint32(c2)
    x3 = uint32(c3)
    k0 = uint32(seed & 0xFFFFFFFF)
    k1 = uint32(seed >> 32)
    for _ in range(10):
        p0 = uint64(0xD2511F53) * uint64(x0)
        p1 = uint64(0xCD9E8D57) * uint64(x2)
        x0 = uint32(p1 >> uint64(32)) ^ x1 ^ k0
        x2 = uint32(p0 >> uint64(32)) ^ x3 ^ k1
        x1 = uint32(p1 & uint64(0xFFFFFFFF))
        x3 = uint32(p0 & uint64(0xFFFFFFFF))
        k0 = uint32(k0 + uint32(0x9E3779B9))
        k1 = uint32(k1 + uint32(0xBB67AE85))
    return x0, x1, x2, x3


@cuda.jit(device=True)
def _uniform(a, b):
    """Return a random number in (0, 1] from two random 32-bit integers."""
    x = (uint64(a) << uint64(21)) ^ (uint64(b) >> uint64(11))
    return (float64(x) + 0.5) * 2.0**-53


@cuda.jit(device=True)
def _cuda_random_step(step, seed, walker, t):
    """Make a random unit step for walker `walker` at time point `t`."""
    a, b, c, d = _philox(walker, t, 0, 0, seed)
    z = 2.0 * _uniform(a, b) - 1.0
    phi = 2.0 * math.pi * _uniform(c, d)
    r = math.sqrt(1.0 - z * z)
    step[0] = r * math.cos(phi)
    step[1] = r * math.sin(phi)
    step[2] = z


@cuda.jit(device=True)
def _cuda_mat_mul(R, v):
    """Replace the vector `v` with `R @ v`."""
    rotated_v = cuda.local.array(3, float64)
    rotated_v[0] = R[0, 0] * v[0] + R[0, 1] * v[1] + R[0, 2] * v[2]
    rotated_v[1] = R[1, 0] * v[0] + R[1, 1] * v[1] + R[1, 2] * v[2]
    rotated_v[2] = R[2, 0] * v[0] + R[2, 1] * v[1] + R[2, 2] * v[2]
    for i in range(3):
        v[i] = rotated_v[i]


@cuda.jit(device=True)
def _cuda_line_circle_intersection(r0, step, radius):
    """Return the distance along `step` from `r0` to a circle at the origin."""
    A = step[0] ** 2 + step[1] ** 2
    B = 2 * (r0[0] * step[0] + r0[1] * step[1])
    C = r0[0] ** 2 + r0[1] ** 2 - radius**2
    d = (-B + math.sqrt(B**2 - 4 * A * C)) / (2 * A)
    return d


@cuda.jit(device=True)
def _cuda_line_sphere_intersection(r0, step, radius):
    """Return the distance along `step` from `r0` to a sphere at the origin."""
    dp = _cuda_dot_product(step, r0)
    d = -dp + math.sqrt(dp**2 - (_cuda_dot_product(r0, r0) - radius**2))
    return d


@cuda.jit(device=True)
def _cuda_line_ellipsoid_intersection(r0, step, semiaxes):
    """Return the distance along `step` from `r0` to an ellipsoid."""
    a = semiaxes[0]
    b = semiaxes[1]
    c = semiaxes[2]
    A = (step[0] / a) ** 2 + (step[1] / b) ** 2 + (step[2] / c) ** 2
    B = 2 * (
        a ** (-2) * step[0] * r0[0]
        + b ** (-2) * step[1] * r0[1]
        + c ** (-2) * step[2] * r0[2]
    )
    C = (r0[0] / a) ** 2 + (r0[1] / b) ** 2 + (r0[2] / c) ** 2 - 1
    d = (-B + math.sqrt(B**2 - 4 * A * C)) / (2 * A)
    return d


@cuda.jit(device=True)
def _cuda_ray_triangle_intersection_check(triangle, r0, step):
    """Return the ray parameter of the intersection with a triangle or nan."""
    A = triangle[0]
    B = triangle[1]
    C = triangle[2]
    T = cuda.local.array(3, float64)
    E_1 = cuda.local.array(3, float64)
    E_2 = cuda.local.array(3, float64)
    P = cuda.local.array(3, float64)
    Q = cuda.local.array(3, float64)
    for i in range(3):
        T[i] = r0[i] - A[i]
        E_1[i] = B[i] - A[i]
        E_2[i] = C[i] - A[i]
    _cuda_cross_product(step, E_2, P)
    _cuda_cross_product(T, E_1, Q)
    det = _cuda_dot_product(P, E_1)
    if det != 0:
        t = 1 / det * _cuda_dot_product(Q, E_2)
        u = 1 / det * _cuda_dot_product(P, T)
        v = 1 / det * _cuda_dot_product(Q, step)
        if u >= 0 and u <= 1 and v >= 0 and v <= 1 and u + v <= 1:
            return t
        else:
            return math.nan
    else:
        return math.nan


@cuda.jit(device=True)
def _cuda_reflection(r0, step, d, normal, epsilon):
    """Reflect `step` on a surface and move `r0` `epsilon` from the surface."""
    intersection = cuda.local.array(3, float64)
    v = cuda.local.array(3, float64)
    for i in range(3):
        intersection[i] = r0[i] + d * step[i]
        v[i] = intersection[i] - r0[i]
    dp = _cuda_dot_product(v, normal)
    if dp > 0:  # Make sure the normal vector points against the step
        for i in range(3):
            normal[i] *= -1
        dp = _cuda_dot_product(v, normal)
    for i in range(3):
        step[i] = (v[i] - 2 * dp * normal[i] + intersection[i]) - intersection[i]
    _cuda_normalise_vector(step)
    for i in range(3):  # Move walker slightly away from the surface
        r0[i] = intersection[i] + epsilon * normal[i]


@cuda.jit(device=True)
def _cuda_crossing(r0, step, d, normal, epsilon):
    """Move `r0` through a surface to the distance `epsilon` on the other side."""
    intersection = cuda.local.array(3, float64)
    v = cuda.local.array(3, float64)
    for i in range(3):
        intersection[i] = r0[i] + d * step[i]
        v[i] = intersection[i] - r0[i]
    dp = _cuda_dot_product(v, normal)
    if dp < 0:  # Make sure the normal vector points to the other side of the triangle
        for i in range(3):
            normal[i] *= -1
    for i in range(3):  # Move walker slightly away from the surface
        r0[i] = intersection[i] + epsilon * normal[i]


@cuda.jit()
def _cuda_fill_ellipsoid(positions, semiaxes, R, seed):
    """Kernel function for sampling positions inside an ellipsoid."""
    thread_id = cuda.grid(1)
    if thread_id >= positions.shape[0]:
        return
    r0 = cuda.local.array(3, float64)
    n_round = 0
    inside = False
    while not inside:
        a, b, c, d = _philox(thread_id, n_round, 0, 2, seed)
        r0[0] = (2 * _uniform(a, b) - 1) * semiaxes[0]
        r0[1] = (2 * _uniform(c, d) - 1) * semiaxes[1]
        a, b, _, _ = _philox(thread_id, n_round, 1, 2, seed)
        r0[2] = (2 * _uniform(a, b) - 1) * semiaxes[2]
        s = 0.0
        for i in range(3):
            if semiaxes[i] > 0:  # A zero semiaxis gives a zero coordinate
                s += (r0[i] / semiaxes[i]) ** 2
        inside = s < 1
        n_round += 1
    _cuda_mat_mul(R, r0)
    for i in range(3):
        positions[thread_id, i] = r0[i]


def _fill_ellipsoid(n_walkers, semiaxes, R, seed, cuda_bs=128):
    """Sample positions inside an ellipsoid that `R` rotates to the lab frame."""
    stream = cuda.stream()
    d_positions = cuda.device_array((n_walkers, 3), stream=stream)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Grid size", module="numba_cuda_mlir")
        _cuda_fill_ellipsoid[math.ceil(n_walkers / cuda_bs), cuda_bs, stream](
            d_positions,
            cuda.to_device(np.asarray(semiaxes, dtype=np.float64), stream=stream),
            cuda.to_device(np.asarray(R, dtype=np.float64), stream=stream),
            seed,
        )
    positions = d_positions.copy_to_host(stream=stream)
    stream.synchronize()
    return positions


@cuda.jit(device=True)
def _cuda_crossings(point, sv, x, mesh):
    """Count the +x ray crossings in `sv`, or -1 if `sv` has no membrane triangles."""
    vertices, faces, triangle_indices, subvoxel_offsets, n_sv, sv_size, n_membrane = (
        mesh
    )
    ray = cuda.local.array(3, float64)
    ray[0] = 1.0
    ray[1] = 0.0
    ray[2] = 0.0
    triangle = cuda.local.array((3, 3), float64)
    n_triangles = 0
    n_crossings = 0
    for i in range(subvoxel_offsets[sv], subvoxel_offsets[sv + 1]):
        if triangle_indices[i] >= n_membrane:
            continue
        n_triangles += 1
        _cuda_get_triangle(triangle_indices[i], vertices, faces, triangle)
        d = _cuda_ray_triangle_intersection_check(triangle, point, ray)
        # Count a crossing only in the subvoxel that contains it, because a
        # triangle can be in more than one subvoxel
        if d > 0 and min(math.floor((point[0] + d) / sv_size[0]), n_sv[0] - 1) == x:
            n_crossings += 1
    return n_crossings if n_triangles > 0 else -1


@cuda.jit()
def _cuda_classify_subvoxels(classes, seed, mesh):
    """Set subvoxels with membrane triangles to -1, others to 1 inside and 0 outside."""
    n_sv, sv_size = mesh[4], mesh[5]
    column = cuda.grid(1)
    if column >= n_sv[1] * n_sv[2]:
        return
    y = column // n_sv[2]
    z = column % n_sv[2]
    # A random ray does not go along the edges of the triangles
    point = cuda.local.array(3, float64)
    a, b, c, d = _philox(column, 0, 0, 3, seed)
    point[0] = 0.0
    point[1] = (y + _uniform(a, b)) * sv_size[1]
    point[2] = (z + _uniform(c, d)) * sv_size[2]
    inside = False
    for x in range(n_sv[0] - 1, -1, -1):
        sv = (x * n_sv[1] + y) * n_sv[2] + z
        n_crossings = _cuda_crossings(point, sv, x, mesh)
        if n_crossings < 0:
            classes[sv] = inside
        else:
            classes[sv] = -1
            inside ^= n_crossings % 2 == 1


# Maximum number of positions that a walker tests in the mesh sampling
_MAX_FILL_ATTEMPTS = 10**5


@cuda.jit()
def _cuda_fill_mesh(positions, candidates, classes, intra, seed, mesh):
    """Sample positions inside or outside the surface in the candidate subvoxels."""
    n_sv, sv_size = mesh[4], mesh[5]
    walker = cuda.grid(1)
    if walker >= positions.shape[0]:
        return
    point = cuda.local.array(3, float64)
    for attempt in range(_MAX_FILL_ATTEMPTS):
        a, b, c, d = _philox(walker, attempt, 0, 1, seed)
        i = min(int64(_uniform(a, b) * len(candidates)), len(candidates) - 1)
        sv = candidates[i]
        y = sv // n_sv[2] % n_sv[1]
        z = sv % n_sv[2]
        point[0] = (sv // (n_sv[1] * n_sv[2]) + _uniform(c, d)) * sv_size[0]
        a, b, c, d = _philox(walker, attempt, 1, 1, seed)
        point[1] = (y + _uniform(a, b)) * sv_size[1]
        point[2] = (z + _uniform(c, d)) * sv_size[2]
        inside = False
        for x in range(sv // (n_sv[1] * n_sv[2]), n_sv[0]):
            cell = (x * n_sv[1] + y) * n_sv[2] + z
            # An empty subvoxel gives the parity of the rest of the ray.
            if classes[cell] != -1:
                inside ^= classes[cell] == 1
                break
            n_crossings = _cuda_crossings(point, cell, x, mesh)
            inside ^= n_crossings > 0 and n_crossings % 2 == 1
        if inside == intra:
            for i in range(3):
                positions[walker, i] = point[i]
            return
    for i in range(3):
        positions[walker, i] = math.nan


def _mesh_args(substrate, stream):
    """Return the device arrays of the triangles and the subvoxels of a mesh."""
    return (
        cuda.to_device(substrate.vertices, stream=stream),
        cuda.to_device(substrate.faces, stream=stream),
        cuda.to_device(substrate.triangle_indices, stream=stream),
        cuda.to_device(substrate.subvoxel_offsets, stream=stream),
        cuda.to_device(substrate.n_sv, stream=stream),
        cuda.to_device(substrate.voxel_size / substrate.n_sv, stream=stream),
        substrate.n_membrane,
    )


def _check_mesh_surface(substrate):
    """Check that the surface permits inside and outside sampling."""
    faces = substrate.faces[: substrate.n_membrane]
    n_vertices = len(substrate.vertices)
    # If the indices already pair up, merging coincident vertices cannot
    # change the parity. Pack each undirected edge into one integer.
    if len(faces) % 2 == 0 and n_vertices**2 <= np.iinfo(np.int64).max:
        keys = np.empty((3, len(faces)), dtype=np.int64)
        for start in range(0, len(faces), 2**16):
            batch = faces[start : start + 2**16]
            for i in range(3):
                a, b = batch[:, i - 1], batch[:, i]
                keys[i, start : start + len(batch)] = np.minimum(
                    a, b
                ) * n_vertices + np.maximum(a, b)
        keys = keys.ravel()
        keys.sort()
        if np.array_equal(keys[::2], keys[1::2]):
            return
        del keys

    # Merge the vertices that differ only by rounding errors
    coords, merged = np.unique(
        np.round(substrate.vertices / substrate.voxel_size, 9),
        axis=0,
        return_inverse=True,
    )
    edges = merged.ravel()[faces[:, [0, 1, 1, 2, 2, 0]]].reshape(-1, 2)
    edges = np.sort(edges, axis=1)
    edges, counts = np.unique(
        edges[edges[:, 0] != edges[:, 1]], axis=0, return_counts=True
    )
    ends = coords[edges[counts % 2 == 1]]
    on_face = (ends[:, 0, 1:] == ends[:, 1, 1:]) & np.isin(ends[:, 0, 1:], (0, 1))
    if not np.all(np.any(on_face, axis=1)):
        raise ValueError(
            "`init_pos` must be 'uniform' or an array if the surface has open "
            "edges that are not on the voxel faces normal to the y-axis or the "
            "z-axis."
        )


def _fill_mesh(
    n_walkers, substrate, intra, seed, cuda_bs=128, *, stream=None, mesh=None
):
    """Sample `n_walkers` positions inside or outside the surface of a mesh."""
    if not substrate._surface_checked:
        _check_mesh_surface(substrate)
        substrate._surface_checked = True
    if stream is None:
        stream = cuda.stream()
    if mesh is None:
        mesh = _mesh_args(substrate, stream)
    d_classes = cuda.device_array(int(np.prod(substrate.n_sv)), np.int8, stream=stream)
    d_positions = cuda.device_array((n_walkers, 3), stream=stream)
    n_columns = substrate.n_sv[1] * substrate.n_sv[2]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Grid size", module="numba_cuda_mlir")
        _cuda_classify_subvoxels[math.ceil(n_columns / cuda_bs), cuda_bs, stream](
            d_classes, seed, mesh
        )
        # Sample from the subvoxels with membrane triangles and from the
        # subvoxels on the sampled side of the surface
        classes = d_classes.copy_to_host(stream=stream)
        stream.synchronize()
        candidates = np.flatnonzero(classes != (0 if intra else 1))
        _cuda_fill_mesh[math.ceil(n_walkers / cuda_bs), cuda_bs, stream](
            d_positions,
            cuda.to_device(candidates, stream=stream),
            d_classes,
            intra,
            seed,
            mesh,
        )
        positions = d_positions.copy_to_host(stream=stream)
        stream.synchronize()
    if np.any(np.isnan(positions)):
        raise ValueError(
            f"The sampling found no position for {np.isnan(positions[:, 0]).sum()} "
            "walkers. The space inside or outside the surface can be empty or "
            "very small."
        )
    return positions


# Number of time points whose positions a kernel keeps for one phase update
_N_BUFFER = 16


@cuda.jit(device=True)
def _cuda_update_phases(phases, gradient, active, buffer, walker, t0, t1):
    """Add the phases at time points `t0` to `t1 - 1` with the scaled `gradient`."""
    for m in range(gradient.shape[0]):
        phase = phases[m, walker] if t0 > 0 else 0.0
        for t in range(t0, t1):
            if active[t]:
                phase += (
                    gradient[m, t, 0] * buffer[t - t0, 0]
                    + gradient[m, t, 1] * buffer[t - t0, 1]
                    + gradient[m, t, 2] * buffer[t - t0, 2]
                )
        phases[m, walker] = phase


def _kernel(step_function):
    """Return a kernel that moves the walkers with `step_function`."""

    @cuda.jit()
    def kernel(
        positions,
        trajectories,
        gradient,
        active,
        phases,
        iter_exc,
        seed,
        t0,
        t1,
        step_l,
        args,
    ):
        """Move the walkers to time points `t0` to `t1 - 1`. Write the positions
        to `trajectories` if it is not empty."""
        walker = cuda.grid(1)
        if walker >= positions.shape[0]:
            return
        r0 = cuda.local.array(3, float64)
        step = cuda.local.array(3, float64)
        buffer = cuda.local.array((_N_BUFFER, 3), float64)
        for i in range(3):
            r0[i] = positions[walker, i]
        for c0 in range(t0, t1, _N_BUFFER):
            c1 = min(c0 + _N_BUFFER, t1)
            for t in range(c0, c1):
                if t > 0:
                    _cuda_random_step(step, seed, walker, t)
                    if step_function(r0, step, step_l, seed, walker, t, args):
                        iter_exc[walker] = True
                for i in range(3):
                    buffer[t - c0, i] = r0[i]
                    if trajectories.shape[0] > 0:
                        trajectories[t - t0, walker, i] = r0[i]
            _cuda_update_phases(phases, gradient, active, buffer, walker, c0, c1)
        for i in range(3):
            positions[walker, i] = r0[i]

    return kernel


@cuda.jit(device=True)
def _cuda_step_free(r0, step, step_l, seed, walker, t, args):
    """Take one step in free space. Return False."""
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return False


@cuda.jit(device=True)
def _cuda_step_sphere(r0, step, step_l, seed, walker, t, args):
    """Take one step in a sphere. Return True if collisions exceed `max_iter`."""
    radius, max_iter, epsilon = args
    iter_idx = 0
    check_intersection = True
    while check_intersection and step_l > 0 and iter_idx <= max_iter:
        iter_idx += 1
        d = _cuda_line_sphere_intersection(r0, step, radius)
        if d > 0 and d < step_l:
            normal = cuda.local.array(3, float64)
            for i in range(3):
                normal[i] = -(r0[i] + d * step[i])
            _cuda_normalise_vector(normal)
            _cuda_reflection(r0, step, d, normal, epsilon)
            step_l -= d + epsilon
        else:
            check_intersection = False
    if check_intersection and iter_idx > max_iter:
        return True
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return False


@cuda.jit(device=True)
def _cuda_step_cylinder(r0, step, step_l, seed, walker, t, args):
    """Take one step in a cylinder. Return True if collisions exceed `max_iter`."""
    radius, R, R_inv, max_iter, epsilon = args
    _cuda_mat_mul(R_inv, r0)  # Move to cylinder frame
    iter_idx = 0
    check_intersection = True
    while check_intersection and step_l > 0 and iter_idx <= max_iter:
        iter_idx += 1
        d = _cuda_line_circle_intersection(r0[1:3], step[1:3], radius)
        if d > 0 and d < step_l:
            normal = cuda.local.array(3, float64)
            normal[0] = 0
            for i in range(1, 3):
                normal[i] = -(r0[i] + d * step[i])
            _cuda_normalise_vector(normal)
            _cuda_reflection(r0, step, d, normal, epsilon)
            step_l -= d + epsilon
        else:
            check_intersection = False
    _cuda_mat_mul(R, step)  # Move back to lab frame
    _cuda_mat_mul(R, r0)  # Move back to lab frame
    if check_intersection and iter_idx > max_iter:
        return True
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return False


@cuda.jit(device=True)
def _cuda_step_ellipsoid(r0, step, step_l, seed, walker, t, args):
    """Take one step in an ellipsoid. Return True if collisions exceed `max_iter`."""
    semiaxes, R, R_inv, max_iter, epsilon = args
    _cuda_mat_mul(R_inv, r0)  # Move to ellipsoid frame
    iter_idx = 0
    check_intersection = True
    while check_intersection and step_l > 0 and iter_idx <= max_iter:
        iter_idx += 1
        d = _cuda_line_ellipsoid_intersection(r0, step, semiaxes)
        if d > 0 and d < step_l:
            normal = cuda.local.array(3, float64)
            for i in range(3):
                normal[i] = -(r0[i] + d * step[i]) / semiaxes[i] ** 2
            _cuda_normalise_vector(normal)
            _cuda_reflection(r0, step, d, normal, epsilon)
            step_l -= d + epsilon
        else:
            check_intersection = False
    _cuda_mat_mul(R, step)  # Move back to lab frame
    _cuda_mat_mul(R, r0)  # Move back to lab frame
    if check_intersection and iter_idx > max_iter:
        return True
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return False


@cuda.jit(device=True)
def _cuda_step_mesh(r0, step, step_l, seed, walker, t, args):
    """Take one step in a mesh. Return True if collisions exceed `max_iter`."""
    mesh, voxel_size, max_iter, epsilon, p_cross = args
    # Triangles from `n_membrane` are the boundaries of the voxel
    vertices, faces, triangle_indices, subvoxel_offsets, n_sv, sv_size, n_membrane = (
        mesh
    )

    lls = cuda.local.array(3, int64)
    uls = cuda.local.array(3, int64)
    triangle = cuda.local.array((3, 3), float64)
    normal = cuda.local.array(3, float64)
    shifts = cuda.local.array(3, float64)
    temp_r0 = cuda.local.array(3, float64)

    # Check for intersection, reflect step, and repeat until no intersection
    check_intersection = True
    iter_idx = 0
    while check_intersection and step_l > 0 and iter_idx <= max_iter:
        iter_idx += 1
        min_d = math.inf

        # Find the subvoxels that the bounding box of the step overlaps. The
        # indices outside the voxel refer to its periodic copies.
        for i in range(3):
            end = r0[i] + step[i] * step_l
            lls[i] = math.floor(min(r0[i], end) / sv_size[i])
            uls[i] = math.floor(max(r0[i], end) / sv_size[i]) + 1

        # Loop over subvoxels and find the closest triangle
        for x in range(lls[0], uls[0]):
            shifts[0] = 0
            if x < 0 or x >= n_sv[0]:
                shift = x // n_sv[0]
                x -= shift * n_sv[0]
                shifts[0] = shift * voxel_size[0]
            for y in range(lls[1], uls[1]):
                shifts[1] = 0
                if y < 0 or y >= n_sv[1]:
                    shift = y // n_sv[1]
                    y -= shift * n_sv[1]
                    shifts[1] = shift * voxel_size[1]
                for z in range(lls[2], uls[2]):
                    shifts[2] = 0
                    if z < 0 or z >= n_sv[2]:
                        shift = z // n_sv[2]
                        z -= shift * n_sv[2]
                        shifts[2] = shift * voxel_size[2]

                    # Find the corresponding subvoxel in the simulated voxel
                    sv = (x * n_sv[1] + y) * n_sv[2] + z

                    for i in range(3):  # Move walker to the simulated voxel
                        temp_r0[i] = r0[i] - shifts[i]

                    # At equal distances, keep the first subvoxel and the
                    # lowest triangle index in that subvoxel.
                    previous_min = min_d
                    for i in range(subvoxel_offsets[sv], subvoxel_offsets[sv + 1]):
                        index = triangle_indices[i]
                        _cuda_get_triangle(index, vertices, faces, triangle)
                        d = _cuda_ray_triangle_intersection_check(
                            triangle, temp_r0, step
                        )
                        if d > 0 and d <= step_l and d < min_d:
                            closest_triangle_index = index
                            min_d = d
                        elif d == min_d and d < previous_min:
                            closest_triangle_index = min(closest_triangle_index, index)

        # Check if step intersects with the closest triangle
        if min_d > step_l:
            check_intersection = False
        else:
            _cuda_get_triangle(closest_triangle_index, vertices, faces, triangle)
            _cuda_triangle_normal(triangle, normal)
            reflect = p_cross == 0 or closest_triangle_index >= n_membrane
            if not reflect:
                a, b, _, _ = _philox(walker, t, iter_idx, 0, seed)
                reflect = p_cross < _uniform(a, b)
            if not reflect and n_membrane < faces.shape[0]:
                # A membrane on a boundary of a non-periodic voxel reflects
                for i in range(3):
                    hit = r0[i] + step[i] * min_d
                    reflect |= hit < epsilon or hit > voxel_size[i] - epsilon
            if reflect:
                _cuda_reflection(r0, step, min_d, normal, epsilon)
            else:
                _cuda_crossing(r0, step, min_d, normal, epsilon)
            step_l -= min_d

    if check_intersection and iter_idx > max_iter:
        return True
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return False


@cuda.jit()
def _cuda_signals(phases, iter_exc, signals, all_signals):
    """Write either individual walker signals or their partial sums."""
    thread_id = cuda.grid(1)
    if thread_id >= signals.shape[1]:
        return
    for m in range(phases.shape[0]):
        total = 0.0
        for i in range(thread_id, phases.shape[1], signals.shape[1]):
            signal = math.nan if iter_exc[i] else math.cos(phases[m, i])
            if all_signals:
                total = signal
            elif not math.isnan(signal):
                total += signal
        signals[m, thread_id] = total


_cuda_kernel_free = _kernel(_cuda_step_free)
_cuda_kernel_sphere = _kernel(_cuda_step_sphere)
_cuda_kernel_cylinder = _kernel(_cuda_step_cylinder)
_cuda_kernel_ellipsoid = _kernel(_cuda_step_ellipsoid)
_cuda_kernel_mesh = _kernel(_cuda_step_mesh)


def add_noise_to_data(data, sigma, seed=None):
    """Add Rician noise to data.

    Parameters
    ----------
    data : numpy.ndarray
        Real data of any shape.
    sigma : float
        Standard deviation of the noise in the real and the imaginary channel.
    seed : int, optional
        Seed of the random number generator. If None, the seed is random.

    Returns
    -------
    noisy_data : numpy.ndarray or float
        Data with noise, with the shape of `data`.
    """
    data = utils._array("data", data, (None,) * np.ndim(data))
    sigma = utils._real("sigma", sigma)
    if sigma < 0:
        raise ValueError("`sigma` must not be negative.")
    if seed is not None:
        seed = utils._integer("seed", seed)
        if not 0 <= seed < 2**32:
            raise ValueError("`seed` must be from 0 to 2**32 - 1.")
    rng = np.random.default_rng(seed)
    noisy_data = np.abs(
        data
        + rng.normal(size=data.shape, scale=sigma, loc=0)
        + 1j * rng.normal(size=data.shape, scale=sigma, loc=0)
    )
    return noisy_data


def simulation(
    n_walkers,
    diffusivity,
    gradient,
    dt,
    substrate,
    seed=None,
    traj=None,
    final_pos=False,
    all_signals=False,
    quiet=False,
    cuda_bs=128,
    max_iter=int(1e3),
    epsilon=1e-13,
):
    """Simulate a diffusion-weighted MR experiment. For a tutorial, see
    https://disimpy.readthedocs.io/en/stable/tutorial.html.

    The walkers start at time point 0 and take one step between two time
    points. The phase is the trapezoidal sum over the time points.

    Parameters
    ----------
    n_walkers : int
        Number of walkers.
    diffusivity : float
        Diffusivity in m^2/s.
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m. Time point
        `i` is at time `i * dt`.
    dt : float
        Duration of a time step in s.
    substrate : disimpy.substrates._Substrate
        Substrate object.
    seed : int, optional
        Seed of the random number generator, from 0 to 2**32 - 1. If None, the
        seed is random.
    traj : str or os.PathLike, optional
        Path of a `.npy` file for the trajectories. The file contains an
        array with shape (n_t, n_walkers, 3) of the positions in m. The file
        can be very large.
    final_pos : bool, optional
        If True, also return the positions at the last time point.
    all_signals : bool, optional
        If True, return the signal of each walker instead of the sum.
    quiet : bool, optional
        If True, the function does not print its progress.
    cuda_bs : int, optional
        Number of threads in a CUDA block, from 1 to 1024. The launch fails
        if the block needs more registers than the GPU has.
    max_iter : int, optional
        Maximum number of collisions of a walker in one time step.
        The signal of a walker that exceeds it is NaN, and the sum does not
        include it.
    epsilon : float, optional
        Distance in m from the surface at which a walker is put after a
        collision. Before the first step, the walkers that are closer than
        `epsilon` to the boundaries of a non-periodic mesh voxel move to the
        distance `epsilon`. Use a value that is much smaller than the
        distances between the triangles.

    Returns
    -------
    signals : numpy.ndarray
        Signals with shape (n_measurements,), or with shape
        (n_measurements, n_walkers) if `all_signals` is True. The signal of a
        walker is 1 at b = 0.
    positions : numpy.ndarray
        Positions at the last time point with shape (n_walkers, 3) in m. Only
        if `final_pos` is True.
    """

    if not cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU was found. See "
            "https://disimpy.readthedocs.io/en/stable/installation.html."
        )

    n_walkers = utils._integer("n_walkers", n_walkers)
    if n_walkers < 1:
        raise ValueError("`n_walkers` must be positive.")
    diffusivity = utils._real("diffusivity", diffusivity)
    if diffusivity <= 0:
        raise ValueError("`diffusivity` must be positive.")
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    if gradient.shape[0] < 1 or gradient.shape[1] < 2:
        raise ValueError(
            "`gradient` must have at least one measurement and two time points."
        )
    dt = utils._real("dt", dt)
    if dt <= 0:
        raise ValueError("`dt` must be positive.")
    if not isinstance(substrate, substrates._Substrate):
        raise TypeError("`substrate` must be a substrate object.")
    if seed is None:
        seed = int(np.random.default_rng().integers(2**32))
    seed = utils._integer("seed", seed)
    if not 0 <= seed < 2**32:
        raise ValueError("`seed` must be from 0 to 2**32 - 1.")
    if traj is not None:
        traj = os.fspath(traj)
    final_pos = utils._bool("final_pos", final_pos)
    all_signals = utils._bool("all_signals", all_signals)
    quiet = utils._bool("quiet", quiet)
    cuda_bs = utils._integer("cuda_bs", cuda_bs)
    if not 1 <= cuda_bs <= 1024:
        raise ValueError("`cuda_bs` must be from 1 to 1024.")
    max_iter = utils._integer("max_iter", max_iter)
    if max_iter < 1:
        raise ValueError("`max_iter` must be positive.")
    epsilon = utils._real("epsilon", epsilon)
    if epsilon <= 0:
        raise ValueError("`epsilon` must be positive.")

    if not quiet:
        print("Starting simulation")
        if traj:
            print(
                "The trajectory file will be "
                f"{gradient.shape[1] * n_walkers * 3 * 8 / 1e9} GB"
            )

    bs = cuda_bs
    gs = int(math.ceil(float(n_walkers) / bs))
    stream = cuda.stream()
    step_l = np.sqrt(6 * diffusivity * dt)

    if not quiet:
        print(f"Number of walkers = {n_walkers}")
        print(f"Number of steps = {gradient.shape[1] - 1}")
        print(f"Step length = {step_l} m")
        print(f"Step duration = {dt} s")

    # Prepare the initial positions and the substrate arguments of the kernel
    d_iter_exc = cuda.to_device(np.zeros(n_walkers, dtype=bool), stream=stream)
    if substrate.type == "free":
        positions = np.zeros((n_walkers, 3))
        kernel = _cuda_kernel_free
        args = ()

    elif substrate.type == "cylinder":
        # The rotation from the cylinder frame, in which the axis is the
        # x-axis, to the lab frame
        R = utils.vec2vec_rotmat(np.array([1.0, 0, 0]), substrate.orientation)
        semiaxes = np.array([0, substrate.radius, substrate.radius])
        positions = _fill_ellipsoid(n_walkers, semiaxes, R, seed, bs)
        kernel = _cuda_kernel_cylinder
        args = (
            substrate.radius,
            cuda.to_device(R, stream=stream),
            cuda.to_device(R.T, stream=stream),
            max_iter,
            epsilon,
        )

    elif substrate.type == "sphere":
        semiaxes = np.full(3, substrate.radius)
        positions = _fill_ellipsoid(n_walkers, semiaxes, np.eye(3), seed, bs)
        kernel = _cuda_kernel_sphere
        args = (substrate.radius, max_iter, epsilon)

    elif substrate.type == "ellipsoid":
        positions = _fill_ellipsoid(
            n_walkers, substrate.semiaxes, substrate.R, seed, bs
        )
        kernel = _cuda_kernel_ellipsoid
        args = (
            cuda.to_device(substrate.semiaxes, stream=stream),
            cuda.to_device(substrate.R, stream=stream),
            cuda.to_device(substrate.R.T, stream=stream),
            max_iter,
            epsilon,
        )

    elif substrate.type == "mesh":
        if isinstance(substrate.init_pos, np.ndarray) and n_walkers != len(
            substrate.init_pos
        ):
            raise ValueError(
                "`n_walkers` must be equal to the number of initial positions."
            )
        mesh = _mesh_args(substrate, stream)
        if isinstance(substrate.init_pos, np.ndarray):
            positions = substrate.init_pos
        else:
            if not quiet:
                print("Calculating initial positions")
            if substrate.init_pos == "uniform":
                rng = np.random.default_rng(seed)
                positions = rng.random((n_walkers, 3)) * substrate.voxel_size
            else:
                positions = _fill_mesh(
                    n_walkers,
                    substrate,
                    substrate.init_pos == "intra",
                    seed,
                    bs,
                    stream=stream,
                    mesh=mesh,
                )
            if not quiet:
                print("Finished calculating initial positions")
        if not substrate.periodic:
            if np.any((positions < 0) | (positions > substrate.voxel_size)):
                raise ValueError("The initial positions must be in the voxel.")
            # The collision check does not detect a boundary at distance 0
            positions = np.clip(positions, epsilon, substrate.voxel_size - epsilon)
        x = 2 * substrate.permeability * step_l / (3 * diffusivity)
        p_cross = x / (1 + x)
        if p_cross > 0.05:
            warnings.warn(
                f"The crossing probability of the membranes is {p_cross:.2g}. "
                "The relation between the permeability and the crossing "
                "probability is accurate only if the probability is much smaller "
                "than 1. Use a smaller `dt`.",
                RuntimeWarning,
                stacklevel=2,
            )
        kernel = _cuda_kernel_mesh
        args = (
            mesh,
            cuda.to_device(substrate.voxel_size, stream=stream),
            max_iter,
            epsilon,
            p_cross,
        )

    else:
        raise ValueError(f"`substrate` has an unknown type ({substrate.type}).")

    # Run the simulation
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    d_positions = cuda.to_device(positions, stream=stream)
    # Scale the gradient with the weights of the trapezoidal rule and gamma * dt
    w = np.ones(gradient.shape[1])
    w[[0, -1]] = 0.5
    d_gradient = cuda.to_device(GAMMA * dt * w[:, np.newaxis] * gradient, stream=stream)
    d_phases = cuda.device_array((gradient.shape[0], n_walkers), stream=stream)
    # Skip the time points at which all gradients are zero
    d_active = cuda.to_device(np.any(gradient != 0, axis=(0, 2)), stream=stream)
    if traj:
        trajectories = np.lib.format.open_memmap(
            traj, "w+", np.float64, (gradient.shape[1], n_walkers, 3)
        )
        # Keep the trajectories of at most 256 MiB on the GPU
        n_traj = min(max(1, 2**28 // (n_walkers * 3 * 8)), gradient.shape[1])
        d_trajectories = cuda.device_array((n_traj, n_walkers, 3), stream=stream)
    else:
        n_traj = gradient.shape[1]
        d_trajectories = cuda.device_array((0, 0, 3), stream=stream)

    # Run each kernel for about 0.1 s to stay below the display watchdog limit
    t0 = 0
    n_steps = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Grid size", module="numba_cuda_mlir")
        while t0 < gradient.shape[1]:
            t1 = min(t0 + n_steps, t0 + n_traj, gradient.shape[1])
            start = time.perf_counter()
            kernel[gs, bs, stream](
                d_positions,
                d_trajectories,
                d_gradient,
                d_active,
                d_phases,
                d_iter_exc,
                seed,
                t0,
                t1,
                step_l,
                args,
            )
            stream.synchronize()
            duration = time.perf_counter() - start
            n_steps = max(1, min(2 * n_steps, int(n_steps * 0.1 / duration)))
            if traj:
                d_trajectories[: t1 - t0].copy_to_host(
                    trajectories[t0:t1], stream=stream
                )
            if not quiet:
                sys.stdout.write(f"\r{np.round((t1 / gradient.shape[1]) * 100, 1)}%")
                sys.stdout.flush()
            t0 = t1

        # Reuse the phases when each thread handles one walker.
        n_threads = n_walkers if all_signals else min(n_walkers, 2**15)
        d_signals = d_phases
        if n_threads < n_walkers:
            d_signals = cuda.device_array((gradient.shape[0], n_threads), stream=stream)
        _cuda_signals[math.ceil(n_threads / bs), bs, stream](
            d_phases, d_iter_exc, d_signals, all_signals
        )

    iter_exc = d_iter_exc.copy_to_host(stream=stream)
    signals = d_signals.copy_to_host(stream=stream)
    if final_pos:
        positions = d_positions.copy_to_host(stream=stream)
    stream.synchronize()
    if traj:
        trajectories.flush()
    if np.any(iter_exc):
        warnings.warn(
            "Maximum number of collisions in one time step was exceeded "
            f"for {np.count_nonzero(iter_exc)} walkers.",
            RuntimeWarning,
            stacklevel=2,
        )

    if not all_signals:
        signals = signals.sum(axis=1)
    if not quiet:
        sys.stdout.write("\rSimulation finished\n")
        sys.stdout.flush()
    if final_pos:
        return signals, positions
    return signals
