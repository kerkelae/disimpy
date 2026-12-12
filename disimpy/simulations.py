"""Simulate diffusion-weighted MR signals with random walks on a GPU."""

import math
import os
import sys
import time
import warnings

import numba
import numpy as np
from numba_cuda_mlir import cuda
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
    """Return a random number in (0, 1) from two random 32-bit integers."""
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


@numba.jit(nopython=True)
def _set_seed(seed):
    """Set the pseudorandom number generator seed for compiled functions."""
    np.random.seed(seed)


@numba.jit(nopython=True)
def _fill_circle(n, radius):
    """Sample `n` positions from a uniform distribution in a circle."""
    i = 0
    filled = False
    points = np.zeros((n, 2))
    while not filled:
        p = (np.random.random(2) - 0.5) * 2 * radius
        if np.linalg.norm(p) < radius:
            points[i] = p
            i += 1
            if i == n:
                filled = True
    return points


@numba.jit(nopython=True)
def _fill_sphere(n, radius):
    """Sample `n` positions from a uniform distribution in a sphere."""
    i = 0
    filled = False
    points = np.zeros((n, 3))
    while not filled:
        p = (np.random.random(3) - 0.5) * 2 * radius
        if np.linalg.norm(p) < radius:
            points[i] = p
            i += 1
            if i == n:
                filled = True
    return points


@numba.jit(nopython=True)
def _fill_ellipsoid(n, semiaxes):
    """Sample `n` positions from a uniform distribution in an ellipsoid."""
    filled = False
    points = np.zeros((n, 3))
    i = 0
    while not filled:
        p = (np.random.random(3) - 0.5) * 2 * semiaxes
        if np.sum((p / semiaxes) ** 2) < 1:
            points[i] = p
            i += 1
            if i == n:
                filled = True
    return points


def _initial_positions_cylinder(n_walkers, radius, R):
    """Sample initial positions in a cylinder. `R` rotates from the cylinder frame
    to the lab frame."""
    positions = np.zeros((n_walkers, 3))
    positions[:, 1:3] = _fill_circle(n_walkers, radius)
    positions = np.matmul(R, positions.T).T
    return positions


def _initial_positions_ellipsoid(n_walkers, semiaxes, R):
    """Sample initial positions in an ellipsoid. `R` rotates from the ellipsoid
    frame to the lab frame."""
    positions = _fill_ellipsoid(n_walkers, semiaxes)
    positions = np.matmul(R, positions.T).T
    return positions


@cuda.jit()
def _cuda_fill_mesh(
    points,
    seed,
    n_round,
    intra,
    vertices,
    faces,
    voxel_size,
    triangle_indices,
    subvoxel_indices,
    xs,
    ys,
    zs,
    n_sv,
    n_membrane,
):
    """Kernel function for sampling positions inside or outside a mesh."""

    thread_id = cuda.grid(1)
    if thread_id >= points.shape[0] or points[thread_id, 0] != math.inf:
        return

    point = cuda.local.array(3, float64)
    a, b, c, d = _philox(thread_id, n_round, 0, 1, seed)
    point[0] = _uniform(a, b) * voxel_size[0]
    point[1] = _uniform(c, d) * voxel_size[1]
    a, b, c, d = _philox(thread_id, n_round, 1, 1, seed)
    point[2] = _uniform(a, b) * voxel_size[2]
    ray = cuda.local.array(3, float64)
    ray[0] = 1.0
    ray[1] = 0.0
    ray[2] = 0.0

    # Find the subvoxels the ray intersects
    lls = cuda.local.array(3, int64)
    uls = cuda.local.array(3, int64)
    lls[0] = _ll_subvoxel_overlap(xs, point[0], point[0] + ray[0])
    lls[1] = _ll_subvoxel_overlap(ys, point[1], point[1] + ray[1])
    lls[2] = _ll_subvoxel_overlap(zs, point[2], point[2] + ray[2])
    uls[0] = _ul_subvoxel_overlap(xs, point[0], point[0] + ray[0])
    uls[1] = _ul_subvoxel_overlap(ys, point[1], point[1] + ray[1])
    uls[2] = _ul_subvoxel_overlap(zs, point[2], point[2] + ray[2])

    # Count the intersections with the mesh triangles. Count each intersection
    # only in the subvoxel that contains it, because a triangle can be in more
    # than one subvoxel.
    n_intersections = 0
    triangle = cuda.local.array((3, 3), float64)
    for x in range(lls[0], uls[0]):
        for y in range(lls[1], uls[1]):
            for z in range(lls[2], uls[2]):
                sv = int(x * n_sv[1] * n_sv[2] + y * n_sv[2] + z)
                for i in range(subvoxel_indices[sv, 0], subvoxel_indices[sv, 1]):
                    if triangle_indices[i] >= n_membrane:
                        continue
                    _cuda_get_triangle(triangle_indices[i], vertices, faces, triangle)
                    d = _cuda_ray_triangle_intersection_check(triangle, point, ray)
                    if d > 0:
                        x_i = point[0] + d
                        if x_i >= xs[x] and (x_i < xs[x + 1] or x == len(xs) - 2):
                            n_intersections += 1

    if intra:
        if n_intersections % 2 == 1:  # Point is inside the surface
            for i in range(3):
                points[thread_id, i] = point[i]
    else:
        if n_intersections % 2 == 0:  # Point is outside the surface
            for i in range(3):
                points[thread_id, i] = point[i]


def _fill_mesh(n_points, substrate, intra, seed, cuda_bs=128):
    """Sample `n_points` positions inside or outside the surface of a mesh."""
    bs = cuda_bs
    gs = int(math.ceil(float(n_points) / bs))
    stream = cuda.stream()

    d_vertices = cuda.to_device(substrate.vertices, stream=stream)
    d_faces = cuda.to_device(substrate.faces, stream=stream)
    d_subvoxel_indices = cuda.to_device(substrate.subvoxel_indices, stream=stream)
    d_triangle_indices = cuda.to_device(substrate.triangle_indices, stream=stream)
    d_voxel_size = cuda.to_device(substrate.voxel_size, stream=stream)
    d_xs = cuda.to_device(substrate.xs, stream=stream)
    d_ys = cuda.to_device(substrate.ys, stream=stream)
    d_zs = cuda.to_device(substrate.zs, stream=stream)
    d_n_sv = cuda.to_device(substrate.n_sv, stream=stream)
    points_sampled = False
    points = np.array([])
    n_round = 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Grid size", module="numba_cuda_mlir")
        while not points_sampled:
            new_points = np.ones((n_points, 3)).astype(np.float64) * math.inf
            d_points = cuda.to_device(new_points, stream=stream)
            _cuda_fill_mesh[gs, bs, stream](
                d_points,
                seed,
                n_round,
                intra,
                d_vertices,
                d_faces,
                d_voxel_size,
                d_triangle_indices,
                d_subvoxel_indices,
                d_xs,
                d_ys,
                d_zs,
                d_n_sv,
                len(substrate.faces) - (0 if substrate.periodic else 12),
            )
            stream.synchronize()
            new_points = d_points.copy_to_host(stream=stream)
            if len(points) == 0:
                points = new_points[~np.isinf(new_points)[:, 0]]
            else:
                points = np.vstack((points, new_points[~np.isinf(new_points)[:, 0]]))
            if points.shape[0] >= n_points:
                points_sampled = True
            n_round += 1
    return points[0:n_points]


@cuda.jit(device=True)
def _ll_subvoxel_overlap(xs, x1, x2):
    """Return the index of the first subvoxel that overlaps [x1, x2]."""
    xmin = min(x1, x2)
    if xmin <= xs[0]:
        return 0
    elif xmin >= xs[-1]:
        ll = len(xs) - 1
        return ll
    else:
        for i in range(len(xs)):
            if xs[i] > xmin:
                ll = i - 1
                return ll
        ll = 0
        return ll


@cuda.jit(device=True)
def _ul_subvoxel_overlap(xs, x1, x2):
    """Return the index after the last subvoxel that overlaps [x1, x2]."""
    xmax = max(x1, x2)
    if xmax >= xs[-1]:
        return len(xs) - 1
    elif xmax <= xs[0]:
        ul = 0
        return ul
    else:
        for i in range(len(xs)):
            if not xs[i] < xmax:
                ul = i
                return ul
        ul = len(xs) - 1
        return ul


@cuda.jit(device=True)
def _ll_subvoxel_overlap_periodic(xs, x1, x2):
    """Return the first subvoxel index for [x1, x2] in a periodic voxel."""
    xmin = min(x1, x2)
    voxel_size = abs(xs[-1] - xs[0])
    n = math.floor(xmin / voxel_size)  # How many voxel widths to shift
    xmin_shifted = xmin - n * voxel_size
    ll_shifted = _ll_subvoxel_overlap(xs, xmin_shifted, xmin_shifted)
    ll = ll_shifted + n * (len(xs) - 1)
    return ll


@cuda.jit(device=True)
def _ul_subvoxel_overlap_periodic(xs, x1, x2):
    """Return the last subvoxel index + 1 for [x1, x2] in a periodic voxel."""
    xmax = max(x1, x2)
    voxel_size = abs(xs[-1] - xs[0])
    n = math.floor(xmax / voxel_size)  # How many voxel widths to shift
    xmax_shifted = xmax - n * voxel_size
    ul_shifted = _ul_subvoxel_overlap(xs, xmax_shifted, xmax_shifted)
    ul = ul_shifted + n * (len(xs) - 1)
    return ul


# Number of time points whose positions a kernel keeps for one phase update
_N_BUFFER = 16


@cuda.jit(device=True)
def _cuda_update_phases(phases, gradient, active, buffer, walker, t0, t1, dt):
    """Add the phases at time points `t0` to `t1 - 1` (trapezoidal rule)."""
    for m in range(gradient.shape[0]):
        phase = phases[m, walker] if t0 > 0 else 0.0
        for t in range(t0, t1):
            if active[t]:
                w = 0.5 if t == 0 or t == gradient.shape[1] - 1 else 1.0
                phase += (
                    w
                    * GAMMA
                    * dt
                    * (
                        (gradient[m, t, 0] * buffer[t - t0, 0])
                        + (gradient[m, t, 1] * buffer[t - t0, 1])
                        + (gradient[m, t, 2] * buffer[t - t0, 2])
                    )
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
        dt,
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
            _cuda_update_phases(phases, gradient, active, buffer, walker, c0, c1, dt)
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
    """Take one step in a sphere. Return True after `max_iter` collisions."""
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
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return check_intersection and iter_idx > max_iter


@cuda.jit(device=True)
def _cuda_step_cylinder(r0, step, step_l, seed, walker, t, args):
    """Take one step in a cylinder. Return True after `max_iter` collisions."""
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
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return check_intersection and iter_idx > max_iter


@cuda.jit(device=True)
def _cuda_step_ellipsoid(r0, step, step_l, seed, walker, t, args):
    """Take one step in an ellipsoid. Return True after `max_iter` collisions."""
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
    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return check_intersection and iter_idx > max_iter


@cuda.jit(device=True)
def _cuda_step_mesh(r0, step, step_l, seed, walker, t, args):
    """Take one step in a mesh. Return True after `max_iter` collisions."""
    # Triangles from `n_membrane` are the boundaries of the voxel
    (
        vertices,
        faces,
        xs,
        ys,
        zs,
        subvoxel_indices,
        triangle_indices,
        max_iter,
        n_sv,
        epsilon,
        perm_prob,
        n_membrane,
    ) = args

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

        # Find the relevant subvoxels for this step
        lls[0] = _ll_subvoxel_overlap_periodic(xs, r0[0], r0[0] + step[0] * step_l)
        lls[1] = _ll_subvoxel_overlap_periodic(ys, r0[1], r0[1] + step[1] * step_l)
        lls[2] = _ll_subvoxel_overlap_periodic(zs, r0[2], r0[2] + step[2] * step_l)
        uls[0] = _ul_subvoxel_overlap_periodic(xs, r0[0], r0[0] + step[0] * step_l)
        uls[1] = _ul_subvoxel_overlap_periodic(ys, r0[1], r0[1] + step[1] * step_l)
        uls[2] = _ul_subvoxel_overlap_periodic(zs, r0[2], r0[2] + step[2] * step_l)

        # Loop over subvoxels and find the closest triangle
        for x in range(lls[0], uls[0]):
            # Check if subvoxel is outside the simulated voxel
            if x < 0 or x > len(xs) - 2:
                shift_n = math.floor(x / (len(xs) - 1))
                x -= shift_n * (len(xs) - 1)
                shifts[0] = shift_n * xs[-1]
            else:
                shifts[0] = 0

            for y in range(lls[1], uls[1]):
                # Check if subvoxel is outside the simulated voxel
                if y < 0 or y > len(ys) - 2:
                    shift_n = math.floor(y / (len(ys) - 1))
                    y -= shift_n * (len(ys) - 1)
                    shifts[1] = shift_n * ys[-1]
                else:
                    shifts[1] = 0

                for z in range(lls[2], uls[2]):
                    # Check if subvoxel is outside the simulated voxel
                    if z < 0 or z > len(zs) - 2:
                        shift_n = math.floor(z / (len(zs) - 1))
                        z -= shift_n * (len(zs) - 1)
                        shifts[2] = shift_n * zs[-1]
                    else:
                        shifts[2] = 0

                    # Find the corresponding subvoxel in the simulated voxel
                    sv = int(x * n_sv[1] * n_sv[2] + y * n_sv[2] + z)

                    for i in range(3):  # Move walker to the simulated voxel
                        temp_r0[i] = r0[i] - shifts[i]

                    # Loop over the triangles in this subvoxel
                    for i in range(subvoxel_indices[sv, 0], subvoxel_indices[sv, 1]):
                        _cuda_get_triangle(
                            triangle_indices[i], vertices, faces, triangle
                        )
                        d = _cuda_ray_triangle_intersection_check(
                            triangle, temp_r0, step
                        )
                        if d > 0 and d < min_d:
                            closest_triangle_index = triangle_indices[i]
                            min_d = d

        # Check if step intersects with the closest triangle
        if min_d > step_l:
            check_intersection = False
        else:
            _cuda_get_triangle(closest_triangle_index, vertices, faces, triangle)
            _cuda_triangle_normal(triangle, normal)
            a, b, _, _ = _philox(walker, t, iter_idx, 0, seed)
            if closest_triangle_index >= n_membrane or perm_prob < _uniform(a, b):
                _cuda_reflection(r0, step, min_d, normal, epsilon)
            else:
                _cuda_crossing(r0, step, min_d, normal, epsilon)
            step_l -= min_d

    for i in range(3):
        r0[i] = r0[i] + step[i] * step_l
    return check_intersection and iter_idx > max_iter


@cuda.jit()
def _cuda_signals(phases, iter_exc, partial_sums):
    """Replace the phases with the signals and add them to `partial_sums`."""
    thread_id = cuda.grid(1)
    if thread_id >= partial_sums.shape[1]:
        return
    for m in range(phases.shape[0]):
        partial_sum = 0.0
        for i in range(thread_id, phases.shape[1], partial_sums.shape[1]):
            signal = math.nan if iter_exc[i] else math.cos(phases[m, i])
            phases[m, i] = signal
            if not math.isnan(signal):
                partial_sum += signal
        partial_sums[m, thread_id] = partial_sum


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
        Data of any shape.
    sigma : float
        Standard deviation of the noise in the real and the imaginary channel.
    seed : int, optional
        Seed of the random number generator. If None, the seed is random.

    Returns
    -------
    noisy_data : numpy.ndarray
        Data with noise, with the shape of `data`.
    """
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
    https://disimpy.readthedocs.io/en/latest/tutorial.html.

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
        Number of threads in a CUDA block, from 1 to 1024.
    max_iter : int, optional
        Maximum number of collisions of a walker in one time step.
        The signal of a walker that exceeds it is NaN, and the sum does not
        include it.
    epsilon : float, optional
        Distance in m from the surface at which a walker is put after a
        collision.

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
            "https://disimpy.readthedocs.io/en/latest/installation.html."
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
    np.random.seed(seed)
    _set_seed(seed)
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
        positions = _initial_positions_cylinder(
            n_walkers, substrate.radius, substrate.R
        )
        kernel = _cuda_kernel_cylinder
        args = (
            substrate.radius,
            cuda.to_device(substrate.R, stream=stream),
            cuda.to_device(substrate.R.T, stream=stream),
            max_iter,
            epsilon,
        )

    elif substrate.type == "sphere":
        positions = _fill_sphere(n_walkers, substrate.radius)
        kernel = _cuda_kernel_sphere
        args = (substrate.radius, max_iter, epsilon)

    elif substrate.type == "ellipsoid":
        positions = _initial_positions_ellipsoid(
            n_walkers, substrate.semiaxes, substrate.R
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
        if isinstance(substrate.init_pos, np.ndarray):
            if n_walkers != len(substrate.init_pos):
                raise ValueError(
                    "`n_walkers` must be equal to the number of initial positions."
                )
            positions = substrate.init_pos
        else:
            if not quiet:
                print("Calculating initial positions")
            if substrate.init_pos == "uniform":
                positions = np.random.random((n_walkers, 3)) * substrate.voxel_size
            elif substrate.init_pos == "intra":
                positions = _fill_mesh(n_walkers, substrate, True, seed)
            else:
                positions = _fill_mesh(n_walkers, substrate, False, seed)
            if not quiet:
                print("Finished calculating initial positions")
        if not substrate.periodic:
            if np.any((positions < 0) | (positions > substrate.voxel_size)):
                raise ValueError("The initial positions must be in the voxel.")
            # The collision check does not detect a boundary at distance 0
            positions = np.clip(positions, epsilon, substrate.voxel_size - epsilon)
        kernel = _cuda_kernel_mesh
        args = (
            cuda.to_device(substrate.vertices, stream=stream),
            cuda.to_device(substrate.faces, stream=stream),
            cuda.to_device(substrate.xs, stream=stream),
            cuda.to_device(substrate.ys, stream=stream),
            cuda.to_device(substrate.zs, stream=stream),
            cuda.to_device(substrate.subvoxel_indices, stream=stream),
            cuda.to_device(substrate.triangle_indices, stream=stream),
            max_iter,
            cuda.to_device(substrate.n_sv, stream=stream),
            epsilon,
            substrate.perm_prob,
            len(substrate.faces) - (0 if substrate.periodic else 12),
        )

    else:
        raise ValueError(f"`substrate` has an unknown type ({substrate.type}).")

    # Run the simulation
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    d_positions = cuda.to_device(positions, stream=stream)
    d_gradient = cuda.to_device(gradient, stream=stream)
    d_phases = cuda.device_array((gradient.shape[0], n_walkers), stream=stream)
    # Skip the time points at which all gradients are zero
    d_active = cuda.to_device(np.any(gradient != 0, axis=(0, 2)), stream=stream)
    if traj:
        trajectories = np.lib.format.open_memmap(
            traj, "w+", np.float64, (gradient.shape[1], n_walkers, 3)
        )
        # Keep the trajectories of at most 256 MiB on the GPU
        n_traj = max(1, 2**28 // (n_walkers * 3 * 8))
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
                dt,
                args,
            )
            stream.synchronize()
            duration = time.perf_counter() - start
            n_steps = max(1, min(2 * n_steps, int(n_steps * 0.1 / duration)))
            if traj:
                trajectories[t0:t1] = d_trajectories[: t1 - t0].copy_to_host(
                    stream=stream
                )
            if not quiet:
                sys.stdout.write(f"\r{np.round((t1 / gradient.shape[1]) * 100, 1)}%")
                sys.stdout.flush()
            t0 = t1

        # Each thread sums the signals of every `n_threads`-th walker
        n_threads = min(n_walkers, 2**15)
        d_partial_sums = cuda.device_array(
            (gradient.shape[0], n_threads), stream=stream
        )
        _cuda_signals[math.ceil(n_threads / bs), bs, stream](
            d_phases, d_iter_exc, d_partial_sums
        )
        stream.synchronize()

    if traj:
        trajectories.flush()

    # Check if the intersection algorithm iteration limit was exceeded
    iter_exc = d_iter_exc.copy_to_host(stream=stream)
    if np.any(iter_exc):
        warnings.warn(
            "Maximum number of iterations was exceeded in the intersection "
            + f"check algorithm for walkers {np.where(iter_exc)[0]}",
            RuntimeWarning,
            stacklevel=2,
        )

    if all_signals:
        signals = d_phases.copy_to_host(stream=stream)
    else:
        signals = d_partial_sums.copy_to_host(stream=stream).sum(axis=1)
    if not quiet:
        sys.stdout.write("\rSimulation finished\n")
        sys.stdout.flush()
    if final_pos:
        positions = d_positions.copy_to_host(stream=stream)
        return signals, positions
    else:
        return signals
