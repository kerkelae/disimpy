"""This module contains tests of the simulations module."""

import math
import warnings
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import float64
from scipy.stats import chi2_contingency, kstest

from disimpy import gradients, simulations, substrates, utils

DATA = Path(__file__).parent / "data"


SEED = 123


def test__cuda_dot_product():
    @cuda.jit()
    def test_kernel(a, b, dp):
        thread_id = cuda.grid(1)
        if thread_id >= a.shape[0]:
            return
        dp[thread_id] = simulations._cuda_dot_product(a[thread_id, :], b[thread_id, :])

    np.random.seed(SEED)
    for _ in range(100):
        a = (np.random.random(3) - 0.5)[np.newaxis, :]
        b = (np.random.random(3) - 0.5)[np.newaxis, :]
        dp = np.zeros(1)
        stream = cuda.stream()
        test_kernel[1, 128, stream](a, b, dp)
        stream.synchronize()
        npt.assert_almost_equal(dp[0], np.dot(a[0], b[0]))


def test__cuda_cross_product():
    @cuda.jit()
    def test_kernel(a, b, cp):
        thread_id = cuda.grid(1)
        if thread_id >= a.shape[0]:
            return
        simulations._cuda_cross_product(
            a[thread_id, :], b[thread_id, :], cp[thread_id, :]
        )

    np.random.seed(SEED)
    for _ in range(100):
        a = (np.random.random(3) - 0.5)[np.newaxis, :]
        b = (np.random.random(3) - 0.5)[np.newaxis, :]
        cp = np.zeros(3)[np.newaxis, :]
        stream = cuda.stream()
        test_kernel[1, 128, stream](a, b, cp)
        stream.synchronize()
        npt.assert_almost_equal(cp[0], np.cross(a[0], b[0]))


def test__cuda_normalise_vector():
    @cuda.jit()
    def test_kernel(a):
        thread_id = cuda.grid(1)
        if thread_id >= a.shape[0]:
            return
        simulations._cuda_normalise_vector(a[thread_id, :])

    np.random.seed(SEED)
    for _ in range(100):
        a = (np.random.random(3) - 0.5)[np.newaxis, :]
        desired_a = a / np.linalg.norm(a)
        stream = cuda.stream()
        test_kernel[1, 128, stream](a)
        stream.synchronize()
        npt.assert_almost_equal(a, desired_a)


def test__cuda_triangle_normal():
    @cuda.jit()
    def test_kernel(triangle, normal):
        thread_id = cuda.grid(1)
        if thread_id >= triangle.shape[0]:
            return
        simulations._cuda_triangle_normal(triangle[thread_id, :], normal[thread_id, :])

    np.random.seed(SEED)
    for _ in range(100):
        triangle = (np.random.random((3, 3)) - 0.5)[np.newaxis, :]
        desired = np.cross(
            triangle[0, 0] - triangle[0, 1], triangle[0, 0] - triangle[0, 2]
        )
        desired /= np.linalg.norm(desired)
        desired = desired[np.newaxis, :]
        normal = np.zeros(3)[np.newaxis, :]
        stream = cuda.stream()
        test_kernel[1, 128, stream](triangle, normal)
        stream.synchronize()
        npt.assert_almost_equal(normal, desired)


def test__philox():
    @cuda.jit()
    def test_kernel(counters, seed, out):
        thread_id = cuda.grid(1)
        if thread_id >= counters.shape[0]:
            return
        c = counters[thread_id]
        out[thread_id, 0], out[thread_id, 1], out[thread_id, 2], out[thread_id, 3] = (
            simulations._philox(c[0], c[1], c[2], c[3], seed)
        )

    # Known-answer tests of the Random123 library
    for counter, seed, desired in [
        ([0, 0, 0, 0], 0, [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]),
        (
            [0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344],
            0x299F31D0A4093822,
            [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1],
        ),
    ]:
        out = np.zeros((1, 4), dtype=np.uint32)
        test_kernel[1, 32](np.array([counter], dtype=np.uint32), seed, out)
        npt.assert_equal(out[0], np.array(desired, dtype=np.uint32))


def test__uniform():
    @cuda.jit()
    def test_kernel(seed, out):
        thread_id = cuda.grid(1)
        if thread_id >= out.shape[0]:
            return
        a, b, _, _ = simulations._philox(thread_id, 0, 0, 0, seed)
        out[thread_id] = simulations._uniform(a, b)

    n = int(1e6)
    out = np.zeros(n)
    test_kernel[math.ceil(n / 128), 128](SEED, out)
    npt.assert_equal(np.all((out > 0) & (out < 1)), True)
    npt.assert_almost_equal(np.mean(out), 1 / 2, 3)
    npt.assert_almost_equal(np.var(out), 1 / 12, 3)
    _, p = kstest(out, "uniform")
    npt.assert_equal(p > 1e-3, True)


def test__cuda_random_step():
    @cuda.jit()
    def test_kernel(steps, seed, t):
        thread_id = cuda.grid(1)
        if thread_id >= steps.shape[0]:
            return
        simulations._cuda_random_step(steps[thread_id, :], seed, thread_id, t)

    N = int(1e5)
    steps = np.zeros((4, N, 3))
    for i, (seed, t, block_size) in enumerate(
        [(1, 0, 128), (1, 0, 64), (12, 0, 128), (1, 1, 128)]
    ):
        grid_size = int(math.ceil(N / block_size))
        test_kernel[grid_size, block_size](steps[i], seed, t)
    npt.assert_equal(steps[0], steps[1])
    npt.assert_equal(np.all(steps[0] != steps[2]), True)
    npt.assert_equal(np.all(steps[0] != steps[3]), True)
    npt.assert_almost_equal(np.linalg.norm(steps, axis=2), np.ones((4, N)))
    npt.assert_almost_equal(np.mean(steps, axis=1), np.zeros((4, 3)), 2)
    npt.assert_almost_equal(
        np.mean(steps[..., :, None] * steps[..., None, :], axis=1),
        np.tile(np.eye(3) / 3, (4, 1, 1)),
        2,
    )
    for i in range(3):
        _, p = kstest((steps[0, :, i] + 1) / 2, "uniform")
        npt.assert_equal(p > 1e-3, True)


def test__cuda_mat_mul():
    @cuda.jit()
    def test_kernel(R, a):
        thread_id = cuda.grid(1)
        if thread_id >= a.shape[0]:
            return
        simulations._cuda_mat_mul(R, a[thread_id, :])

    for _ in range(100):
        v = (np.random.random(3) - 0.5)[np.newaxis, :]
        R = np.random.random((3, 3)) - 0.5
        desired_v = np.matmul(R, v[0])
        stream = cuda.stream()
        test_kernel[1, 256, stream](R, v)
        stream.synchronize()
        npt.assert_almost_equal(v[0], desired_v)


def test__cuda_line_circle_intersection():
    @cuda.jit()
    def test_kernel(d, r0, step, radius):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        d[thread_id] = simulations._cuda_line_circle_intersection(
            r0[thread_id, :], step, radius
        )

    d = np.zeros(1)
    r0 = np.array([-0.1, -0.1])[np.newaxis, :]
    step = np.array([1.0, 1])
    step /= np.linalg.norm(step)
    radius = 1.0
    stream = cuda.stream()
    test_kernel[1, 256, stream](d, r0, step, radius)
    stream.synchronize()
    npt.assert_almost_equal(d[0], 1.1414213562373097)


def test__cuda_line_sphere_intersection():
    @cuda.jit()
    def test_kernel(d, r0, step, radius):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        d[thread_id] = simulations._cuda_line_sphere_intersection(
            r0[thread_id, :], step, radius
        )

    d = np.zeros(1)
    r0 = np.array([-0.1, -0.1, 0])[np.newaxis, :]
    step = np.array([1.0, 1, 0])
    step /= np.linalg.norm(step)
    radius = 1.0
    stream = cuda.stream()
    test_kernel[1, 256, stream](d, r0, step, radius)
    stream.synchronize()
    npt.assert_almost_equal(d[0], 1.1414213562373097)


def test__cuda_line_ellipsoid_intersection():
    @cuda.jit()
    def test_kernel(d, r0, step, semiaxes):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        d[thread_id] = simulations._cuda_line_ellipsoid_intersection(
            r0[thread_id, :], step, semiaxes
        )

    d = np.zeros(1)
    r0 = np.array([-0.1, -0.1, 0])[np.newaxis, :]
    step = np.array([1.0, 1, 0])
    step /= np.linalg.norm(step)
    semiaxes = np.array([1.0, 1.0, 1.0])
    stream = cuda.stream()
    test_kernel[1, 256, stream](d, r0, step, semiaxes)
    stream.synchronize()
    npt.assert_almost_equal(d[0], 1.1414213562373097)


def test__cuda_ray_triangle_intersection_check():
    @cuda.jit()
    def test_kernel(ds, triangle, r0s, steps):
        thread_id = cuda.grid(1)
        if thread_id >= ds.shape[0]:
            return
        ds[thread_id, 0] = simulations._cuda_ray_triangle_intersection_check(
            triangle, r0s[thread_id, :], steps[thread_id, :]
        )

    triangle = np.array([[2.0, 0, 0], [0, 2.0, 0], [0.0, 0, 0]])
    r0s = np.array(
        [
            [0.1, 0.1, 1.0],
            [0.1, 0.1, 1.0],
            [0.1, 0.1, 1.0],
            [0.1, 0.1, 1.0],
            [10, 10, 0],
        ]
    )
    steps = np.array(
        [[0, 0, -1.0], [0, 0, 1], [0, 0, -0.1], [1.0, 1.0, 0], [0, 0, 1.0]]
    )
    ds = np.zeros((5, 1))
    stream = cuda.stream()
    test_kernel[1, 256, stream](ds, triangle, r0s, steps)
    stream.synchronize()
    npt.assert_almost_equal(ds, np.array([[1, -1, 10, np.nan, np.nan]]).T)


def test__cuda_reflection():
    @cuda.jit()
    def test_kernel(r0, step, d, normal, epsilon):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        simulations._cuda_reflection(
            r0[thread_id, :],
            step[thread_id, :],
            d,
            normal[thread_id, :],
            epsilon,
        )

    r0 = np.array([0.0, 0.0, 0.0])[np.newaxis, :]
    step = np.array([0.0, 0.0, 1.0])[np.newaxis, :]
    d = 0.5
    normal = np.array([0.0, 1.0, 1.0])[np.newaxis, :]
    normal /= np.linalg.norm(normal)
    stream = cuda.stream()
    test_kernel[1, 128, stream](r0, step, d, normal, 0.0)
    stream.synchronize()
    npt.assert_almost_equal(step, np.array([[0.0, -1.0, 0.0]]))
    npt.assert_almost_equal(r0, np.array([[0.0, 0.0, 0.5]]))

    r0 = np.array([0.0, 0.0, 0.0])[np.newaxis, :]
    step = np.array([0.0, 0.0, 1.0])[np.newaxis, :]
    stream = cuda.stream()
    test_kernel[1, 128, stream](r0, step, d, normal, 0.5)
    stream.synchronize()
    npt.assert_almost_equal(step, np.array([[0.0, -1.0, 0.0]]))
    npt.assert_almost_equal(r0, np.array([[0.0, 0.0, 0.5]] + normal * 0.5))

    @cuda.jit()
    def test_kernel(triangle, r0, step, step_l, epsilon):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        r0 = r0[thread_id]
        step = step[thread_id]
        triangle = triangle[thread_id]
        d = simulations._cuda_ray_triangle_intersection_check(triangle, r0, step)
        if d > 0 and d < step_l:
            normal = cuda.local.array(3, float64)
            simulations._cuda_triangle_normal(triangle, normal)
            simulations._cuda_reflection(r0, step, d, normal, epsilon)

    triangle = np.zeros((3, 3))
    triangle[1, 0] = 1
    triangle[2, 1] = 1
    triangle = triangle[np.newaxis, ...]
    r0 = np.array([0, 0, 0.5])[np.newaxis, ...]
    step = np.array([0, 0, -1.0])[np.newaxis, ...]
    d = 0.5
    step_l = 1.0
    epsilon = 1e-10
    stream = cuda.stream()
    test_kernel[1, 128, stream](triangle, r0, step, step_l, epsilon)
    stream.synchronize()
    npt.assert_almost_equal(step, np.array([[0.0, 0.0, 1.0]]))
    npt.assert_almost_equal(r0, np.array([[0.0, 0.0, epsilon]]))


def test__cuda_crossing():

    @cuda.jit()
    def test_kernel(triangle, r0, step, step_l, epsilon):
        thread_id = cuda.grid(1)
        if thread_id >= r0.shape[0]:
            return
        r0 = r0[thread_id]
        step = step[thread_id]
        triangle = triangle[thread_id]
        d = simulations._cuda_ray_triangle_intersection_check(triangle, r0, step)
        if d > 0 and d < step_l:
            normal = cuda.local.array(3, float64)
            simulations._cuda_triangle_normal(triangle, normal)
            simulations._cuda_crossing(r0, step, d, normal, epsilon)

    triangle = np.zeros((1, 3, 3))
    triangle[:, 0, 2] = 1
    triangle[:, 1, 0] = 1
    triangle[:, 1, 2] = 1
    triangle[:, 2, 1] = 1
    triangle[:, 2, 2] = 1
    r0 = np.array([0, 0, 0])[np.newaxis, ...]
    step = np.array([0, 0, 1])[np.newaxis, ...]
    step_l = 2
    epsilon = 1e-10
    stream = cuda.stream()
    test_kernel[1, 128, stream](triangle, r0, step, step_l, epsilon)
    stream.synchronize()
    npt.assert_almost_equal(r0, np.array([[0.0, 0, 1 + epsilon]]))


def test__cuda_step_sphere():
    # From the centre of a unit sphere along x, a step of length 2.5 has one
    # collision and a step of length 3.5 has two
    @cuda.jit()
    def test_kernel(step_ls, max_iters, exceeded, positions):
        thread_id = cuda.grid(1)
        if thread_id >= step_ls.shape[0]:
            return
        r0 = cuda.local.array(3, float64)
        step = cuda.local.array(3, float64)
        for i in range(3):
            r0[i] = 0.0
            step[i] = 0.0
        step[0] = 1.0
        args = (1.0, max_iters[thread_id], 1e-13)
        exceeded[thread_id] = simulations._cuda_step_sphere(
            r0, step, step_ls[thread_id], 0, 0, 0, args
        )
        for i in range(3):
            positions[thread_id, i] = r0[i]

    step_ls = np.array([0.5, 2.5, 3.5, 3.5])
    max_iters = np.array([1, 1, 1, 2])
    exceeded = np.zeros(4, dtype=bool)
    positions = np.zeros((4, 3))
    test_kernel[1, 128](step_ls, max_iters, exceeded, positions)
    npt.assert_equal(exceeded, [False, False, True, False])
    npt.assert_allclose(positions[:, 0], [0.5, -0.5, -1, -0.5], atol=1e-9)


def test__fill_ellipsoid():
    # In the ellipsoid frame, u = r / semiaxes is uniform in the unit ball, so
    # |u|^3 and the components of u / |u| are uniform
    semiaxes = np.array([10e-6, 2e-6, 5e-6])
    R = utils.vec2vec_rotmat(np.array([1.0, 0, 0]), np.array([1.0, 1, 1]) / 3**0.5)
    positions = simulations._fill_ellipsoid(int(1e5), semiaxes, R, SEED)
    u = positions @ R / semiaxes
    norms = np.linalg.norm(u, axis=1)
    npt.assert_equal(np.all(norms < 1), True)
    npt.assert_array_less(1e-3, kstest(norms**3, "uniform").pvalue)
    for i in range(3):
        npt.assert_array_less(1e-3, kstest((u[:, i] / norms + 1) / 2, "uniform").pvalue)
    npt.assert_equal(
        simulations._fill_ellipsoid(int(1e5), semiaxes, R, SEED, cuda_bs=32),
        positions,
    )


def test__fill_ellipsoid_zero_semiaxis():
    # With semiaxes (0, r, r), the positions are uniform in a disc, so the
    # x-coordinate in the substrate frame is zero, and |u|^2 and the angle of u
    # are uniform
    radius = 5e-6
    R = utils.vec2vec_rotmat(np.array([1.0, 0, 0]), np.array([0, 1.0, 1]) / 2**0.5)
    positions = simulations._fill_ellipsoid(
        int(1e5), np.array([0, radius, radius]), R, SEED
    )
    u = positions @ R / radius
    npt.assert_allclose(u[:, 0], 0, atol=1e-12)
    norms = np.linalg.norm(u, axis=1)
    npt.assert_equal(np.all(norms < 1), True)
    npt.assert_array_less(1e-3, kstest(norms**2, "uniform").pvalue)
    angles = (np.arctan2(u[:, 2], u[:, 1]) + np.pi) / (2 * np.pi)
    npt.assert_array_less(1e-3, kstest(angles, "uniform").pvalue)


def test__fill_mesh():
    n_s = int(1e4)
    mesh_path = DATA / "sphere_mesh.npz"
    example_mesh = np.load(mesh_path)
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    for n_sv in [
        np.array([1, 1, 1]),
        np.array([1, 5, 20]),
        np.array([10, 10, 10]),
    ]:
        for periodic in [True, False]:
            for padding in [np.zeros(3), np.zeros(3) + 1e-6]:
                substrate = substrates.mesh(
                    vertices, faces, periodic, padding=padding, n_sv=n_sv
                )
                points = simulations._fill_mesh(n_s, substrate, True, seed=SEED)
                r = (substrate.voxel_size - padding * 2) / 2
                points -= r + padding
                npt.assert_equal(np.max(np.linalg.norm(points, axis=1)) < r, True)
                npt.assert_almost_equal(np.mean(points, axis=0), np.zeros(3))
                points = simulations._fill_mesh(n_s, substrate, False, seed=SEED)
                points -= r + padding
                npt.assert_equal(np.min(np.linalg.norm(points, axis=1)) > 0.9 * r, True)
                npt.assert_almost_equal(np.mean(points, axis=0), np.zeros(3))


def test_mesh_reuse():
    import pickle

    with np.load(DATA / "sphere_mesh.npz") as sphere:
        substrate = substrates.mesh(
            sphere["vertices"], sphere["faces"], False, init_pos="intra", quiet=True
        )
    positions = simulations._fill_mesh(1000, substrate, True, SEED)
    restored = pickle.loads(pickle.dumps(substrate))
    npt.assert_equal(restored._surface_checked, True)
    npt.assert_array_equal(
        simulations._fill_mesh(1000, restored, True, SEED), positions
    )


def test__fill_mesh_surface():
    sphere = np.load(DATA / "sphere_mesh.npz")
    cylinders = np.load(DATA / "cylinder_mesh_open.npz")
    capped = np.load(DATA / "cylinder_mesh_closed.npz")
    v, f = sphere["vertices"], sphere["faces"]
    for vertices, faces, valid in [
        (v, f, True),
        (v, f[1:], False),
        (v[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), True),
        (cylinders["vertices"], cylinders["faces"], True),
        (cylinders["vertices"][:, [1, 2, 0]], cylinders["faces"], True),
        (cylinders["vertices"][:, [2, 0, 1]], cylinders["faces"], False),
        (capped["vertices"][:, [2, 0, 1]], capped["faces"], True),
    ]:
        for periodic in [True, False]:
            substrate = substrates.mesh(vertices, faces, periodic, quiet=True)
            for intra in [True, False]:
                if valid:
                    positions = simulations._fill_mesh(100, substrate, intra, SEED)
                    npt.assert_equal(np.all(np.isfinite(positions)), True)
                else:
                    npt.assert_raises(
                        ValueError, simulations._fill_mesh, 100, substrate, intra, SEED
                    )
    # The space inside a surface that is there twice is empty, and so is the
    # space outside a surface on the voxel boundaries
    box = substrates._aabb_to_mesh(np.zeros(3), np.full(3, 1e-5))
    for vertices, faces, intra in [(v, np.vstack((f, f)), True), (*box, False)]:
        substrate = substrates.mesh(vertices, faces, True, quiet=True)
        simulations._fill_mesh(100, substrate, not intra, SEED)
        npt.assert_raises(
            ValueError, simulations._fill_mesh, 100, substrate, intra, SEED
        )


def test__fill_mesh_uniform():
    # Compare the sampled positions with rejection sampling from the voxel with
    # the same inside test. The positions inside both of two overlapping
    # spheres are outside the surface.
    example_mesh = np.load(DATA / "sphere_mesh.npz")
    vertices = example_mesh["vertices"]
    faces = example_mesh["faces"]
    n_sv = np.array([10, 10, 10])
    rng = np.random.default_rng(SEED)
    for vertices, faces in [
        (vertices, faces),
        (
            np.vstack((vertices, vertices + 3e-6)),
            np.vstack((faces, faces + len(vertices))),
        ),
    ]:
        substrate = substrates.mesh(vertices, faces, True, n_sv=n_sv, quiet=True)
        triangles = substrate.vertices[substrate.faces]
        e_1 = triangles[:, 1] - triangles[:, 0]
        e_2 = triangles[:, 2] - triangles[:, 0]
        p = np.cross([1, 0, 0], e_2)
        det = np.sum(e_1 * p, axis=1)
        points = rng.random((40_000, 3)) * substrate.voxel_size
        s = points[:, np.newaxis] - triangles[:, 0]
        q = np.cross(s, e_1)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.sum(s * p, axis=2) / det
            v = q[:, :, 0] / det
            d = np.sum(e_2 * q, axis=2) / det
            hits = (u >= 0) & (v >= 0) & (u + v <= 1) & (d > 0)
        inside = np.sum(hits, axis=1) % 2 == 1
        for intra in [True, False]:
            positions = simulations._fill_mesh(20_000, substrate, intra, seed=SEED)
            counts = [
                np.bincount(
                    np.ravel_multi_index(
                        np.floor(x / (substrate.voxel_size / n_sv)).astype(int).T, n_sv
                    ),
                    minlength=np.prod(n_sv),
                )
                for x in [positions, points[inside == intra]]
            ]
            counts = np.array(counts)[:, np.any(counts, axis=0)]
            npt.assert_array_less(1e-3, chi2_contingency(counts).pvalue)


def test__fill_mesh_many_intersections():
    # A ray from a point in one of the first slabs crosses more than 1000
    # triangles
    n_slabs = 600
    width = 1e-8
    vertices, faces = [], []
    for k in range(n_slabs):
        v, f = substrates._aabb_to_mesh(
            np.array([2 * k * width, 0, 0]), np.array([(2 * k + 1) * width, 1e-6, 1e-6])
        )
        faces.append(f + 8 * k)
        vertices.append(v)
    substrate = substrates.mesh(
        np.vstack(vertices),
        np.vstack(faces),
        periodic=True,
        padding=np.array([width / 2, 0, 0]),
        n_sv=np.array([20, 1, 1]),
        quiet=True,
    )
    n = int(1e4)
    x = simulations._fill_mesh(n, substrate, True, seed=SEED)[:, 0] - width / 2
    npt.assert_equal(np.all(x % (2 * width) < width), True)
    npt.assert_allclose(np.mean(x < 2 * width * n_slabs / 6), 1 / 6, atol=0.02)
    x = simulations._fill_mesh(n, substrate, False, seed=SEED)[:, 0] - width / 2
    npt.assert_equal(np.all((x % (2 * width) > width) | (x < 0)), True)


def example_gradient():
    T = 80e-3
    gradient = np.zeros((1, 100, 3))
    gradient[0, 1:11, 0] = 1
    gradient[0, -11:-1, 0] = -1
    dt = T / (gradient.shape[1] - 1)
    return gradient, dt


def test_time_grid():
    # The walkers start at time point 0 and take one step between two time
    # points. The phase is the trapezoidal sum over the time points. For walkers
    # that do not hit a surface, the exact signal of this scheme is
    # cos(q_total . r_0) prod_j sinc(l |Q_j|).
    n_walkers = int(1e5)
    diffusivity = 2e-9
    dt = 8e-5
    gradient = np.zeros((2, 5, 3))
    gradient[0, :, 0] = 10 * np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    gradient[1, :, 1] = 10 * np.array([3.0, 0.5, -1.0, 2.0, 1.0])
    mesh = np.load(DATA / "sphere_mesh.npz")
    r_0 = np.array([5e-6, 5e-6, 5e-6])
    substrate = substrates.mesh(
        mesh["vertices"],
        mesh["faces"],
        periodic=True,
        init_pos=np.tile(r_0, (n_walkers, 1)),
    )
    signals = simulations.simulation(
        n_walkers, diffusivity, gradient, dt, substrate, quiet=True, seed=SEED
    )
    w = np.array([0.5, 1, 1, 1, 0.5])[:, np.newaxis]
    step_l = np.sqrt(6 * diffusivity * dt)
    for m in range(2):
        q_total = gradients.GAMMA * dt * np.sum(w * gradient[m], axis=0)
        Q = [
            gradients.GAMMA * dt * np.sum(w[j + 1 :] * gradient[m, j + 1 :], axis=0)
            for j in range(4)
        ]
        desired = np.cos(q_total @ r_0) * np.prod(
            np.sinc(step_l * np.linalg.norm(Q, axis=1) / np.pi)
        )
        npt.assert_allclose(signals[m] / n_walkers, desired, atol=0.015)


def test_mesh_collision_ties():
    @cuda.jit()
    def test_kernel(position, step, length, args):
        simulations._cuda_step_mesh(position, step, length, 0, 0, 0, args)

    # The step ends on the common edge of triangles 1 and 2. Triangle 0
    # in the next periodic copy also meets this edge. Only 1 is normal to x.
    length = 2.0**-16
    vertices = length * np.array(
        [
            [0, 0.5, 0],
            [0, 0.5, 1],
            [0.25, 1, 0.5],
            [1, 0.5, 0],
            [1, 0.5, 1],
            [1, 0, 0.5],
            [0.75, 1, 0.5],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5], [3, 4, 6]])
    mesh = substrates.mesh(vertices, faces, True, n_sv=[2, 1, 1], quiet=True)
    stream = cuda.stream()
    for order in ([0, 1, 2], [0, 2, 1]):
        mesh.triangle_indices[:] = order
        args = (simulations._mesh_args(mesh, stream), mesh.voxel_size, 1, 1e-13, 0.0)
        position = length * np.array([0.75, 0.5, 0.5])
        step = np.array([1.0, 0.0, 0.0])
        test_kernel[1, 1, stream](position, step, length / 4, args)
        stream.synchronize()
        npt.assert_array_equal(step, [-1.0, 0.0, 0.0])


def test_membrane_permeability():
    # Exchange between the two compartments of a periodic voxel that two
    # parallel membranes divide into halves. The fraction of the walkers in
    # the starting compartment is (1 + exp(-8 * permeability * T / L)) / 2.
    D, L, T, permeability = 2e-9, 2e-5, 0.5, 2e-6
    vertices = np.array(
        [
            [x, y, z]
            for x in [L / 4, 3 * L / 4]
            for y, z in [(0, 0), (L, 0), (L, L), (0, L)]
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    substrate = substrates.mesh(
        vertices,
        faces,
        periodic=True,
        padding=[L / 4, 0, 0],
        init_pos="intra",
        permeability=permeability,
        quiet=True,
    )
    n_walkers = int(1e5)
    desired = (1 + np.exp(-8 * permeability * T / L)) / 2
    for n_t in [1001, 4001]:
        _, positions = simulations.simulation(
            n_walkers,
            D,
            np.zeros((1, n_t, 3)),
            T / (n_t - 1),
            substrate,
            final_pos=True,
            quiet=True,
            seed=SEED,
        )
        x = np.mod(positions[:, 0], L)
        actual = np.mean((x > L / 4) & (x < 3 * L / 4))
        npt.assert_allclose(actual, desired, atol=5e-3)


def test_permeable_mesh_voxel_boundaries():
    # The voxel boundaries of a non-periodic mesh are impermeable, also where
    # a permeable membrane is on them
    mesh = np.load(DATA / "sphere_mesh.npz")
    box = substrates._aabb_to_mesh(np.zeros(3), np.full(3, 1e-5))
    gradient, dt = example_gradient()
    for vertices, faces in [(mesh["vertices"], mesh["faces"]), box]:
        substrate = substrates.mesh(
            vertices, faces, periodic=False, permeability=1e6, quiet=True
        )
        with pytest.warns(RuntimeWarning, match="crossing probability"):
            _, positions = simulations.simulation(
                int(1e4),
                2e-9,
                gradient,
                dt,
                substrate,
                final_pos=True,
                quiet=True,
                seed=SEED,
            )
        L = substrate.voxel_size
        npt.assert_equal(np.all((positions > 0) & (positions < L)), True)


def test_mesh_walkers_on_voxel_boundaries():
    # Walkers that start on the faces, edges, or corners of the voxel of a
    # non-periodic mesh stay in the voxel
    mesh = np.load(DATA / "sphere_mesh.npz")
    substrate = substrates.mesh(
        mesh["vertices"], mesh["faces"], periodic=False, quiet=True
    )
    L = substrate.voxel_size
    n = 1000
    u = np.random.default_rng(SEED).random((n, 3)) * L
    gradient, dt = example_gradient()
    for init_pos in [
        np.zeros((n, 3)),
        np.tile(L, (n, 1)),
        np.column_stack([np.zeros(n), u[:, 1], u[:, 2]]),
        np.column_stack([u[:, 0], np.full(n, L[1]), u[:, 2]]),
        np.column_stack([np.zeros(n), np.zeros(n), u[:, 2]]),
    ]:
        substrate.init_pos = init_pos
        _, positions = simulations.simulation(
            n, 2e-9, gradient, dt, substrate, final_pos=True, quiet=True, seed=SEED
        )
        npt.assert_equal(np.all((positions > 0) & (positions < L)), True)
    substrate.init_pos = np.full((n, 3), -1e-6)
    with npt.assert_raises(ValueError):
        simulations.simulation(n, 2e-9, gradient, dt, substrate, quiet=True, seed=SEED)


@pytest.mark.parametrize("n_walkers", [10_000, 2**15 + 17])
def test_iteration_limit(n_walkers):
    # The walkers that exceed `max_iter` have NaN signals and are not in the sum
    gradient = np.zeros((2, 3, 3))
    gradient[0, 1, 0] = 0.1
    gradient[1, 1, 1] = 0.3
    args = dict(
        n_walkers=n_walkers,
        diffusivity=2e-9,
        gradient=gradient,
        dt=8e-4,
        substrate=substrates.sphere(1e-5),
        max_iter=1,
        quiet=True,
        seed=SEED,
    )
    with pytest.warns(RuntimeWarning, match="Maximum number of collisions"):
        signals = simulations.simulation(**args, all_signals=True)
    exceeded = np.isnan(signals[0])
    npt.assert_equal(np.isnan(signals[1]), exceeded)
    npt.assert_equal(0 < np.sum(exceeded) < args["n_walkers"], True)
    with pytest.warns(RuntimeWarning, match="Maximum number of collisions"):
        signal_sums = simulations.simulation(**args)
    npt.assert_allclose(signal_sums, np.nansum(signals, axis=1), rtol=1e-12)


def test_trajectories(tmp_path):
    # The trajectory file does not change the results
    gradient, dt = example_gradient()
    args = dict(
        n_walkers=int(1e4),
        diffusivity=2e-9,
        gradient=gradient,
        dt=dt,
        substrate=substrates.sphere(5e-6),
        final_pos=True,
        quiet=True,
        seed=SEED,
    )
    signals, positions = simulations.simulation(**args)
    traj_signals, traj_positions = simulations.simulation(
        **args, traj=tmp_path / "traj.npy"
    )
    trajectories = np.load(tmp_path / "traj.npy")
    npt.assert_equal(trajectories.shape, (gradient.shape[1], int(1e4), 3))
    npt.assert_equal(traj_signals, signals)
    npt.assert_equal(traj_positions, positions)
    npt.assert_equal(trajectories[-1], positions)
    npt.assert_equal(np.all(np.linalg.norm(trajectories, axis=2) < 5e-6), True)


def test_seed():
    gradient, dt = example_gradient()
    substrate = substrates.free()
    signals = [
        simulations.simulation(int(1e3), 2e-9, gradient, dt, substrate, quiet=True)
        for _ in range(2)
    ]
    npt.assert_equal(np.all(signals[0] != signals[1]), True)
    signals = [
        simulations.simulation(
            int(1e3), 2e-9, gradient, dt, substrate, seed=0, quiet=True
        )
        for _ in range(2)
    ]
    npt.assert_equal(signals[0], signals[1])
    for seed, error in [(-1, ValueError), (2**32, ValueError), (1.0, TypeError)]:
        with npt.assert_raises(error):
            simulations.simulation(
                int(1e3), 2e-9, gradient, dt, substrate, seed=seed, quiet=True
            )


def test_no_warnings():
    gradient, dt = example_gradient()
    mesh = np.load(DATA / "sphere_mesh.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for substrate in [
            substrates.free(),
            substrates.mesh(
                mesh["vertices"], mesh["faces"], False, init_pos="intra", quiet=True
            ),
        ]:
            simulations.simulation(
                100, 2e-9, gradient, dt, substrate, seed=SEED, quiet=True
            )


def test_simulation_validation():
    gradient, dt = example_gradient()
    args = dict(
        n_walkers=10,
        diffusivity=2e-9,
        gradient=gradient,
        dt=dt,
        substrate=substrates.free(),
        seed=SEED,
        quiet=True,
    )
    for kwargs, error in [
        (dict(n_walkers=1.0), TypeError),
        (dict(n_walkers=0), ValueError),
        (dict(diffusivity="d"), TypeError),
        (dict(diffusivity=-1.0), ValueError),
        (dict(diffusivity=np.inf), ValueError),
        (dict(gradient="g"), TypeError),
        (dict(gradient=gradient.astype(complex)), TypeError),
        (dict(gradient=gradient[0]), ValueError),
        (dict(gradient=gradient[:, :1]), ValueError),
        (dict(gradient=gradient * np.nan), ValueError),
        (dict(dt=0), ValueError),
        (dict(substrate="s"), TypeError),
        (dict(seed="s"), TypeError),
        (dict(traj=1), TypeError),
        (dict(final_pos=1), TypeError),
        (dict(all_signals=None), TypeError),
        (dict(quiet=0), TypeError),
        (dict(cuda_bs=2048), ValueError),
        (dict(max_iter=0), ValueError),
        (dict(epsilon=0), ValueError),
    ]:
        npt.assert_raises(error, simulations.simulation, **(args | kwargs))
    signals = simulations.simulation(**args)
    for kwargs in [
        dict(n_walkers=np.int64(10), diffusivity=2e-9),
        dict(diffusivity=np.float32(2e-9)),
        dict(gradient=gradient.tolist(), dt=dt),
    ]:
        npt.assert_allclose(
            simulations.simulation(**(args | kwargs)), signals, rtol=1e-5
        )


def test_coarse_gradient_signal():
    # With free diffusion on a coarse time grid, the signal is the product of
    # sinc(step_l * |q_s|) over the time steps s
    diffusivity = 2e-9
    for gradient, dt in [
        (np.array([1.0, -1])[None, :, None] * [1, 0, 0], 1e-2),
        (np.array([1.0, 0, -1])[None, :, None] * [1, 0, 0], 1e-2),
        gradients.pgse(15e-3, 50e-3, 5, [1], [[1, 0, 0]]),
    ]:
        gradient = gradients.set_b(gradient, dt, 1 / diffusivity)
        n_walkers = int(1e6)
        signal = simulations.simulation(
            n_walkers,
            diffusivity,
            gradient,
            dt,
            substrates.free(),
            seed=SEED,
            quiet=True,
        )[0]
        w = np.ones(gradient.shape[1])
        w[[0, -1]] = 0.5
        q = gradients.GAMMA * dt * np.cumsum(w[:, None] * gradient[0], axis=0)[:-1]
        step_l = np.sqrt(6 * diffusivity * dt)
        desired = np.prod(np.sinc(step_l * np.linalg.norm(q, axis=1) / np.pi))
        npt.assert_allclose(signal / n_walkers, desired, atol=3e-3)


def test_free_diffusion(tmp_path):

    # Signal
    n_s = int(1e5)
    n_t = int(1e3)
    diffusivity = 2e-9
    gradient, dt = example_gradient()
    bs = np.linspace(1, 2e9, 100)
    # Gradients along the x-axis, the y-axis, and the z-axis
    gradient = np.concatenate(
        [np.roll(gradient, i % 3, axis=2) for i in range(len(bs))]
    )
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    substrate = substrates.free()
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, seed=SEED
    )
    npt.assert_almost_equal(signals / n_s, np.exp(-bs * diffusivity), 2)

    # Walker trajectories
    n_s = int(1e4)
    n_t = int(1e2)
    gradient, dt = example_gradient()
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    traj_file = str(tmp_path / "traj.npy")
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, traj=traj_file, seed=SEED
    )
    trajectories = np.load(traj_file)
    npt.assert_equal(trajectories.shape, (n_t, n_s, 3))
    npt.assert_equal(np.prod(trajectories[0, :, :] == 0), 1)
    lengths = np.linalg.norm(np.diff(trajectories[:, :8], axis=0), axis=2)
    npt.assert_allclose(lengths, np.sqrt(6 * diffusivity * dt), rtol=1e-12)
    npt.assert_almost_equal(np.mean(trajectories[-1], axis=0), 0, 6)


def test_cylinder_diffusion(tmp_path):

    # Walker trajectories
    n_s = int(1e4)
    n_t = int(1e2)
    diffusivity = 2e-9
    gradient, dt = example_gradient()
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    traj_file = str(tmp_path / "traj.npy")
    for radius in [1e-6, 5e-6, 1e-3]:
        substrate = substrates.cylinder(
            radius=radius, orientation=np.array([1.0, 0, 0])
        )
        signals = simulations.simulation(
            n_s, diffusivity, gradient, dt, substrate, traj=traj_file, seed=SEED
        )
        trajectories = np.load(traj_file)
        max_pos = np.max(np.linalg.norm(trajectories[..., 1::], axis=2))
        npt.assert_equal(max_pos < radius, True)
        npt.assert_allclose(max_pos, radius, rtol=1e-3)

    # Signal compared to misst
    n_s = int(1e5)
    n_t = int(1e3)

    T = 70e-3
    gradient = np.zeros((1, 700, 3))
    gradient[0, 1:300, 0] = 1
    gradient[0, -300:-1, 0] = -1
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    cylinder_substrate = substrates.cylinder(
        orientation=np.array([0, 0, 1.0]), radius=5e-6
    )
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, cylinder_substrate, seed=SEED
    )
    misst_signals_path = (
        DATA / "misst_cylinder_signal_smalldelta_30ms_bigdelta_40ms_radius_5um.txt"
    )
    misst_signals = np.loadtxt(misst_signals_path)
    npt.assert_allclose(signals / n_s, misst_signals, atol=0.005)

    T = 41e-3
    gradient = np.zeros((1, 410, 3))
    gradient[0, 1:10, 0] = 1
    gradient[0, -10:-1, 0] = -1
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    cylinder_substrate = substrates.cylinder(
        orientation=np.array([0, 0, 1.0]), radius=5e-6
    )
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, cylinder_substrate, seed=SEED
    )
    misst_signals_path = (
        DATA / "misst_cylinder_signal_smalldelta_1ms_bigdelta_40ms_radius_5um.txt"
    )
    misst_signals = np.loadtxt(misst_signals_path)
    npt.assert_allclose(signals / n_s, misst_signals, atol=0.01)

    # Cylinder rotation
    n_s = int(1e5)
    n_t = int(1e3)
    gradient, dt = example_gradient()
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    substrate = substrates.cylinder(orientation=np.array([1.0, 0, 1.0]), radius=5e-6)
    signals_1 = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, seed=SEED
    )
    substrate = substrates.cylinder(orientation=-np.array([1.0, 0, 1.0]), radius=5e-6)
    signals_2 = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, seed=SEED
    )
    npt.assert_almost_equal(signals_1 / n_s, signals_2 / n_s)
    substrate = substrates.cylinder(orientation=-np.array([1.0, 0, 0]), radius=5e-6)
    signals_3 = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, seed=SEED
    )
    npt.assert_almost_equal(signals_3 / n_s, np.exp(-bs * diffusivity), 2)


def test_sphere_diffusion(tmp_path):

    # Walker trajectories
    n_s = int(1e2)
    n_t = int(1e2)
    diffusivity = 2e-9
    gradient, dt = example_gradient()
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    traj_file = str(tmp_path / "traj.npy")
    radius = 5e-6
    substrate = substrates.sphere(radius)
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, traj=traj_file, seed=SEED
    )
    trajectories = np.load(traj_file)
    max_pos = np.max(np.linalg.norm(trajectories, axis=2))
    npt.assert_equal(max_pos < radius, True)
    npt.assert_almost_equal(max_pos, radius)

    # Signal compared to misst
    n_s = int(1e5)
    n_t = int(1e3)

    T = 70e-3
    gradient = np.zeros((1, 700, 3))
    gradient[0, 1:300, 0] = 1
    gradient[0, -300:-1, 0] = -1
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    cylinder_substrate = substrates.sphere(radius=5e-6)
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, cylinder_substrate, seed=SEED
    )
    misst_signals_path = (
        DATA / "misst_sphere_signal_smalldelta_30ms_bigdelta_40ms_radius_5um.txt"
    )
    misst_signals = np.loadtxt(misst_signals_path)
    npt.assert_allclose(signals / n_s, misst_signals, atol=0.005)

    T = 41e-3
    gradient = np.zeros((1, 410, 3))
    gradient[0, 1:10, 0] = 1
    gradient[0, -10:-1, 0] = -1
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)
    cylinder_substrate = substrates.sphere(radius=5e-6)
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, cylinder_substrate, seed=SEED
    )
    misst_signals_path = (
        DATA / "misst_sphere_signal_smalldelta_1ms_bigdelta_40ms_radius_5um.txt"
    )
    misst_signals = np.loadtxt(misst_signals_path)
    npt.assert_allclose(signals / n_s, misst_signals, atol=0.01)


def test_ellipsoid_diffusion(tmp_path):

    # Walker trajectories
    n_s = int(1e2)
    n_t = int(1e2)
    diffusivity = 2e-9
    gradient, dt = example_gradient()
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    traj_file = str(tmp_path / "traj.npy")
    radius = 5e-6
    semiaxes = np.ones(3) * radius
    substrate = substrates.ellipsoid(semiaxes)
    signals = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, traj=traj_file, seed=SEED
    )
    trajectories = np.load(traj_file)
    max_pos = np.max(np.linalg.norm(trajectories, axis=2))
    npt.assert_equal(max_pos < radius, True)
    npt.assert_almost_equal(max_pos, radius)

    # Compare signal to a sphere
    substrate = substrates.sphere(radius)
    signals_sphere = simulations.simulation(
        n_s, diffusivity, gradient, dt, substrate, seed=SEED
    )
    npt.assert_almost_equal(signals, signals_sphere)

    # Walkers stay in a rotated ellipsoid when R is rounded
    semiaxes = np.array([5e-6, 4e-6, 3e-6])
    c = np.cos(np.pi / 4)
    R = np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
    substrate = substrates.ellipsoid(semiaxes, np.round(R, 5))
    _, positions = simulations.simulation(
        int(1e4),
        diffusivity,
        np.zeros((1, 1500, 3)),
        2e-5,
        substrate,
        final_pos=True,
        seed=SEED,
    )
    npt.assert_equal(np.all(np.linalg.norm(positions @ R / semiaxes, axis=1) < 1), True)


def test_mesh_diffusion():

    n_s = int(1e4)
    n_t = int(1e3)
    diffusivity = 2e-9

    mesh_path = DATA / "cylinder_mesh_closed.npz"
    example_mesh = np.load(mesh_path)
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]

    T = 70e-3
    gradient = np.zeros((1, 700, 3))
    gradient[0, 1:300, 0] = 1
    gradient[0, -300:-1, 0] = -1
    bs = np.linspace(1, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    gradient = gradients.set_b(gradient, dt, bs)

    for periodic in [True, False]:
        for padding in [np.zeros(3), np.zeros(3) + 1e-6]:
            for n_sv in [
                np.array([1, 1, 1]),
                np.array([1, 5, 20]),
                np.array([10, 10, 10]),
            ]:
                substrate = substrates.mesh(
                    vertices,
                    faces,
                    periodic,
                    padding=padding,
                    init_pos="intra",
                    n_sv=n_sv,
                )

                signals, pos = simulations.simulation(
                    n_s, diffusivity, gradient, dt, substrate, final_pos=True, seed=SEED
                )

                # Compare to misst signal
                misst_signals_path = (
                    DATA
                    / "misst_cylinder_signal_smalldelta_30ms_bigdelta_40ms_radius_5um.txt"
                )
                misst_signals = np.loadtxt(misst_signals_path)
                npt.assert_almost_equal(signals / n_s, misst_signals, 2)

                # Make sure no walkers leaked
                cylinder = substrate.vertices[: len(vertices)]
                lower = np.min(cylinder, axis=0)
                upper = np.max(cylinder, axis=0)
                centre = (lower + upper) / 2
                r = np.max(np.linalg.norm(cylinder[:, 0:2] - centre[0:2], axis=1))
                npt.assert_equal(np.min(pos[:, 2]) > lower[2], True)
                npt.assert_equal(np.max(pos[:, 2]) < upper[2], True)
                npt.assert_equal(
                    np.max(np.linalg.norm(pos[:, 0:2] - centre[0:2], axis=1)) < r, True
                )

    # Test with a periodic mesh
    mesh_path = DATA / "cylinder_mesh_open.npz"
    example_mesh = np.load(mesh_path)
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    init_pos = np.zeros((n_s, 3)) + np.array([5e-6, 5e-6, 12.5e-6])

    for padding in [np.zeros(3), np.array([1e-6, 1e-6, 0])]:
        for n_sv in [
            np.array([1, 1, 1]),
            np.array([1, 5, 20]),
            np.array([10, 10, 10]),
        ]:
            substrate = substrates.mesh(
                vertices,
                faces,
                init_pos=init_pos + padding,
                periodic=True,
                padding=padding,
                n_sv=n_sv,
            )
            signals, pos = simulations.simulation(
                n_s, diffusivity, gradient, dt, substrate, final_pos=True, seed=SEED
            )
            cylinder = substrate.vertices[:, 0:2]
            centre = (np.min(cylinder, axis=0) + np.max(cylinder, axis=0)) / 2
            r = np.max(np.linalg.norm(cylinder - centre, axis=1))
            z_max = substrate.voxel_size[2]
            npt.assert_equal(np.min(pos[:, 2]) < 0, True)
            npt.assert_equal(np.max(pos[:, 2]) > z_max, True)
            npt.assert_equal(
                np.max(np.linalg.norm(pos[:, 0:2] - centre, axis=1)) < r, True
            )

    # Test with neuron model and confirm that no walkers leak
    n_s = int(1e3)
    n_t = int(1e2)
    gradient = np.ones((1, n_t, 3))
    for dt in [1e-5, 1e-3, 1e-1]:
        mesh_path = DATA / "neuron_mesh.npz"
        example_mesh = np.load(mesh_path)
        faces = example_mesh["faces"]
        vertices = example_mesh["vertices"]
        substrate = substrates.mesh(vertices, faces, init_pos="intra", periodic=True)
        signals, pos = simulations.simulation(
            n_s, diffusivity, gradient, dt, substrate, final_pos=True, seed=SEED
        )
        npt.assert_equal(np.all(np.max(pos, axis=0) < substrate.voxel_size), True)
        npt.assert_equal(np.all(np.min(pos, axis=0) > 0), True)
