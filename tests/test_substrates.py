"""This module contains tests of the substrates module."""

from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from numba_cuda_mlir import cuda

from disimpy import _mesh, substrates

DATA = Path(__file__).parent / "data"


SEED = 123
needs_gpu = pytest.mark.skipif(not cuda.is_available(), reason="Needs an NVIDIA GPU")


def test_free():
    substrate = substrates.free()
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.type, "free")


def test_sphere():
    for radius, error in [("r", TypeError), (True, TypeError), (-5e-6, ValueError)]:
        npt.assert_raises(error, substrates.sphere, radius=radius)
    for radius in [5e-6, 5, np.float32(5e-6)]:
        substrate = substrates.sphere(radius)
        npt.assert_equal(substrate.type, "sphere")
        npt.assert_equal(substrate.radius, float(radius))
        npt.assert_equal(type(substrate.radius), float)


def test_cylinder():
    orientation = np.array([1.0, 2, 0])
    for kwargs, error in [
        (dict(radius="r"), TypeError),
        (dict(radius=-5e-6), ValueError),
        (dict(orientation="o"), TypeError),
        (dict(orientation=np.arange(4)), ValueError),
        (dict(orientation=np.zeros(3)), ValueError),
        (dict(orientation=np.array([np.nan, 0, 1])), ValueError),
    ]:
        npt.assert_raises(
            error,
            substrates.cylinder,
            **(dict(radius=5e-6, orientation=orientation) | kwargs),
        )
    for o in [orientation, orientation.astype(int), [1, 2, 0]]:
        substrate = substrates.cylinder(5e-6, o)
        npt.assert_equal(substrate.type, "cylinder")
        npt.assert_equal(substrate.radius, 5e-6)
        npt.assert_equal(
            substrate.orientation, orientation / np.linalg.norm(orientation)
        )


def test_ellipsoid():
    semiaxes = np.array([5e-6, 1e-6, 10e-6])
    for kwargs, error in [
        (dict(semiaxes="s"), TypeError),
        (dict(semiaxes=np.arange(4)), ValueError),
        (dict(semiaxes=np.arange(3)), ValueError),
        (dict(R="R"), TypeError),
        (dict(R=np.eye(4)), ValueError),
        (dict(R=np.zeros((3, 3))), ValueError),
        (dict(R=-np.eye(3)), ValueError),
    ]:
        npt.assert_raises(
            error, substrates.ellipsoid, **(dict(semiaxes=semiaxes) | kwargs)
        )
    substrate = substrates.ellipsoid(semiaxes)
    npt.assert_equal(substrate.type, "ellipsoid")
    npt.assert_equal(substrate.semiaxes, semiaxes)
    npt.assert_allclose(substrate.R, np.eye(3), atol=1e-15)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    substrate = substrates.ellipsoid([5, 1, 10], R)
    npt.assert_equal(substrate.semiaxes, np.array([5.0, 1, 10]))
    npt.assert_allclose(substrate.R, R, atol=1e-15)
    substrate = substrates.ellipsoid(semiaxes)
    substrate.R[:] = 0
    npt.assert_allclose(substrates.ellipsoid(semiaxes).R, np.eye(3), atol=1e-15)
    semiaxes[:] = 1
    npt.assert_equal(substrate.semiaxes, np.array([5e-6, 1e-6, 10e-6]))


def test_mesh_validation():
    example_mesh = np.load(DATA / "sphere_mesh.npz")
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    for kwargs, error in [
        (dict(vertices="v"), TypeError),
        (dict(vertices=np.zeros(2)), ValueError),
        (dict(vertices=np.zeros((1, 4))), ValueError),
        (dict(faces="f"), TypeError),
        (dict(faces=faces.astype(float)), TypeError),
        (dict(faces=np.zeros((1, 4), dtype=int)), ValueError),
        (dict(faces=np.zeros((0, 3), dtype=int)), ValueError),
        (dict(faces=faces + len(vertices)), ValueError),
        (dict(periodic=1), TypeError),
        (dict(padding="p"), TypeError),
        (dict(padding=np.zeros(2)), ValueError),
        (dict(padding=-np.ones(3)), ValueError),
        (dict(init_pos=np.zeros(1)), ValueError),
        (dict(init_pos=np.zeros((1, 4))), ValueError),
        (dict(init_pos="s"), ValueError),
        (dict(init_pos=None), TypeError),
        (dict(n_sv="n"), TypeError),
        (dict(n_sv=np.zeros((3, 3), dtype=int)), ValueError),
        (dict(n_sv=np.ones(3)), TypeError),
        (dict(n_sv=np.zeros(3, dtype=int)), ValueError),
        (dict(permeability="t"), TypeError),
        (dict(permeability=-1e-5), ValueError),
        (dict(permeability=np.inf), ValueError),
        (dict(vertices=np.eye(3) * [1, 1, 0], faces=np.array([[0, 1, 2]])), ValueError),
    ]:
        npt.assert_raises(
            error,
            substrates.mesh,
            **(
                dict(vertices=vertices, faces=faces, periodic=True, quiet=True) | kwargs
            ),
        )


def test_mesh_needs_gpu(monkeypatch):
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    with (
        np.load(DATA / "sphere_mesh.npz") as mesh,
        pytest.raises(RuntimeError, match="GPU"),
    ):
        substrates.mesh(mesh["vertices"], mesh["faces"], True, quiet=True)


@needs_gpu
def test_mesh():
    with np.load(DATA / "sphere_mesh.npz") as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    for kwargs in [
        dict(),
        dict(vertices=vertices.astype(np.float32), faces=faces.astype(np.int32)),
        dict(padding=[1e-6, 0, 0], n_sv=[5, 5, 5], permeability=1e-5),
        dict(init_pos=np.zeros((10, 3), dtype=int)),
    ]:
        substrate = substrates.mesh(
            **(dict(vertices=vertices, faces=faces, periodic=True, quiet=True) | kwargs)
        )
        npt.assert_equal(substrate.type, "mesh")
        npt.assert_equal(substrate.vertices.dtype, np.float64)
        npt.assert_equal(substrate.faces.dtype, np.int64)
        npt.assert_equal(np.shares_memory(substrate.faces, faces), False)
    init_pos = np.zeros((10, 3))
    substrate = substrates.mesh(vertices, faces, True, init_pos=init_pos, quiet=True)
    init_pos[:] = 1
    npt.assert_equal(substrate.init_pos, 0)


@needs_gpu
def test_triangle_box_overlap():
    @cuda.jit
    def check(triangles, size, hits):
        i = cuda.grid(1)
        hits[i] = _mesh._overlap(triangles[i], 0, 0, 0, size[i])

    triangles = np.array(
        [
            [[0.5, 0.7, 0.3], [0.9, 0.5, 0.2], [0.6, 0.9, 0.8]],
            [[0.4, 0.7, 0.2], [0.9, 0.5, 0.2], [0.6, 0.9, 0.2]],
            [
                [0.63149023, 0.44235872, 0.77212144],
                [0.25125724, 0.00087658, 0.66026559],
                [0.8319006, 0.52731735, 0.22859846],
            ],
            [[1.25, 0.14, 0.59], [1.57, -0.07, 0.95], [1.94, -0.43, 0.77]],
        ]
    )
    boxes = np.array(
        [
            [[0.1, 0.3, 0.1], [0.4, 0.7, 0.5]],
            [[0.4, 0.4, 0.3], [0.5, 0.8, 0.6]],
            [
                [0.33109806, 0.16637023, 0.91545459],
                [0.79806038, 0.83915475, 0.38118002],
            ],
            [[0, 0, 0], [1, 1, 1]],
        ]
    )
    hits = np.empty(len(boxes), dtype=bool)
    check[1, len(boxes)](
        triangles - boxes.min(axis=1, keepdims=True), np.ptp(boxes, axis=1), hits
    )
    npt.assert_equal(hits, [False, False, True, False])


@needs_gpu
def test_mesh_space_subdivision():
    example_mesh = np.load(DATA / "sphere_mesh.npz")
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    voxel_size = np.max(vertices, axis=0)
    n_sv = np.array([2, 5, 10])
    mesh = substrates.mesh(vertices, faces, True, n_sv=n_sv, quiet=True)
    triangle_indices, subvoxel_offsets = mesh.triangle_indices, mesh.subvoxel_offsets
    npt.assert_equal(subvoxel_offsets.shape, (np.prod(n_sv) + 1,))
    npt.assert_equal(subvoxel_offsets[[0, -1]], [0, len(triangle_indices)])
    pairs = set(
        zip(
            np.repeat(np.arange(np.prod(n_sv)), np.diff(subvoxel_offsets)),
            triangle_indices,
        )
    )

    # The subvoxel that contains a point of a triangle contains the triangle
    rng = np.random.default_rng(SEED)
    weights = rng.dirichlet(np.ones(3), (len(faces), 100))
    points = np.einsum("tpk,tki->tpi", weights, vertices[faces])
    points[:, :3] = vertices[faces]
    sv = np.clip(np.floor(points / (voxel_size / n_sv)).astype(int), 0, n_sv - 1)
    sv = np.ravel_multi_index(sv.reshape(-1, 3).T, n_sv)
    triangles = np.repeat(np.arange(len(faces)), 100)
    npt.assert_equal(set(zip(sv, triangles)) <= pairs, True)


@needs_gpu
@pytest.mark.parametrize("periodic", [False, True])
def test_subdivision_on_subvoxel_face(periodic):
    # The middle triangle lies on a subvoxel face. Include it on both sides.
    vertices = np.array([[0.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]])
    vertices = np.vstack([vertices + [x, 0, 0] for x in (0, 1, 2)])
    faces = np.tile(np.arange(9).reshape(3, 3), (101, 1))
    mesh = substrates.mesh(vertices, faces, periodic, n_sv=[2, 1, 1], quiet=True)
    for i in range(2):
        lo, hi = mesh.subvoxel_offsets[i : i + 2]
        indices = np.sort(mesh.triangle_indices[lo:hi])
        npt.assert_array_equal(
            indices[indices < len(faces)],
            np.flatnonzero(np.arange(len(faces)) % 3 != 2 * (1 - i)),
        )
        npt.assert_equal(np.all(np.diff(indices) > 0), True)


@needs_gpu
def test_subdivision_offsets():
    # Exercise the scan across several levels, including a partial last block.
    n = 2**14 + 7
    vertices, faces = substrates._aabb_to_mesh(np.zeros(3), np.ones(3))
    mesh = substrates.mesh(vertices, faces, True, n_sv=[1, 1, n], quiet=True)
    counts = np.full(n, 8)
    counts[[0, -1]] += 2
    npt.assert_array_equal(mesh.subvoxel_offsets, np.r_[0, counts.cumsum()])
    with pytest.raises(MemoryError, match="coarser"):
        substrates.mesh(vertices, faces, True, n_sv=[2**32, 2**32, 1], quiet=True)
    # Counts fit but triangle assignments do not.
    with pytest.raises(MemoryError, match="coarser"):
        _mesh.subdivide(
            vertices, faces, np.ones(3), np.array([1, 1, n]), len(faces), 10 * n
        )


def test_mesh_n_sv():
    example_mesh = np.load(DATA / "sphere_mesh.npz")
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    triangles = vertices[faces]
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    side = np.sqrt(np.mean(area) / 2)
    voxel_size = np.ptp(vertices, axis=0)
    counts = substrates._grid_size(vertices, faces, voxel_size, 2**30)
    npt.assert_equal(counts, np.ceil(voxel_size / side))

    # Lower the grid limit when little GPU memory is free.
    for box in [voxel_size, voxel_size * [1, 1, 1e-8]]:
        small = substrates._grid_size(vertices * 1e-6, faces, box, 2**20)
        large = substrates._grid_size(vertices * 1e-6, faces, box, 2**30)
        npt.assert_array_less(np.prod(small), np.prod(large))
        npt.assert_array_less(np.prod(small), 1.05 * 2**20 / 32)
        npt.assert_array_less(np.prod(large), 1.05 * 2**23)


def test__aabb_to_mesh():
    box = np.array([[2.5, 5.0, 2.2], [9.2, 9.5, 20.0]])
    vertices = np.array(
        [
            [2.5, 5.0, 2.2],
            [9.2, 5.0, 2.2],
            [9.2, 9.5, 2.2],
            [9.2, 9.5, 20.0],
            [2.5, 9.5, 20.0],
            [2.5, 5.0, 20.0],
            [2.5, 9.5, 2.2],
            [9.2, 5.0, 20.0],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 6, 2],
            [5, 7, 3],
            [5, 4, 3],
            [1, 2, 3],
            [1, 7, 3],
            [0, 6, 4],
            [0, 5, 4],
            [0, 1, 7],
            [0, 5, 7],
            [6, 2, 3],
            [6, 4, 3],
        ]
    )
    npt.assert_equal(substrates._aabb_to_mesh(box[0], box[1]), (vertices, faces))
