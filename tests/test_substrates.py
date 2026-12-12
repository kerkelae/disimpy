"""This module contains tests of the substrates module."""

from pathlib import Path

import numpy as np
import numpy.testing as npt

from disimpy import substrates

DATA = Path(__file__).parent / "data"


SEED = 123


def test_free():
    substrate = substrates.free()
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.type, "free")
    return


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
        npt.assert_almost_equal(substrate.R @ [1, 0, 0], substrate.orientation)
        npt.assert_almost_equal(substrate.R @ substrate.R.T, np.eye(3))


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
    npt.assert_equal(substrate.R, np.eye(3))
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    substrate = substrates.ellipsoid([5, 1, 10], R)
    npt.assert_equal(substrate.semiaxes, np.array([5.0, 1, 10]))
    npt.assert_equal(substrate.R, R.astype(float))


def test_mesh():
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
        (dict(perm_prob="t"), TypeError),
        (dict(perm_prob=-5.3), ValueError),
        (dict(perm_prob=1.00002), ValueError),
    ]:
        npt.assert_raises(
            error,
            substrates.mesh,
            **(
                dict(vertices=vertices, faces=faces, periodic=True, quiet=True) | kwargs
            ),
        )
    for kwargs in [
        dict(),
        dict(vertices=vertices.astype(np.float32), faces=faces.astype(np.int32)),
        dict(padding=[1e-6, 0, 0], n_sv=[5, 5, 5], perm_prob=1),
        dict(init_pos=np.zeros((10, 3), dtype=int)),
    ]:
        substrate = substrates.mesh(
            **(dict(vertices=vertices, faces=faces, periodic=True, quiet=True) | kwargs)
        )
        npt.assert_equal(substrate.type, "mesh")
        npt.assert_equal(substrate.vertices.dtype, np.float64)
        npt.assert_equal(substrate.faces.dtype, np.int64)


def test__cross_product():
    np.random.seed(SEED)
    for _ in range(100):
        a = np.random.random(3) - 0.5
        b = np.random.random(3) - 0.5
        npt.assert_almost_equal(substrates._cross_product(a, b), np.cross(a, b))
    return


def test__dot_product():
    np.random.seed(SEED)
    for _ in range(100):
        a = np.random.random(3) - 0.5
        b = np.random.random(3) - 0.5
        npt.assert_almost_equal(substrates._dot_product(a, b), np.dot(a, b))
    return


def test__triangle_box_overlap():
    triangle = np.array([[0.5, 0.7, 0.3], [0.9, 0.5, 0.2], [0.6, 0.9, 0.8]])
    box = np.array([[0.1, 0.3, 0.1], [0.4, 0.7, 0.5]])
    npt.assert_equal(substrates._triangle_box_overlap(triangle, box), False)
    triangle = np.array([[0.4, 0.7, 0.2], [0.9, 0.5, 0.2], [0.6, 0.9, 0.2]])
    box = np.array([[0.4, 0.4, 0.3], [0.5, 0.8, 0.6]])
    npt.assert_equal(substrates._triangle_box_overlap(triangle, box), False)
    triangle = np.array(
        [
            [0.63149023, 0.44235872, 0.77212144],
            [0.25125724, 0.00087658, 0.66026559],
            [0.8319006, 0.52731735, 0.22859846],
        ]
    )
    box = np.array(
        [
            [0.33109806, 0.16637023, 0.91545459],
            [0.79806038, 0.83915475, 0.38118002],
        ]
    )
    npt.assert_equal(substrates._triangle_box_overlap(triangle, box), True)
    return


def test__interval_sv_overlap_1d():
    xs = np.arange(11)
    npt.assert_equal(substrates._interval_sv_overlap(xs, 0, 0), (0, 1))
    npt.assert_equal(substrates._interval_sv_overlap(xs, 0, 1.5), (0, 2))
    npt.assert_equal(substrates._interval_sv_overlap(xs, 9.5, 1.5), (1, 10))
    npt.assert_equal(substrates._interval_sv_overlap(xs, -1.1, 0.5), (0, 1))
    npt.assert_equal(substrates._interval_sv_overlap(xs, 9.5, 11.5), (9, 10))
    return


def test__triangle_aabb():
    triangle = np.array([[0.5, 0.7, 0.3], [0.9, 0.5, 0.2], [0.6, 0.9, 0.8]])
    npt.assert_equal(
        substrates._triangle_aabb(triangle),
        np.vstack((np.min(triangle, axis=0), np.max(triangle, axis=0))),
    )
    return


def test__box_subvoxel_overlap():
    xs = np.arange(6)
    ys = np.arange(11)
    zs = np.arange(21)
    box = np.array([[2.5, 5.0, 2.2], [9.2, 9.5, 20]])
    subvoxels = np.array([[2, 5], [5, 10], [2, 20]])
    npt.assert_equal(substrates._box_subvoxel_overlap(box, xs, ys, zs), subvoxels)
    return


def test__mesh_space_subdivision():
    mesh_path = DATA / "sphere_mesh.npz"
    example_mesh = np.load(mesh_path)
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    voxel_size = np.max(vertices, axis=0)
    n_sv = np.array([2, 5, 10])
    xs, ys, zs, triangle_indices, subvoxel_indices = substrates._mesh_space_subdivision(
        vertices, faces, voxel_size, n_sv
    )
    npt.assert_almost_equal(xs, np.linspace(0, voxel_size[0], n_sv[0] + 1))
    npt.assert_almost_equal(ys, np.linspace(0, voxel_size[1], n_sv[1] + 1))
    npt.assert_almost_equal(zs, np.linspace(0, voxel_size[2], n_sv[2] + 1))
    desired_triangle_indices = np.load(DATA / "desired_triangle_indices.npy")
    npt.assert_almost_equal(triangle_indices, desired_triangle_indices)
    desired_subvoxel_indices = np.load(DATA / "desired_subvoxel_indices.npy")
    npt.assert_almost_equal(subvoxel_indices, desired_subvoxel_indices)
    return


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
    return
