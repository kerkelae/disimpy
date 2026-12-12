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
    npt.assert_raises(ValueError, substrates.sphere, radius="r")
    npt.assert_raises(ValueError, substrates.sphere, radius=-5e-6)
    radius = 5e-6
    substrate = substrates.sphere(radius)
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.radius, radius)
    npt.assert_equal(substrate.type, "sphere")
    return


def test_cylinder():
    orientation = np.array([1.0, 2, 0])
    npt.assert_raises(
        ValueError, substrates.cylinder, radius="r", orientation=orientation
    )
    npt.assert_raises(
        ValueError, substrates.cylinder, radius=-5e-6, orientation=orientation
    )
    radius = 5e-6
    npt.assert_raises(ValueError, substrates.cylinder, radius=radius, orientation="o")
    npt.assert_raises(
        ValueError, substrates.cylinder, radius=radius, orientation=np.arange(4)
    )
    npt.assert_raises(
        ValueError,
        substrates.cylinder,
        radius=radius,
        orientation=orientation.astype(int),
    )
    substrate = substrates.cylinder(radius, orientation)
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.radius, radius)
    npt.assert_equal(substrate.orientation, orientation / np.linalg.norm(orientation))
    npt.assert_equal(substrate.type, "cylinder")
    return


def test_ellipsoid():
    npt.assert_raises(ValueError, substrates.ellipsoid, semiaxes="s")
    npt.assert_raises(ValueError, substrates.ellipsoid, semiaxes=np.arange(4))
    npt.assert_raises(
        ValueError, substrates.ellipsoid, semiaxes=np.arange(3).astype(int)
    )
    semiaxes = np.array([5e-6, 1e-6, 10e-6])
    npt.assert_raises(ValueError, substrates.ellipsoid, semiaxes=semiaxes, R="R")
    npt.assert_raises(ValueError, substrates.ellipsoid, semiaxes=semiaxes, R=np.eye(4))
    npt.assert_raises(
        ValueError, substrates.ellipsoid, semiaxes=semiaxes, R=np.eye(3).astype(int)
    )
    npt.assert_raises(
        ValueError, substrates.ellipsoid, semiaxes=semiaxes, R=np.zeros((3, 3))
    )
    substrate = substrates.ellipsoid(semiaxes)
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.semiaxes, semiaxes)
    npt.assert_equal(substrate.R, np.eye(3))
    npt.assert_equal(substrate.type, "ellipsoid")
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).astype(float)
    substrate = substrates.ellipsoid(semiaxes, R)
    npt.assert_equal(isinstance(substrate, substrates._Substrate), True)
    npt.assert_equal(substrate.semiaxes, semiaxes)
    npt.assert_equal(substrate.R, R)
    npt.assert_equal(substrate.type, "ellipsoid")
    return


def test_mesh():
    mesh_path = DATA / "sphere_mesh.npz"
    example_mesh = np.load(mesh_path)
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    npt.assert_raises(
        ValueError, substrates.mesh, vertices="v", faces=faces, periodic=True
    )
    npt.assert_raises(
        ValueError, substrates.mesh, vertices=np.zeros(2), faces=faces, periodic=True
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=np.zeros((1, 4)),
        faces=faces,
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices.astype(int),
        faces=faces,
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces="f",
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=np.zeros(2).astype(int),
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=np.zeros((1, 4)).astype(int),
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces.astype(float),
        periodic=True,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=1,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        padding="p",
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        padding=np.zeros(2),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        padding=np.ones(3).astype(int),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        init_pos=np.zeros(1),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        init_pos=np.zeros((1, 4)),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        init_pos=np.zeros((1, 3)).astype(int),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        init_pos="s",
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        n_sv="n",
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        n_sv=np.zeros((3, 3)),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        n_sv=np.zeros((3)).astype(float),
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        perm_prob=-5.3,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        perm_prob="t",
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        perm_prob=1,
    )
    npt.assert_raises(
        ValueError,
        substrates.mesh,
        vertices=vertices,
        faces=faces,
        periodic=True,
        perm_prob=1.00002,
    )
    substrate = substrates.mesh(vertices, faces, True)
    npt.assert_equal(substrate.type, "mesh")
    return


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
