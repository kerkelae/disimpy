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
        (dict(vertices=np.eye(3) * [1, 1, 0], faces=np.array([[0, 1, 2]])), ValueError),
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


def test_mesh_open_surface():
    sphere = np.load(DATA / "sphere_mesh.npz")
    cylinders = np.load(DATA / "cylinder_mesh_open.npz")
    capped = np.load(DATA / "cylinder_mesh_closed.npz")
    v, f = sphere["vertices"], sphere["faces"]
    for vertices, faces, valid in [
        (v, f, True),
        (v, f[1:], False),
        (v[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), True),
        (v, np.vstack((f, f)), True),
        (cylinders["vertices"], cylinders["faces"], True),
        (cylinders["vertices"][:, [1, 2, 0]], cylinders["faces"], True),
        (cylinders["vertices"][:, [2, 0, 1]], cylinders["faces"], False),
        (capped["vertices"][:, [2, 0, 1]], capped["faces"], True),
    ]:
        for periodic in [True, False]:
            for init_pos in ["intra", "extra"]:
                kwargs = dict(periodic=periodic, init_pos=init_pos, quiet=True)
                if valid:
                    substrates.mesh(vertices, faces, **kwargs)
                else:
                    npt.assert_raises(
                        ValueError, substrates.mesh, vertices, faces, **kwargs
                    )
            substrates.mesh(vertices, faces, periodic, quiet=True)


def test__triangle_box_overlap():
    triangles = np.array(
        [
            [[0.5, 0.7, 0.3], [0.9, 0.5, 0.2], [0.6, 0.9, 0.8]],
            [[0.4, 0.7, 0.2], [0.9, 0.5, 0.2], [0.6, 0.9, 0.2]],
            [
                [0.63149023, 0.44235872, 0.77212144],
                [0.25125724, 0.00087658, 0.66026559],
                [0.8319006, 0.52731735, 0.22859846],
            ],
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
        ]
    )
    npt.assert_equal(
        substrates._triangle_box_overlap(triangles, boxes), [False, False, True]
    )


def test__mesh_space_subdivision():
    example_mesh = np.load(DATA / "sphere_mesh.npz")
    faces = example_mesh["faces"]
    vertices = example_mesh["vertices"]
    voxel_size = np.max(vertices, axis=0)
    n_sv = np.array([2, 5, 10])
    triangle_indices, subvoxel_offsets = substrates._mesh_space_subdivision(
        vertices, faces, voxel_size, n_sv
    )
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
    substrate = substrates.mesh(vertices, faces, False, quiet=True)
    voxel_size = np.max(vertices, axis=0) - np.min(vertices, axis=0)
    npt.assert_equal(substrate.n_sv, np.ceil(voxel_size / side))

    # The number of subvoxels has an upper limit
    substrate = substrates.mesh(
        vertices * 1e-3, faces, True, padding=np.ones(3) * 1e-6, quiet=True
    )
    npt.assert_array_less(np.prod(substrate.n_sv), 1.05 * 2**23)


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
