"""Create substrate objects. A substrate object stores the simulated
microstructure."""

import numpy as np

from . import utils


class _Substrate:
    """Simulated microstructure."""

    def __init__(self, substrate_type, **kwargs):
        self.type = substrate_type
        if self.type == "sphere":
            self.radius = kwargs["radius"]
        elif self.type == "cylinder":
            self.radius = kwargs["radius"]
            self.orientation = kwargs["orientation"]
            self.R = kwargs["R"]
        elif self.type == "ellipsoid":
            self.semiaxes = kwargs["semiaxes"]
            self.R = kwargs["R"]
        elif self.type == "mesh":
            self.vertices = kwargs["vertices"]
            self.faces = kwargs["faces"]
            self.voxel_size = kwargs["voxel_size"]
            self.periodic = kwargs["periodic"]
            self.init_pos = kwargs["init_pos"]
            self.n_sv = kwargs["n_sv"]
            self.perm_prob = kwargs["perm_prob"]
            if not kwargs["quiet"]:
                print("Dividing the mesh into subvoxels")
            (
                self.xs,
                self.ys,
                self.zs,
                self.triangle_indices,
                self.subvoxel_indices,
            ) = _mesh_space_subdivision(
                self.vertices, self.faces, self.voxel_size, self.n_sv
            )
            if not kwargs["quiet"]:
                print("Finished dividing the mesh into subvoxels")


def free():
    """Return a substrate object for free diffusion.

    Returns
    -------
    substrate : disimpy.substrates._Substrate
        Substrate object.
    """
    return _Substrate("free")


def sphere(radius):
    """Return a substrate object for diffusion in a sphere at the origin.

    Parameters
    ----------
    radius : float
        Radius of the sphere in m.

    Returns
    -------
    substrate : disimpy.substrates._Substrate
        Substrate object.
    """
    radius = utils._real("radius", radius)
    if radius <= 0:
        raise ValueError("`radius` must be positive.")
    substrate = _Substrate("sphere", radius=radius)
    return substrate


def cylinder(radius, orientation):
    """Return a substrate object for diffusion in an infinite cylinder whose
    axis goes through the origin. The substrate stores the rotation matrix `R`
    from the cylinder frame, in which the axis is the x-axis, to the lab frame.

    Parameters
    ----------
    radius : float
        Radius of the cylinder in m.
    orientation : numpy.ndarray
        Direction of the cylinder axis with shape (3,).

    Returns
    -------
    substrate : disimpy.substrates._Substrate
        Substrate object.
    """
    radius = utils._real("radius", radius)
    if radius <= 0:
        raise ValueError("`radius` must be positive.")
    orientation = utils._array("orientation", orientation, (3,))
    if np.all(orientation == 0):
        raise ValueError("`orientation` must not be zero.")
    orientation = orientation / np.linalg.norm(orientation)
    R = utils.vec2vec_rotmat(np.array([1.0, 0, 0]), orientation)
    substrate = _Substrate("cylinder", radius=radius, orientation=orientation, R=R)
    return substrate


def ellipsoid(semiaxes, R=np.eye(3)):
    """Return a substrate object for diffusion in an ellipsoid at the origin.

    Parameters
    ----------
    semiaxes : numpy.ndarray
        Semiaxes of the ellipsoid along the x-, y-, and z-axis of the
        ellipsoid frame with shape (3,) in m.
    R : numpy.ndarray, optional
        Rotation matrix from the ellipsoid frame to the lab frame with shape
        (3, 3).

    Returns
    -------
    substrate : disimpy.substrates._Substrate
        Substrate object.
    """
    semiaxes = utils._array("semiaxes", semiaxes, (3,))
    if np.any(semiaxes <= 0):
        raise ValueError("`semiaxes` must be positive.")
    R = utils._rotation("R", R)
    substrate = _Substrate("ellipsoid", semiaxes=semiaxes, R=R)
    return substrate


def mesh(
    vertices,
    faces,
    periodic,
    padding=np.zeros(3),
    init_pos="uniform",
    n_sv=np.array([50, 50, 50]),
    quiet=False,
    perm_prob=0,
):
    """Return a substrate object for diffusion restricted by a triangular mesh.
    The voxel is the axis-aligned bounding box of the triangles plus
    `padding`. The function moves the vertices so that the lower corner of the
    voxel is at the origin.

    Parameters
    ----------
    vertices : numpy.ndarray
        Vertices with shape (n_vertices, 3) in m.
    faces : numpy.ndarray
        Vertex indices of the triangles with shape (n_triangles, 3).
    periodic : bool
        If True, the voxel repeats periodically. If False, the voxel
        boundaries are impermeable surfaces.
    padding : numpy.ndarray, optional
        Space between the bounding box of the triangles and the voxel
        boundaries on both sides along each axis with shape (3,) in m.
    init_pos : numpy.ndarray or str, optional
        Initial positions of the walkers in the voxel with shape
        (n_walkers, 3) in m, or 'uniform', 'intra', or 'extra'. 'uniform'
        samples the positions from a uniform distribution in the voxel.
        'intra' and 'extra' sample the positions from a uniform distribution
        inside or outside the surface. They need a closed surface.
    n_sv : numpy.ndarray, optional
        Number of subvoxels along each axis with shape (3,). The subvoxels
        make the collision check faster.
    quiet : bool, optional
        If True, the function does not print its progress.
    perm_prob : float, optional
        Probability that a walker goes through a triangle when it hits it.
        The voxel boundaries of a non-periodic mesh are impermeable.

    Returns
    -------
    substrate : disimpy.substrates._Substrate
        Substrate object.
    """
    vertices = utils._array("vertices", vertices, ("n_vertices", 3))
    faces = utils._array("faces", faces, ("n_triangles", 3), np.int64)
    if len(faces) == 0:
        raise ValueError("`faces` must contain at least one triangle.")
    if np.any((faces < 0) | (faces >= len(vertices))):
        raise ValueError("`faces` must contain indices of `vertices`.")
    periodic = utils._bool("periodic", periodic)
    padding = utils._array("padding", padding, (3,))
    if np.any(padding < 0):
        raise ValueError("`padding` must not be negative.")
    if isinstance(init_pos, str):
        if init_pos not in ("uniform", "intra", "extra"):
            raise ValueError("`init_pos` must be 'uniform', 'intra', or 'extra'.")
    else:
        init_pos = utils._array("init_pos", init_pos, ("n_walkers", 3))
    n_sv = utils._array("n_sv", n_sv, (3,), np.int64)
    if np.any(n_sv < 1):
        raise ValueError("`n_sv` must be positive.")
    quiet = utils._bool("quiet", quiet)
    perm_prob = utils._real("perm_prob", perm_prob)
    if not 0 <= perm_prob <= 1:
        raise ValueError("`perm_prob` must be from 0 to 1.")
    if not quiet:
        print("Aligning the corner of the simulated voxel with the origin")
    shift = -np.min(vertices, axis=0) + padding
    vertices = vertices + shift
    if not quiet:
        print(f"Moved the vertices by {shift}")
    voxel_size = np.max(vertices, axis=0) + padding
    if not periodic:  # Add the voxel boundaries to the triangles
        voxel_vertices, voxel_faces = _aabb_to_mesh(np.zeros(3), voxel_size)
        faces = np.vstack((faces, voxel_faces + len(vertices)))
        vertices = np.vstack((vertices, voxel_vertices))
    substrate = _Substrate(
        "mesh",
        vertices=vertices,
        faces=faces,
        voxel_size=voxel_size,
        n_sv=n_sv,
        periodic=periodic,
        init_pos=init_pos,
        quiet=quiet,
        perm_prob=perm_prob,
    )
    return substrate


def _triangle_box_overlap(triangles, boxes):
    """Return a mask of the triangles that overlap the boxes (Akenine-Möller)."""

    # Move the boxes and the triangles so that the centres of the boxes are at
    # the origin
    c = (boxes[:, 0] + boxes[:, 1]) / 2
    h = np.abs(boxes[:, 1] - boxes[:, 0]) / 2
    v = triangles - c[:, np.newaxis]

    # Test the bounding boxes of the triangles against the boxes
    separated = np.all(v.min(axis=1) > h, axis=1) | np.all(v.max(axis=1) < -h, axis=1)

    # Test the planes of the triangles against the boxes
    f = v[:, [1, 2, 0]] - v
    normal = np.cross(f[:, 0], f[:, 1])
    signs = np.array(
        [
            [1, 1, 1],
            [-1, -1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [-1, 1, -1],
            [1, 1, -1],
            [-1, -1, 1],
        ]
    )
    dp = np.sum(
        normal[:, np.newaxis] * (v[:, np.newaxis, 0] - signs * h[:, np.newaxis]),
        axis=2,
    )
    behind = dp > 0
    separated |= np.all(dp != 0, axis=1) & (
        np.all(behind, axis=1) | ~np.any(behind, axis=1)
    )

    # Test the cross products of the box edges and the triangle edges
    for i in range(3):
        for j in range(3):
            a = np.cross(np.eye(3)[i], f[:, j])
            r = np.sum(h * np.abs(a), axis=1)
            p = np.sum(a[:, np.newaxis] * v, axis=2)
            separated |= (p.min(axis=1) > r) | (p.max(axis=1) < -r)
    return ~separated


def _mesh_space_subdivision(vertices, faces, voxel_size, n_sv):
    """Return the subvoxel boundaries and the triangles of each subvoxel."""
    edges = [np.linspace(0, voxel_size[i], n_sv[i] + 1) for i in range(3)]
    sv_triangles = []
    sv_indices = []
    for start in range(0, len(faces), 2**16):
        triangles = vertices[faces[start : start + 2**16]]

        # Find the subvoxels that the bounding box of each triangle overlaps
        lls = np.zeros((len(triangles), 3), dtype=np.int64)
        uls = np.zeros((len(triangles), 3), dtype=np.int64)
        for i in range(3):
            ll = np.searchsorted(edges[i], triangles[:, :, i].min(axis=1), "right")
            ul = np.searchsorted(edges[i], triangles[:, :, i].max(axis=1), "left")
            ll = np.clip(ll - 1, 0, n_sv[i])
            ul = np.clip(ul, 0, n_sv[i])
            flat = ll == ul  # Use one subvoxel for a flat bounding box
            ul[flat & (ll < n_sv[i])] += 1
            ll[flat & (ll == n_sv[i])] -= 1
            lls[:, i] = ll
            uls[:, i] = ul

        # Test each triangle against each subvoxel in its bounding box
        n = uls - lls
        counts = np.prod(n, axis=1)
        triangle = np.repeat(np.arange(len(triangles)), counts)
        k = np.arange(np.sum(counts)) - np.repeat(np.cumsum(counts) - counts, counts)
        n = n[triangle]
        x = lls[triangle, 0] + k // (n[:, 1] * n[:, 2])
        y = lls[triangle, 1] + k // n[:, 2] % n[:, 1]
        z = lls[triangle, 2] + k % n[:, 2]
        boxes = np.stack(
            (
                np.stack((edges[0][x], edges[1][y], edges[2][z]), axis=1),
                np.stack((edges[0][x + 1], edges[1][y + 1], edges[2][z + 1]), axis=1),
            ),
            axis=1,
        )
        overlap = _triangle_box_overlap(triangles[triangle], boxes)
        sv_triangles.append(start + triangle[overlap])
        sv_indices.append((x * n_sv[1] * n_sv[2] + y * n_sv[2] + z)[overlap])

    # Sort the triangles by subvoxel
    sv_triangles = np.concatenate(sv_triangles)
    sv_indices = np.concatenate(sv_indices)
    order = np.argsort(sv_indices, kind="stable")
    triangle_indices = sv_triangles[order].astype(np.int64)
    ends = np.cumsum(np.bincount(sv_indices, minlength=np.prod(n_sv)))
    subvoxel_indices = np.stack((ends - np.diff(ends, prepend=0), ends), axis=1)
    return *edges, triangle_indices, subvoxel_indices.astype(np.int64)


def _aabb_to_mesh(a, b):
    """Return the vertices and faces of the box from `a` to `b`."""
    vertices = np.array(
        [
            [a[0], a[1], a[2]],
            [b[0], a[1], a[2]],
            [b[0], b[1], a[2]],
            [b[0], b[1], b[2]],
            [a[0], b[1], b[2]],
            [a[0], a[1], b[2]],
            [a[0], b[1], a[2]],
            [b[0], a[1], b[2]],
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
    return vertices, faces
