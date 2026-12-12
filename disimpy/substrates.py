"""Create substrate objects. A substrate object stores the simulated
microstructure."""

import numba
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


@numba.jit(nopython=True)
def _cross_product(a, b):
    """Return the cross product of two vectors of length 3."""
    c = np.zeros(3)
    c[0] = a[1] * b[2] - a[2] * b[1]
    c[1] = a[2] * b[0] - a[0] * b[2]
    c[2] = a[0] * b[1] - a[1] * b[0]
    return c


@numba.jit(nopython=True)
def _dot_product(a, b):
    """Return the dot product of two vectors of length 3."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@numba.jit(nopython=True)
def _triangle_box_overlap(triangle, box):
    """Return True if a triangle overlaps a box (Akenine-Möller)."""

    # Move the box and triangle so that the box's centre is at the origin
    c = np.array([np.mean(box[:, i]) for i in range(3)])
    h = np.abs(box[1] - box[0]) / 2
    v = triangle - c
    e = np.eye(3)

    # Test the triangle AABB against the box
    box_aabb = np.array(
        [[np.min(v[:, i]) for i in range(3)], [np.max(v[:, i]) for i in range(3)]]
    )
    if np.all(box_aabb[0] > h) or np.all(box_aabb[1] < -h):
        return False

    # Test the plane in which the triangle is against the box
    f = np.array(
        [
            [v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]],
            [v[2, 0] - v[1, 0], v[2, 1] - v[1, 1], v[2, 2] - v[1, 2]],
            [v[0, 0] - v[2, 0], v[0, 1] - v[2, 1], v[0, 2] - v[2, 2]],
        ]
    )
    normal = _cross_product(f[0], f[1])
    corners = np.array(
        [
            [h[0], h[1], h[2]],
            [-h[0], -h[1], -h[2]],
            [-h[0], h[1], h[2]],
            [h[0], -h[1], -h[2]],
            [h[0], -h[1], h[2]],
            [-h[0], h[1], -h[2]],
            [h[0], h[1], -h[2]],
            [-h[0], -h[1], h[2]],
        ]
    )
    in_plane = False
    behind = np.zeros(8, dtype=numba.boolean)
    for i, point in enumerate(corners):
        dp = _dot_product(normal, v[0] - point)
        if dp == 0:
            in_plane = True
        else:
            behind[i] = _dot_product(normal, v[0] - point) > 0
    if not in_plane and (np.all(behind) or np.all(~behind)):
        return False

    # Test the triangle against the box
    p = np.zeros(3)
    for i in range(3):
        for j in range(3):
            a = _cross_product(e[i], f[j])
            r = _dot_product(h, np.abs(a))
            for k in range(3):
                p[k] = _dot_product(a, v[k])
            if np.min(p) > r or np.max(p) < -r:
                return False
    return True


@numba.jit(nopython=True)
def _interval_sv_overlap(xs, x1, x2):
    """Return the subvoxel index range that overlaps [x1, x2]."""
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    if xmin <= xs[0]:
        ll = 0
    elif xmin >= xs[-1]:
        ll = len(xs) - 1
    else:
        ll = 0
        for i, x in enumerate(xs):
            if x > xmin:
                ll = i - 1
                break
    if xmax >= xs[-1]:
        ul = len(xs) - 1
    elif xmax <= xs[0]:
        ul = 0
    else:
        ul = len(xs) - 1
        for i, x in enumerate(xs):
            if not x < xmax:
                ul = i
                break
    if ll != ul:
        return ll, ul
    else:
        if ll != len(xs) - 1:
            return ll, ul + 1
        else:
            return ll - 1, ul


@numba.jit(nopython=True)
def _triangle_aabb(triangle):
    """Return the axis-aligned bounding box of a triangle."""
    aabb = np.zeros((2, 3))
    for i in range(3):
        aabb[0, i] = np.min(triangle[:, i])
        aabb[1, i] = np.max(triangle[:, i])
    return aabb


@numba.jit(nopython=True)
def _box_subvoxel_overlap(box, xs, ys, zs):
    """Return the subvoxel index ranges that a box overlaps."""
    subvoxels = np.zeros((3, 2), dtype=np.int64)
    for i, a in enumerate([xs, ys, zs]):
        subvoxels[i] = _interval_sv_overlap(a, box[0, i], box[1, i])
    return subvoxels


def _mesh_space_subdivision(vertices, faces, voxel_size, n_sv):
    """Return the subvoxel boundaries and the triangles of each subvoxel."""

    # Define the subvoxel boundaries
    xs = np.linspace(0, voxel_size[0], n_sv[0] + 1)
    ys = np.linspace(0, voxel_size[1], n_sv[1] + 1)
    zs = np.linspace(0, voxel_size[2], n_sv[2] + 1)
    relevant_triangles = [[] for _ in range(np.prod(n_sv))]

    # Loop over the triangles
    for i, idx in enumerate(faces):
        triangle = vertices[idx]
        subvoxels = _box_subvoxel_overlap(_triangle_aabb(triangle), xs, ys, zs)
        for x in range(subvoxels[0, 0], subvoxels[0, 1]):
            for y in range(subvoxels[1, 0], subvoxels[1, 1]):
                for z in range(subvoxels[2, 0], subvoxels[2, 1]):
                    box = np.array(
                        [[xs[x], ys[y], zs[z]], [xs[x + 1], ys[y + 1], zs[z + 1]]]
                    )
                    if _triangle_box_overlap(triangle, box):
                        subvoxel = x * n_sv[1] * n_sv[2] + y * n_sv[2] + z
                        relevant_triangles[subvoxel].append(i)

    # Make the final arrays
    triangle_indices = []
    subvoxel_indices = np.zeros((len(relevant_triangles), 2))
    counter = 0
    for i, triangles in enumerate(relevant_triangles):
        triangle_indices += triangles
        subvoxel_indices[i, 0] = counter
        subvoxel_indices[i, 1] = counter + len(triangles)
        counter += len(triangles)
    triangle_indices = np.array(triangle_indices, dtype=np.int64)
    subvoxel_indices = subvoxel_indices.astype(np.int64)
    return xs, ys, zs, triangle_indices, subvoxel_indices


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
