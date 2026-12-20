"""Create substrate objects. A substrate object stores the simulated
microstructure."""

import math
import warnings

import numpy as np
from cuda.bindings.driver import CUresult
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda.cudadrv.driver import CudaAPIError

from . import _mesh, utils


class _Substrate:
    """Simulated microstructure."""

    def __init__(self, substrate_type, **kwargs):
        self.type = substrate_type
        if self.type == "sphere":
            self.radius = kwargs["radius"]
        elif self.type == "cylinder":
            self.radius = kwargs["radius"]
            self.orientation = kwargs["orientation"]
        elif self.type == "ellipsoid":
            self.semiaxes = kwargs["semiaxes"]
            self.R = kwargs["R"]
        elif self.type == "mesh":
            self._surface_checked = False
            self.n_membrane = kwargs["n_membrane"]
            self.vertices = kwargs["vertices"]
            self.faces = kwargs["faces"]
            self.voxel_size = kwargs["voxel_size"]
            self.periodic = kwargs["periodic"]
            self.init_pos = kwargs["init_pos"]
            self.n_sv = kwargs["n_sv"]
            self.permeability = kwargs["permeability"]
            self.triangle_indices = kwargs["triangle_indices"]
            self.subvoxel_offsets = kwargs["subvoxel_offsets"]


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
    axis goes through the origin.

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
    substrate = _Substrate("cylinder", radius=radius, orientation=orientation)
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
    n_sv=None,
    quiet=False,
    permeability=0,
):
    """Return a substrate object for diffusion restricted by a triangular mesh.
    Mesh construction needs an NVIDIA GPU. The voxel is the axis-aligned
    bounding box of the vertices plus `padding`. The function moves the
    vertices so that the lower corner of the voxel is at the origin.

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
        (n_walkers, 3) in m, or 'uniform', 'intra', or 'extra'. The function
        does not move the positions, so give them relative to the lower corner
        of the voxel. 'uniform' samples the positions from a uniform
        distribution in the voxel.
        'intra' and 'extra' sample the positions from a uniform distribution
        inside or outside the surface. A position is inside if a ray from it
        along the x-axis crosses the surface an odd number of times. Thus, the
        overlap of two closed surfaces is outside, and the space between two
        nested closed surfaces is inside. 'intra' and 'extra' need a surface
        in which each edge is shared by an even number of triangles. Only the
        edges on the voxel faces normal to the y-axis or the z-axis can be
        open. The check does not test if the openings on opposite faces of a
        periodic voxel agree.
    n_sv : numpy.ndarray, optional
        Number of subvoxels along each axis with shape (3,). The subvoxels
        make the collision check and the sampling of the initial positions
        faster. By default, the grid depends on the mean triangle area,
        the number of triangles and the available GPU memory. Give explicit
        counts to use the same grid on different machines.
    quiet : bool, optional
        If True, the function does not print its progress.
    permeability : float, optional
        Permeability of the triangles in m/s. A walker that hits a triangle
        goes through it with the probability p = x / (1 + x), where
        x = 2 * `permeability` * l / (3 * `diffusivity`), and
        l = sqrt(6 * `diffusivity` * `dt`) is the step length. The relation
        is accurate if p << 1. The simulation gives a warning if p > 0.05.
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
    if n_sv is not None:
        n_sv = utils._array("n_sv", n_sv, (3,), np.int64)
        if np.any(n_sv < 1):
            raise ValueError("`n_sv` must be positive.")
    quiet = utils._bool("quiet", quiet)
    permeability = utils._real("permeability", permeability)
    if permeability < 0:
        raise ValueError("`permeability` must not be negative.")
    if not quiet:
        print("Aligning the corner of the simulated voxel with the origin")
    shift = -np.min(vertices, axis=0) + padding
    vertices += shift
    if not quiet:
        print(f"Moved the vertices by {shift}")
    voxel_size = np.max(vertices, axis=0) + padding
    if np.any(voxel_size <= 0):
        raise ValueError("The voxel must have a positive size along each axis.")
    if not cuda.is_available():
        raise RuntimeError("Mesh subdivision needs an NVIDIA GPU.")
    free_bytes, total_bytes = cuda.current_context().get_memory_info()
    if n_sv is None:
        n_sv = _grid_size(vertices, faces, voxel_size, free_bytes)
    n_membrane = len(faces)
    if not periodic:  # Add the voxel boundaries to the triangles
        voxel_vertices, voxel_faces = _aabb_to_mesh(np.zeros(3), voxel_size)
        faces = np.vstack((faces, voxel_faces + len(vertices)))
        vertices = np.vstack((vertices, voxel_vertices))
    if not quiet:
        print(f"Dividing the mesh into {n_sv} subvoxels")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Grid size", module="numba_cuda_mlir")
        try:
            triangle_indices, subvoxel_offsets = _mesh.subdivide(
                vertices, faces, voxel_size, n_sv, n_membrane, total_bytes
            )
        except CudaAPIError as error:
            if error.code != CUresult.CUDA_ERROR_OUT_OF_MEMORY:
                raise
            raise MemoryError(
                "The mesh does not fit in GPU memory. Use a coarser grid."
            ) from error
    return _Substrate(
        "mesh",
        vertices=vertices,
        faces=faces,
        n_membrane=n_membrane,
        voxel_size=voxel_size,
        n_sv=n_sv,
        periodic=periodic,
        init_pos=init_pos,
        triangle_indices=triangle_indices,
        subvoxel_offsets=subvoxel_offsets,
        permeability=permeability,
    )


def _grid_size(vertices, faces, voxel_size, free_bytes):
    """Choose nearly cubic subvoxels and leave space for sampling and walking."""
    area = 0.0
    for start in range(0, len(faces), 2**16):
        triangles = vertices[faces[start : start + 2**16]]
        edges = triangles[:, 1:] - triangles[:, :1]
        area += np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).sum() / 2

    # Reserve one index per triangle. Use at most a quarter of the remaining
    # memory for offsets. A sparse mesh gains little from a very fine grid.
    remaining = int(free_bytes) - vertices.nbytes - faces.nbytes - 8 * len(faces)
    limit = min(max(2**23, 8 * len(faces)), max(1, remaining // 32))
    side = max(np.sqrt(area / len(faces)), np.cbrt(np.prod(voxel_size) / limit))
    counts = np.maximum(1, np.ceil(voxel_size / side)).astype(np.int64)
    # Rounding up can exceed the budget for a thin voxel.
    while math.prod(map(int, counts)) > 1.05 * limit:
        counts = (counts + 1) // 2
    return counts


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
