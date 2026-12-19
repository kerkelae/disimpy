"""Rotations, plots, and input checks."""

import numbers

import numpy as np


def _real(name, value):
    """Return `value` as a float or raise an error."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"`{name}` must be a real number.")
    if not np.isfinite(value):
        raise ValueError(f"`{name}` must be finite.")
    return float(value)


def _integer(name, value):
    """Return `value` as an int or raise an error."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"`{name}` must be an integer.")
    return int(value)


def _bool(name, value):
    """Return `value` as a bool or raise an error."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"`{name}` must be a bool.")
    return bool(value)


def _array(name, value, shape, dtype=np.float64):
    """Return `value` as a contiguous array with `shape` or raise an error."""
    array = np.asarray(value)
    integer = dtype == np.int64
    if array.dtype.kind not in ("iu" if integer else "iuf"):
        raise TypeError(
            f"`{name}` must be {'an integer' if integer else 'a real'} array."
        )
    if array.ndim != len(shape) or any(
        isinstance(n, int) and n != m for n, m in zip(shape, array.shape)
    ):
        names = ", ".join(str(n) for n in shape) + ("," if len(shape) == 1 else "")
        raise ValueError(f"`{name}` must have shape ({names}).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"`{name}` must be finite.")
    return np.array(array, dtype=dtype, order="C")


def _rotation(name, value):
    """Return the rotation matrix nearest to `value` or raise an error."""
    R = _array(name, value, (3, 3))
    if not np.allclose(R @ R.T, np.eye(3)) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError(f"`{name}` must be a rotation matrix.")
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def vec2vec_rotmat(v, k):
    """Return the rotation matrix that rotates the direction of `v` to the
    direction of `k`.

    Parameters
    ----------
    v : numpy.ndarray
        Vector with shape (3,).
    k : numpy.ndarray
        Vector with shape (3,).

    Returns
    -------
    R : numpy.ndarray
        Rotation matrix with shape (3, 3).
    """
    v = _array("v", v, (3,))
    k = _array("k", k, (3,))
    if np.all(v == 0) or np.all(k == 0):
        raise ValueError("`v` and `k` must not be zero.")
    v = v / np.linalg.norm(v)
    k = k / np.linalg.norm(k)
    axis = np.cross(v, k)
    axis -= np.dot(axis, v) * v  # Remove the rounding error along `v`
    sin = np.linalg.norm(axis)
    cos = np.dot(v, k)
    if sin < np.finfo(float).eps:
        if cos > 0:
            return np.eye(3)
        # Rotate by pi around an axis that is perpendicular to `v`
        axis = np.cross(v, np.eye(3)[np.argmin(np.abs(v))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis /= sin
    angle = np.arctan2(sin, cos)
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    R = (
        np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.matmul(K, K)
    )  # Rodrigues' rotation formula
    return R


def show_traj(traj_file):
    """Plot the walker trajectories in a trajectory file.

    Parameters
    ----------
    traj_file : str or os.PathLike
        Path of a `.npy` trajectory file of `disimpy.simulations.simulation`.
    """
    trajectories = np.load(traj_file)
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for i in range(trajectories.shape[1]):
        ax.plot(
            trajectories[:, i, 0],
            trajectories[:, i, 1],
            trajectories[:, i, 2],
            alpha=0.5,
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.ticklabel_format(style="sci", scilimits=(0, 0))
    fig.tight_layout()
    plt.show()


def show_mesh(substrate, seed=123):
    """Plot a triangular mesh with random triangle colours.

    Parameters
    ----------
    substrate : disimpy.substrates._Substrate
        Mesh substrate object.
    seed : int, optional
        Seed of the random number generator of the colours.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    rng = np.random.default_rng(seed)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for idx in substrate.faces:
        tri = Poly3DCollection([substrate.vertices[idx]], alpha=0.5)
        tri.set_facecolor(rng.random(3))
        ax.add_collection3d(tri)
    ax.set_xlim([0, substrate.voxel_size[0]])
    ax.set_ylim([0, substrate.voxel_size[1]])
    ax.set_zlim([0, substrate.voxel_size[2]])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.ticklabel_format(style="sci", scilimits=(0, 0))
    fig.tight_layout()
    plt.show()
