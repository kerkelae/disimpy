"""This module contains general useful functions."""

import numbers

import numpy as np


def _real(name, value):
    """Return `value` as a float or raise an error if it is not a finite real."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"`{name}` must be a real number.")
    if not np.isfinite(value):
        raise ValueError(f"`{name}` must be finite.")
    return float(value)


def _integer(name, value):
    """Return `value` as an int or raise an error if it is not an integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"`{name}` must be an integer.")
    return int(value)


def _bool(name, value):
    """Return `value` as a bool or raise an error if it is not a bool."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"`{name}` must be a bool.")
    return bool(value)


def _array(name, value, shape, dtype=np.float64):
    """Return `value` as a contiguous `float64` or `int64` array or raise an
    error if it is not a finite real or integer array with shape `shape`. A
    string in `shape` is the name of a size that can have any value."""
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
    return np.ascontiguousarray(array, dtype=dtype)


def _rotation(name, value):
    """Return `value` as a `float64` array or raise an error if it is not a
    rotation matrix."""
    R = _array(name, value, (3, 3))
    if not np.allclose(R @ R.T, np.eye(3)) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError(f"`{name}` must be a rotation matrix.")
    return R


def vec2vec_rotmat(v, k):
    """Return a rotation matrix defining a rotation that aligns v with k.

    Parameters
    -----------
    v : numpy.ndarray
        1D array with length 3.
    k : numpy.ndarray
        1D array with length 3.

    Returns
    ---------
    R : numpy.ndarray
        3 by 3 rotation matrix.
    """
    v = _array("v", v, (3,))
    k = _array("k", k, (3,))
    if np.all(v == 0) or np.all(k == 0):
        raise ValueError("`v` and `k` must not be zero.")
    v = v / np.linalg.norm(v)
    k = k / np.linalg.norm(k)
    axis = np.cross(v, k)
    if np.linalg.norm(axis) < np.finfo(float).eps:
        if np.linalg.norm(v - k) > np.linalg.norm(v):
            return -np.eye(3)
        else:
            return np.eye(3)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(np.dot(v, k))
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    R = (
        np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.matmul(K, K)
    )  # Rodrigues' rotation formula
    return R


def show_traj(traj_file):
    """Plot walker trajectories saved in a trajectories file.

    Parameters
    ----------
    traj_file : str
        Path of a trajectories file where every line represents a time point
        and every line contains the positions as follows: walker_1_x walker_1_y
        walker_1_z walker_2_x walker_2_y walker_2_z...

    Returns
    -------
    None
    """
    trajectories = np.loadtxt(traj_file)
    trajectories = trajectories.reshape(
        (trajectories.shape[0], int(trajectories.shape[1] / 3), 3)
    )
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
    return


def show_mesh(substrate, seed=123):
    """Visualize a triangular mesh with random triangle colours.

    Parameters
    ----------
    substrate : disimpy.substrates._Substrate
        Substrate object containing the triangular mesh.
    seed : int, optional
        Seed for pseudorandom number generation.

    Returns
    -------
    None
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    np.random.seed(seed)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for idx in substrate.faces:
        tri = Poly3DCollection([substrate.vertices[idx]], alpha=0.5)
        tri.set_facecolor(np.random.random(3))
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
    return
