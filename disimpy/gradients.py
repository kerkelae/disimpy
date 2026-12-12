"""This module contains code for creating and manipulating gradient arrays.

Gradient arrays are numpy.ndarray instances with shape (number of measurements,
number of time points, 3). Gradient array elements are floats representing the
gradient magnitude in SI units (T/m). Time point `i` is at time `i * dt`, so a
gradient array with `n_t` time points has the duration `(n_t - 1) * dt`.
"""

import numpy as np

from . import utils

GAMMA = 267.513e6  # Gyromagnetic ratio of the simulated spins


def interpolate_gradient(gradient, dt, n_t):
    """Interpolate the gradient array to have `n_t` time points.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n of measurements, n of time points, 3).
    dt : float
        Duration of a time step in the gradient array.
    n_t : int
        The number of time points in the gradient array after interpolation.

    Returns
    -------
    interp_g : numpy.ndarray
        Interpolated gradient array.
    dt : float
        Duration of a time step in the interpolated gradient array.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    dt = utils._real("dt", dt)
    if dt <= 0:
        raise ValueError("`dt` must be positive.")
    n_t = utils._integer("n_t", n_t)
    if n_t < 2:
        raise ValueError("`n_t` must be at least 2.")
    T = dt * (gradient.shape[1] - 1)
    dt = T / (n_t - 1)
    interp_g = np.zeros((gradient.shape[0], n_t, 3))
    for i in range(gradient.shape[0]):
        for j in range(3):
            interp_g[i, :, j] = np.interp(
                np.linspace(0, T, n_t),
                np.linspace(0, T, gradient.shape[1]),
                gradient[i, :, j],
            )
    return interp_g, dt


def calc_q(gradient, dt):
    """Calculate the q-vector array corresponding to the gradient array.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n of measurements, n of time points, 3).
    dt : float
        Duration of a time step in the gradient array.

    Returns
    -------
    q : numpy.ndarray
        q-vector array.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    dt = utils._real("dt", dt)
    if dt <= 0:
        raise ValueError("`dt` must be positive.")
    q = GAMMA * np.concatenate(
        (
            np.zeros((gradient.shape[0], 1, 3)),
            np.cumsum(dt * (gradient[:, 1::, :] + gradient[:, 0:-1, :]) / 2, axis=1),
        ),
        axis=1,
    )
    return q


def calc_b(gradient, dt):
    """Calculate b-values of the gradient array.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n of measurements, n of time points, 3).
    dt : float
        Duration of a time step in gradient array.

    Returns
    -------
    b : numpy.ndarray
        b-values.
    """
    q = calc_q(gradient, dt)
    b = np.trapezoid(np.linalg.norm(q, axis=2) ** 2, axis=1, dx=dt)
    return b


def set_b(gradient, dt, b):
    """Scale the gradient array magnitude to correspond to given b-values.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n of measurements, n of time points, 3).
    dt : float
        Duration of a time step in gradient array.
    b : float or numpy.ndarray
        b-value or an array of b-values with length equal to n of measurements.

    Returns
    -------
    scaled_g : numpy.ndarray
        Scaled gradient array.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    dt = utils._real("dt", dt)
    if dt <= 0:
        raise ValueError("`dt` must be positive.")
    b = utils._array("b", np.broadcast_to(b, gradient.shape[:1]), ("n_measurements",))
    if np.any(b < 0):
        raise ValueError("`b` must not be negative.")
    b_0 = calc_b(gradient, dt)
    if np.any(np.isclose(b_0, 0)):
        raise ValueError("`gradient` must not contain measurements with b = 0.")
    ratio = b / b_0
    scaled_g = gradient * np.sqrt(ratio)[:, np.newaxis, np.newaxis]
    return scaled_g


def rotate_gradient(gradient, Rs):
    """Rotate the gradient array of each measurement according to the
    corresponding rotation matrix.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n of measurements, n of time points, 3).
    Rs : numpy.ndarray
        Rotation matrix array with shape (n of measurements, 3, 3).

    Returns
    -------
    g : numpy.ndarray
        Rotated gradient array.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    Rs = utils._array("Rs", Rs, (len(gradient), 3, 3))
    for i, R in enumerate(Rs):
        utils._rotation(f"Rs[{i}]", R)
    g = np.zeros(gradient.shape)
    for i, R in enumerate(Rs):
        g[i, :, :] = np.matmul(R, gradient[i, :, :].T).T
    return g


def pgse(delta, DELTA, n_t, bvals, bvecs):
    """Generate a pulsed gradient spin echo gradient array.

    Parameters
    ----------
    delta: float
        Diffusion encoding time.
    DELTA : float
        Diffusion time.
    n_t : int
        The number of time points in the generated gradient array.
    bvals : float or numpy.ndarray
        b-value or an array of b-values.
    bvecs : numpy.ndarray
        b-vector or array of b-vectors.

    Returns
    -------
    gradient : numpy.ndarray
        Gradient array.
    dt : float
        Duration of a time step in the gradient array.
    """
    gradient = np.zeros((1, int(1e6), 3))
    T = delta + DELTA
    dt = T / (gradient.shape[1] - 1)
    gradient[0, 1 : np.round(delta / dt).astype(int), 0] = 1
    gradient[0, -np.round(delta / dt).astype(int) : -1, 0] = -1
    gradient, dt = interpolate_gradient(gradient, dt, n_t)
    gradient = np.concatenate([gradient for _ in bvals], axis=0)
    gradient = set_b(gradient, dt, bvals)
    Rs = np.zeros((len(bvals), 3, 3))
    for i, bvec in enumerate(bvecs):
        Rs[i] = utils.vec2vec_rotmat(np.array([1.0, 0.0, 0.0]), bvec)
    gradient = rotate_gradient(gradient, Rs)
    return gradient, dt


def load_camino_scheme_file(path):
    """Generate a gradient array from a Camino general waveform scheme file. All
    waveforms must have the same number of steps and the same time step
    duration. For details, see
    http://camino.cs.ucl.ac.uk/index.php?n=Tutorials.GenwaveTutorial.

    Parameters
    ----------
    path : str
        Path to the Camino scheme file.

    Returns
    -------
    gradient : numpy.ndarray
        Gradient array.
    dt : float
        Duration of a time step in the gradient array.
    """
    with open(path) as file:
        if file.readline().strip() != "VERSION: GRADIENT_WAVEFORM":
            raise ValueError(
                "The scheme file must start with 'VERSION: GRADIENT_WAVEFORM'."
            )
    scheme = np.loadtxt(path, skiprows=1)
    dts = scheme[:, 1]
    if len(set(dts)) != 1:
        raise ValueError("All rows of the scheme file must have the same `dt`.")
    dt = dts[0]
    gradient = scheme[:, 2::].reshape(len(scheme), -1, 3)
    return gradient, dt
