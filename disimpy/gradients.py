"""Create gradient arrays and calculate q-vectors and b-values.

A gradient array has the shape (n_measurements, n_t, 3) and contains the
gradient in T/m at each time point. Time point `i` is at time `i * dt`, so a
gradient array with `n_t` time points has the duration `(n_t - 1) * dt`.
"""

import numpy as np

from . import utils

GAMMA = 267.513e6  # Gyromagnetic ratio of the proton in rad/s/T


def interpolate_gradient(gradient, dt, n_t):
    """Interpolate a gradient array linearly to `n_t` time points.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.
    n_t : int
        Number of time points after the interpolation.

    Returns
    -------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step of the interpolated gradient array in s.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    if gradient.shape[1] < 2:
        raise ValueError("`gradient` must have at least two time points.")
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
    """Calculate the q-vectors at the time points with the trapezoidal rule.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.

    Returns
    -------
    q : numpy.ndarray
        q-vectors with shape (n_measurements, n_t, 3) in rad/m.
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
    """Calculate the b-values of the phases that the simulation calculates.
    The simulation adds the phases at the time points with the weights of the
    trapezoidal rule. Thus, the b-value is the sum of `dt * |q_s|**2` over the
    time steps `s`, where `q_s` is gamma * dt times the sum of the gradient
    from time point 0 to time point `s`, with half the weight on time point 0.
    The b-value converges to the integral of `|q(t)|**2` as `dt` decreases.
    The signal attenuation follows the b-value only if the gradient is
    refocused, that is, if the q-vector at the last time point is zero.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.

    Returns
    -------
    b : numpy.ndarray
        b-values with shape (n_measurements,) in s/m^2.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    dt = utils._real("dt", dt)
    if dt <= 0:
        raise ValueError("`dt` must be positive.")
    w = np.ones(gradient.shape[1])
    w[[0, -1]] = 0.5
    q = GAMMA * dt * np.cumsum(w[:, np.newaxis] * gradient, axis=1)[:, :-1]
    b = dt * np.sum(q**2, axis=(1, 2))
    return b


def set_b(gradient, dt, b):
    """Scale a gradient array so that it has the given b-values.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.
    b : float or numpy.ndarray
        b-value or b-values with shape (n_measurements,) in s/m^2.

    Returns
    -------
    gradient : numpy.ndarray
        Scaled gradient array with shape (n_measurements, n_t, 3) in T/m.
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
    return gradient * np.sqrt(b / b_0)[:, np.newaxis, np.newaxis]


def rotate_gradient(gradient, Rs):
    """Rotate the gradient of each measurement with its rotation matrix.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    Rs : numpy.ndarray
        Rotation matrices with shape (n_measurements, 3, 3).

    Returns
    -------
    gradient : numpy.ndarray
        Rotated gradient array with shape (n_measurements, n_t, 3) in T/m.
    """
    gradient = utils._array("gradient", gradient, ("n_measurements", "n_t", 3))
    Rs = utils._array("Rs", Rs, (len(gradient), 3, 3))
    Rs = np.array([utils._rotation(f"Rs[{i}]", R) for i, R in enumerate(Rs)])
    return np.einsum("mij,mtj->mti", Rs, gradient)


def pgse(delta, DELTA, n_t, bvals, bvecs):
    """Generate a pulsed gradient spin echo gradient array with rectangular
    pulses. The first pulse is from 0 to `delta` and the second pulse is from
    `DELTA` to `DELTA + delta`.

    Parameters
    ----------
    delta : float
        Pulse duration in s.
    DELTA : float
        Pulse separation (from the start of the first pulse to the start of the
        second pulse) in s.
    n_t : int
        Number of time points.
    bvals : float or numpy.ndarray
        b-values with shape (n_measurements,) in s/m^2.
    bvecs : numpy.ndarray
        Directions of the gradient with shape (n_measurements, 3). A direction
        can be zero if its b-value is zero.

    Returns
    -------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.
    """
    delta = utils._real("delta", delta)
    DELTA = utils._real("DELTA", DELTA)
    if not 0 < delta <= DELTA:
        raise ValueError("`delta` must be positive and not larger than `DELTA`.")
    n_t = utils._integer("n_t", n_t)
    if n_t < 2:
        raise ValueError("`n_t` must be at least 2.")
    bvals = utils._array("bvals", np.atleast_1d(bvals), ("n_measurements",))
    if np.any(bvals < 0):
        raise ValueError("`bvals` must not be negative.")
    bvecs = utils._array("bvecs", np.atleast_2d(bvecs), (len(bvals), 3))
    norms = np.linalg.norm(bvecs, axis=1)
    if np.any((norms == 0) & (bvals > 0)):
        raise ValueError("`bvecs` must not be zero if the b-value is positive.")

    # Each sample is the fraction of its trapezoidal-rule interval that a pulse
    # covers, so that the area of each pulse is exactly `delta`
    T = delta + DELTA
    dt = T / (n_t - 1)
    t = np.linspace(0, T, n_t)
    lo = np.maximum(t - dt / 2, 0)
    hi = np.minimum(t + dt / 2, T)
    pulse_1 = np.clip(np.minimum(hi, delta) - lo, 0, None) / (hi - lo)
    pulse_2 = np.clip(hi - np.maximum(lo, DELTA), 0, None) / (hi - lo)
    waveform = (pulse_1 - pulse_2)[np.newaxis, :, np.newaxis] * np.array([1.0, 0, 0])
    amplitudes = np.sqrt(bvals / calc_b(waveform, dt)[0])
    directions = np.divide(
        bvecs,
        norms[:, np.newaxis],
        out=np.zeros_like(bvecs),
        where=norms[:, np.newaxis] > 0,
    )
    gradient = (
        amplitudes[:, np.newaxis, np.newaxis]
        * waveform[:, :, 0:1]
        * directions[:, np.newaxis, :]
    )
    return gradient, dt


def load_camino_scheme_file(path):
    """Load a gradient array from a Camino general waveform scheme file. All
    waveforms must have the same number of time points and the same time step.
    See http://camino.cs.ucl.ac.uk/index.php?n=Tutorials.GenwaveTutorial.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the scheme file.

    Returns
    -------
    gradient : numpy.ndarray
        Gradient array with shape (n_measurements, n_t, 3) in T/m.
    dt : float
        Duration of a time step in s.
    """
    with open(path) as file:
        if file.readline().strip() != "VERSION: GRADIENT_WAVEFORM":
            raise ValueError(
                "The scheme file must start with 'VERSION: GRADIENT_WAVEFORM'."
            )
    scheme = np.loadtxt(path, skiprows=1, ndmin=2)
    dts = scheme[:, 1]
    if len(set(dts)) != 1:
        raise ValueError("All rows of the scheme file must have the same `dt`.")
    dt = dts[0]
    gradient = scheme[:, 2::].reshape(len(scheme), -1, 3)
    return gradient, dt
