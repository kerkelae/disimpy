"""This module contains tests of the gradients module."""

from pathlib import Path

import numpy as np
import numpy.testing as npt

from disimpy import gradients, utils

DATA = Path(__file__).parent / "data"


def example_gradient():
    T = 80e-3
    gradient = np.zeros((1, 1000, 3))
    gradient[0, 1:201, 0] = 0.1
    gradient[0, -201:-1, 0] = -0.1
    dt = T / (gradient.shape[1] - 1)
    return gradient, dt


def test_interpolate_gradient():
    gradient, dt = example_gradient()
    n_t = int(1e5)
    interp_g, interp_dt = gradients.interpolate_gradient(gradient, dt, n_t)
    npt.assert_equal(interp_g.shape, (1, n_t, 3))
    npt.assert_allclose(interp_dt, dt * (gradient.shape[1] - 1) / (n_t - 1), rtol=1e-15)
    npt.assert_almost_equal(np.max(interp_g), np.max(gradient))
    npt.assert_almost_equal(np.min(interp_g), np.min(gradient))
    npt.assert_allclose(
        gradients.calc_b(interp_g, interp_dt) / gradients.calc_b(gradient, dt),
        1,
        rtol=1e-5,
    )
    npt.assert_raises(
        ValueError, gradients.interpolate_gradient, gradient[:, :1], dt, n_t
    )


def test_calc_q():
    gradient, dt = example_gradient()
    q = gradients.calc_q(gradient, dt)
    npt.assert_equal(q.shape, gradient.shape)
    npt.assert_equal(q[:, 0], 0)
    for i in np.linspace(0, gradient.shape[1] - 1, 10).astype(int):
        npt.assert_almost_equal(
            q[:, i, :],
            gradients.GAMMA * np.trapezoid(gradient[:, 0 : i + 1, :], dx=dt, axis=1),
        )


def test_calc_b():
    gradient, dt = example_gradient()
    b = gradients.calc_b(gradient, dt)
    npt.assert_almost_equal(b / 1.07507715e10, 1)
    # The b-value is the variance of the phases of the walkers divided by 2 * D
    # for the coarsest waveforms
    dt = 1e-3
    for waveform, desired in [([1, -1], 1 / 4), ([1, 0, -1], 1 / 2)]:
        gradient = np.array(waveform, dtype=float)[None, :, None] * [1, 0, 0]
        npt.assert_allclose(
            gradients.calc_b(gradient, dt), desired * gradients.GAMMA**2 * dt**3
        )


def test_set_b():
    gradient, dt = example_gradient()
    gradient = np.concatenate([gradient for i in range(5)], axis=0)
    b = 1e9
    scaled_g = gradients.set_b(gradient, dt, b)
    npt.assert_equal(np.isclose(gradients.calc_b(scaled_g, dt), b), True)
    bs = np.arange(5) * 1e10
    scaled_g = gradients.set_b(gradient, dt, bs)
    npt.assert_equal(np.isclose(gradients.calc_b(scaled_g, dt), bs), True)
    npt.assert_raises(ValueError, gradients.set_b, gradient=scaled_g, dt=dt, b=1e9)
    npt.assert_raises(ValueError, gradients.set_b, gradient=gradient, dt=dt, b=-1)
    npt.assert_raises(ValueError, gradients.set_b, gradient=gradient, dt=-dt, b=1)
    npt.assert_raises(TypeError, gradients.set_b, gradient="g", dt=dt, b=1)


def test_rotate_gradient():
    gradient, _ = example_gradient()
    k = np.array([0.1, 0.5, -0.9])
    R = utils.vec2vec_rotmat(np.array([1, 0, 0]), k)
    Rs = R[np.newaxis, :, :]
    rotated_g = gradients.rotate_gradient(gradient, Rs)
    d = rotated_g[0, 5, :]
    npt.assert_almost_equal(k / np.linalg.norm(k), d / np.linalg.norm(d))
    Rs = np.ones((1, 3, 3))
    npt.assert_raises(ValueError, gradients.rotate_gradient, gradient=gradient, Rs=Rs)


def test_pgse():
    delta = 15e-3
    DELTA = 50e-3
    bvals = np.array([0, 1e9, 2e9, 3e9])
    bvecs = np.array([[0, 0, 0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 1.0]])
    for n_t in [57, 1000]:
        gradient, dt = gradients.pgse(delta, DELTA, n_t, bvals, bvecs)
        npt.assert_equal(gradient.shape, (len(bvals), n_t, 3))
        npt.assert_almost_equal(dt, (delta + DELTA) / (n_t - 1))
        npt.assert_equal(np.all(gradient[0] == 0), True)
        npt.assert_allclose(gradients.calc_b(gradient, dt), bvals, rtol=1e-12)
        npt.assert_almost_equal(
            gradient[1:, 0] / np.linalg.norm(gradient[1:, 0], axis=1)[:, np.newaxis],
            bvecs[1:] / np.linalg.norm(bvecs[1:], axis=1)[:, np.newaxis],
        )
        # The area of each pulse is delta and the waveform is refocused
        q = gradients.calc_q(gradient, dt)
        G = np.linalg.norm(gradient[1:, 0], axis=1)
        npt.assert_allclose(
            np.linalg.norm(q[1:, (n_t - 1) // 2], axis=1),
            gradients.GAMMA * G * delta,
            rtol=1e-12,
        )
        npt.assert_allclose(q[:, -1] / (gradients.GAMMA * 1e-3), 0, atol=1e-12)
    # The amplitude agrees with b = gamma^2 G^2 delta^2 (DELTA - delta / 3)
    gradient, dt = gradients.pgse(delta, DELTA, 1000, bvals, bvecs)
    npt.assert_allclose(
        np.linalg.norm(gradient[1:, 0], axis=1),
        np.sqrt(bvals[1:] / (gradients.GAMMA**2 * delta**2 * (DELTA - delta / 3))),
        rtol=1e-5,
    )
    for args, error in [
        ((0, DELTA, 100, bvals, bvecs), ValueError),
        ((delta, delta / 2, 100, bvals, bvecs), ValueError),
        ((delta, DELTA, 1, bvals, bvecs), ValueError),
        ((delta, DELTA, 100, -bvals, bvecs), ValueError),
        ((delta, DELTA, 100, bvals, bvecs[:2]), ValueError),
        ((delta, DELTA, 100, bvals[::-1], bvecs), ValueError),
        ((delta, DELTA, 100.0, bvals, bvecs), TypeError),
    ]:
        npt.assert_raises(error, gradients.pgse, *args)


def test_load_camino_scheme_file():
    gradient = np.zeros((1, 100, 3))
    gradient[0, 1:30, 0] = 1
    gradient[0, 70:99, 0] = -1
    T = 80e-3
    n_t = int(1e3)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, n_t)
    bs = np.linspace(0, 3e9, 100)
    gradient = np.concatenate([gradient for _ in bs], axis=0)
    gradient = gradients.set_b(gradient, dt, bs)
    gradient_camino, dt_camino = gradients.load_camino_scheme_file(
        DATA / "camino.scheme"
    )
    npt.assert_almost_equal(gradient_camino, gradient)
    npt.assert_almost_equal(dt_camino, dt)


def test_load_camino_scheme_file_one_measurement(tmp_path):
    gradient = np.arange(12.0).reshape(1, 4, 3)
    path = tmp_path / "one.scheme"
    values = " ".join(str(value) for value in gradient.ravel())
    path.write_text(f"VERSION: GRADIENT_WAVEFORM\n4 0.001 {values}\n")
    gradient_camino, dt_camino = gradients.load_camino_scheme_file(path)
    npt.assert_equal(gradient_camino, gradient)
    npt.assert_equal(dt_camino, 1e-3)
