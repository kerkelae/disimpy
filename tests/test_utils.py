"""This module contains tests of the utils module."""

import numpy as np
import numpy.testing as npt

from disimpy import utils

SEED = 123


def test_vec2vec_rotmat():
    np.random.seed(SEED)
    for _ in range(1000):
        a = np.random.random(3) - 0.5
        a_norm = np.linalg.norm(a)
        b = np.random.random(3) - 0.5
        b_norm = np.linalg.norm(b)
        R = utils.vec2vec_rotmat(a, b)
        npt.assert_array_almost_equal(np.linalg.norm(a), a_norm)
        npt.assert_array_almost_equal(np.linalg.norm(b), b_norm)
        a = np.matmul(R, a)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        npt.assert_array_almost_equal(a, b)


def test_vec2vec_rotmat_parallel():
    rng = np.random.default_rng(SEED)
    for _ in range(1000):
        v = rng.random(3) - 0.5
        v /= np.linalg.norm(v)
        for k in [v, -v, v + 1e-9 * rng.random(3), -v + 1e-9 * rng.random(3)]:
            R = utils.vec2vec_rotmat(v, k)
            npt.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            npt.assert_allclose(np.linalg.det(R), 1)
            npt.assert_allclose(R @ v, k / np.linalg.norm(k), atol=1e-12)


def test__rotation():
    c = np.cos(np.pi / 4)
    R = np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
    npt.assert_allclose(utils._rotation("R", np.round(R, 5)), R, atol=1e-15)
