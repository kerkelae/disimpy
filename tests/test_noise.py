"""This module contains tests of the noise function."""

import numpy as np
import numpy.testing as npt

from disimpy import simulations


def test_add_noise_to_data():
    data = np.ones(int(1e5))
    for seed in [0, 1]:
        npt.assert_equal(
            simulations.add_noise_to_data(data, 0.1, seed=seed),
            simulations.add_noise_to_data(data, 0.1, seed=seed),
        )
    npt.assert_equal(
        np.all(
            simulations.add_noise_to_data(data, 0.1)
            != simulations.add_noise_to_data(data, 0.1)
        ),
        True,
    )


def test_add_noise_to_data_validation():
    for kwargs, error in [
        (dict(data="d"), TypeError),
        (dict(data=[1, np.nan]), ValueError),
        (dict(sigma="s"), TypeError),
        (dict(sigma=-0.1), ValueError),
        (dict(sigma=np.nan), ValueError),
        (dict(seed=0.5), TypeError),
        (dict(seed=True), TypeError),
        (dict(seed=2**32), ValueError),
    ]:
        npt.assert_raises(
            error,
            simulations.add_noise_to_data,
            **(dict(data=np.ones(10), sigma=0.1) | kwargs),
        )
    npt.assert_equal(simulations.add_noise_to_data([1, 2], 0, seed=0), [1, 2])
