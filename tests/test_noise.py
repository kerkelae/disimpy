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
