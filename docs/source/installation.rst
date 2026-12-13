************
Installation
************

Requirements
############

You need an NVIDIA GPU and an NVIDIA driver. The CUDA toolkit comes from pip
packages, so you do not need to install it. Disimpy supports Linux and
Windows.

The extra that you install sets the CUDA version:

- :code:`cu13`: CUDA 13. You need driver version 580 or newer and a GPU with
  compute capability 7.5 or higher.
- :code:`cu12`: CUDA 12. You need driver version 525 or newer. Numba-CUDA-MLIR
  supports compute capability 7.0 or higher. The kernels also compile for
  compute capability 5.0 and 6.0, but Disimpy is not tested on these GPUs.

The compute capability of each GPU is on the `NVIDIA website
<https://developer.nvidia.com/cuda-gpus>`_.

Installation
############

Install Disimpy in a virtual environment. Select the extra that agrees with the
CUDA version of your driver. The command :code:`nvidia-smi` shows this version.
For CUDA 13:

.. code-block::

    pip install "disimpy[cu13]"

For CUDA 12:

.. code-block::

    pip install "disimpy[cu12]"

The plot functions in :code:`disimpy.utils` need Matplotlib. To install it,
add the :code:`plot` extra, for example :code:`pip install "disimpy[cu13,plot]"`.

To check the installation, simulate free diffusion. The two values must be
approximately equal (within about 0.002):

.. code-block:: python

    import numpy as np
    from disimpy import gradients, simulations, substrates

    gradient, dt = gradients.pgse(10e-3, 20e-3, 1000, [1e9], [[1, 0, 0]])
    signal = simulations.simulation(
        10**6, 2e-9, gradient, dt, substrates.free(), quiet=True
    )
    print(signal / 10**6, np.exp(-1e9 * 2e-9))

For advanced users
******************

You can also install Disimpy from source. You can specify a branch or a
commit:

.. code-block::

    pip install "disimpy[cu13] @ git+https://github.com/kerkelae/disimpy.git"

Automated tests
###############

The tests are in the repository and are not included in the package. To
confirm that the simulator works, clone the repository and run the tests:

.. code-block::

   git clone https://github.com/kerkelae/disimpy.git
   cd disimpy
   pip install -e ".[cu13]" --group test
   python -m pytest

The simulation tests need an NVIDIA GPU.
