************
Installation
************

Hardware requirements
#####################

You need an Nvidia CUDA-capable GPU with compute capability 2.0 or above with
the appropriate Nvidia driver. You can check if your GPU is supported on
`Nvidia's website <https://developer.nvidia.com/cuda-gpus>`_.

Software requirements
#####################

You need the CUDA Toolkit (version 8.0 or above), which can be installed `using
Conda <https://numba.pydata.org/numba-doc/dev/cuda/overview.html#software>`_
(recommended) or from `Nvidia <https://developer.nvidia.com/cuda-toolkit>`_.
Make sure that the version you install supports your Nvidia driver or upgrade
the driver. The driver requirements of each CUDA Toolkit version can be found in
the `release notes <https://developer.nvidia.com/cuda-toolkit-archive>`_. If you
use the CUDA Toolkit not installed by Conda and encounter issues, check that the
`installation path is configured so that Numba can access it
<https://numba.pydata.org/numba-doc/dev/cuda/overview.html#setting-cuda-installation-path>`_.

Installation
############

It is strongly recommended to install Disimpy in a virtual environment. The
most recent release can be installed with pip:

.. code-block::

    pip install disimpy

For advanced users
******************

The package can also be installed directly from source (note that you can
specify things such as branch and commit):

.. code-block::

    pip install git+https://github.com/kerkelae/disimpy.git

Automated tests
###############

The tests are in the repository and are not included in the package. To
confirm that the simulator works, clone the repository and run the tests:

.. code-block::

   git clone https://github.com/kerkelae/disimpy.git
   cd disimpy
   pip install -e . --group test
   python -m pytest

The simulation tests need an NVIDIA GPU.
