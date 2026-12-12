************
Installation
************

Requirements
############

You need an NVIDIA GPU and an NVIDIA driver. The CUDA toolkit comes from pip
packages, so you do not need to install it. Disimpy supports Linux and
Windows.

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
