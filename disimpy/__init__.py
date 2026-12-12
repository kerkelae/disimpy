# Numba warns about GPU under-utilization and, at least in version 5.7.0, importing
# numba.cuda.random leads to many deprecation warnings. Let's ignore these:

import warnings
from importlib.metadata import version

from numba.core.errors import NumbaDeprecationWarning, NumbaPerformanceWarning

warnings.simplefilter("ignore", category=NumbaDeprecationWarning)
warnings.simplefilter("ignore", category=NumbaPerformanceWarning)

from . import gradients, simulations, substrates, utils  # noqa: E402

__all__ = ["gradients", "simulations", "substrates", "utils"]
__version__ = version("disimpy")
