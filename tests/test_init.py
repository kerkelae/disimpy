"""This module contains tests of the package initialisation."""

import subprocess
import sys


def test_import_does_not_change_warning_filters():
    # numba-cuda-mlir adds its own filters, so import it first
    code = (
        "import warnings, numba_cuda_mlir; filters = list(warnings.filters); "
        "import disimpy; assert warnings.filters == filters"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
