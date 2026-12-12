from importlib.metadata import version

from . import gradients, simulations, substrates, utils

__all__ = ["gradients", "simulations", "substrates", "utils"]
__version__ = version("disimpy")
