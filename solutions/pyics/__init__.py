"""
    PyICS

    Framework for the UvA bachelor course `Introduction Computational Science'.
    Contains functionality for creating, visualizing and testing simulations.
    See documentation of `Model' for more details.
"""

# Placeholder file to make the `pyics' directory a python module.
# Additionally, we expose the GUI and Model as direct members of this module, so
# scripts can do
#   >>> from pyics import GUI, Model

from .pycx_gui import GUI
from .model import Model

# When importing everything (from pyics import *) limit it so useful stuff.
__all__ = ['GUI', 'Model']
