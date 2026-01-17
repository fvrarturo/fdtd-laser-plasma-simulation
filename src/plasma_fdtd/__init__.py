"""
1D FDTD laser-plasma interaction simulation package.
"""

from .fdtd_1d import FDTD1D
from .ionization_adk import ADKIonizer, create_ionizer
from .plasma_current import PlasmaCurrent
from .diagnostics import Diagnostics
from .spectrum import (
    compute_spectrum, find_spectral_peak, compute_wavelength_shift,
    compute_theoretical_wavelength_shift, analyze_transmitted_pulse
)

__version__ = "1.0.0"

