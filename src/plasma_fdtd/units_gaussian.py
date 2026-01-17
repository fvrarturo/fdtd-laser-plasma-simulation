"""
Unit conversion utilities for Gaussian and SI units.

This module handles conversions between Gaussian and SI units as specified
in the paper's appendix. All physical constants are provided in both systems.
"""

import numpy as np

# ============================================================================
# Fundamental Constants (SI units)
# ============================================================================

# Speed of light
c = 2.99792458e8  # m/s

# Vacuum permittivity and permeability
epsilon_0 = 8.854187817e-12  # F/m (C^2/(N m^2))
mu_0 = 4.0 * np.pi * 1e-7  # H/m (N/A^2)

# Elementary charge
q_e = 1.602176634e-19  # C

# Electron mass
m_e = 9.1093837015e-31  # kg

# Planck constant
hbar = 1.054571817e-34  # J s
h = 2.0 * np.pi * hbar  # J s

# Atomic unit of electric field
E_atomic = 5.142206e11  # V/m (m_e^2 e^5 / (hbar^4))

# ADK constants (from instructions2.md)
omega_au = 4.1e16  # s^-1 (atomic unit frequency)
E_au = 5.142e11  # V/m (atomic unit of electric field)
U_H = 13.6  # eV (hydrogen ionization potential)

# ============================================================================
# Conversion Factors
# ============================================================================

# Gaussian to SI conversions
def gauss_to_si_field(E_gauss):
    """
    Convert electric field from Gaussian units to SI.
    
    In Gaussian units: [E] = statvolt/cm
    In SI: [E] = V/m
    
    1 statvolt/cm = 2.99792458e4 V/m
    """
    return E_gauss * 2.99792458e4  # V/m


def si_to_gauss_field(E_si):
    """Convert electric field from SI to Gaussian units."""
    return E_si / 2.99792458e4


def gauss_to_si_intensity(I_gauss):
    """
    Convert intensity from Gaussian units to SI.
    
    In Gaussian: [I] = erg/(cm^2 s)
    In SI: [I] = W/m^2
    
    1 erg/(cm^2 s) = 1e-3 W/m^2
    """
    return I_gauss * 1e-3  # W/m^2


def si_to_gauss_intensity(I_si):
    """Convert intensity from SI to Gaussian units."""
    return I_si / 1e-3


# ============================================================================
# Field-Intensity Relationships
# ============================================================================

def intensity_to_field_amplitude(I, units='SI'):
    """
    Convert peak intensity to electric field amplitude.
    
    In SI: I = (1/2) * c * epsilon_0 * E^2
    E = sqrt(2 * I / (c * epsilon_0))
    
    In Gaussian: I = (c/(8*pi)) * E^2
    E = sqrt(8*pi*I/c)
    
    Parameters
    ----------
    I : float
        Peak intensity (W/cm^2 in SI, erg/(cm^2 s) in Gaussian)
    units : str
        'SI' or 'Gaussian'
        
    Returns
    -------
    E_0 : float
        Electric field amplitude (V/m in SI, statvolt/cm in Gaussian)
    """
    if units == 'SI':
        # I in W/cm^2 -> W/m^2
        I_w_per_m2 = I * 1e4
        E_0 = np.sqrt(2.0 * I_w_per_m2 / (c * epsilon_0))  # V/m
        return E_0
    elif units == 'Gaussian':
        # I in erg/(cm^2 s)
        I_erg = I
        E_0 = np.sqrt(8.0 * np.pi * I_erg / c)  # statvolt/cm
        return E_0
    else:
        raise ValueError("units must be 'SI' or 'Gaussian'")


def field_amplitude_to_intensity(E_0, units='SI'):
    """
    Convert electric field amplitude to peak intensity.
    
    Parameters
    ----------
    E_0 : float
        Electric field amplitude
    units : str
        'SI' or 'Gaussian'
        
    Returns
    -------
    I : float
        Peak intensity
    """
    if units == 'SI':
        # E_0 in V/m -> I in W/m^2 -> W/cm^2
        I_w_per_m2 = 0.5 * c * epsilon_0 * E_0**2
        return I_w_per_m2 * 1e-4  # W/cm^2
    elif units == 'Gaussian':
        # E_0 in statvolt/cm -> I in erg/(cm^2 s)
        I_erg = c / (8.0 * np.pi) * E_0**2
        return I_erg
    else:
        raise ValueError("units must be 'SI' or 'Gaussian'")


# ============================================================================
# Dimensionless Parameters
# ============================================================================

def compute_a0(E_0, lambda_0):
    """
    Compute dimensionless vector potential a0.
    
    a0 = e*E0/(m_e*c*omega)
      = e*E0*lambda0/(2*pi*m_e*c^2)
    
    This parameter indicates relativistic regime when a0 >= 1.
    
    Parameters
    ----------
    E_0 : float
        Electric field amplitude (V/m)
    lambda_0 : float
        Center wavelength (m)
        
    Returns
    -------
    a0 : float
        Dimensionless vector potential
    """
    omega = 2.0 * np.pi * c / lambda_0
    a0 = q_e * E_0 / (m_e * c * omega)
    return a0


def compute_CFL(dz, dt):
    """
    Compute Courant-Friedrichs-Lewy number.
    
    CFL = c * dt / dz
    
    Must be <= 1 for stability in 1D FDTD.
    
    Parameters
    ----------
    dz : float
        Spatial step (m)
    dt : float
        Time step (s)
        
    Returns
    -------
    CFL : float
        CFL number
    """
    return c * dt / dz


# ============================================================================
# Wavelength Shift Formula Constants
# ============================================================================

def omega_from_lambda_nm(lam_nm):
    """
    Compute angular frequency from wavelength.
    
    omega = 2*pi*c / lambda
    """
    return 2 * np.pi * c / (lam_nm * 1e-9)


def k_from_lambda_nm(lam_nm):
    """
    Compute wavenumber from wavelength.
    
    k = 2*pi / lambda
    """
    return 2 * np.pi / (lam_nm * 1e-9)


def compute_wavelength_shift_coefficient(lambda_0):
    """
    Compute prefactor for theoretical wavelength shift formula.
    
    Delta_lambda = -C * integral(partial_t n_e dz)
    
    In SI units, the coefficient must include the 1/(4*pi*epsilon_0)
    factor from Coulomb's constant, yielding:
        C = q_e^2 * lambda_0^3 / (8 * pi^2 * epsilon_0 * c^3 * m_e)
    
    Parameters
    ----------
    lambda_0 : float
        Center wavelength (m)
        
    Returns
    -------
    C : float
        Coefficient (m^4/s)
    """
    C = (q_e**2 * lambda_0**3) / (8.0 * np.pi**2 * epsilon_0 * c**3 * m_e)
    return C


# ============================================================================
# Unit Conversion Helpers
# ============================================================================

def wavelength_nm_to_m(lambda_nm):
    """Convert wavelength from nm to m."""
    return lambda_nm * 1e-9


def wavelength_m_to_nm(lambda_m):
    """Convert wavelength from m to nm."""
    return lambda_m * 1e9


def time_fs_to_s(t_fs):
    """Convert time from fs to s."""
    return t_fs * 1e-15


def time_s_to_fs(t_s):
    """Convert time from s to fs."""
    return t_s * 1e15


def length_um_to_m(L_um):
    """Convert length from um to m."""
    return L_um * 1e-6


def length_mm_to_m(L_mm):
    """Convert length from mm to m."""
    return L_mm * 1e-3


def length_cm_to_m(L_cm):
    """Convert length from cm to m."""
    return L_cm * 1e-2


def density_cm3_to_m3(n_cm3):
    """Convert density from cm^-3 to m^-3."""
    return n_cm3 * 1e6


def density_m3_to_cm3(n_m3):
    """Convert density from m^-3 to cm^-3."""
    return n_m3 * 1e-6


# ============================================================================
# Constants Dictionary (for easy access)
# ============================================================================

CONSTANTS = {
    'c': c,
    'epsilon_0': epsilon_0,
    'mu_0': mu_0,
    'q_e': q_e,
    'm_e': m_e,
    'hbar': hbar,
    'h': h,
    'E_atomic': E_atomic,
    'omega_au': omega_au,
    'E_au': E_au,
    'U_H': U_H,
}
