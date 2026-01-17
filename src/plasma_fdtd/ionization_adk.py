"""
Ammosov-Delone-Krainov (ADK) tunneling ionization model.

This module implements the ADK formula for computing ionization rates
in strong laser fields for noble gas atoms.
"""

import numpy as np
import yaml
from pathlib import Path
from .units_gaussian import q_e, m_e, hbar, E_atomic, c, epsilon_0, omega_au, E_au, U_H


def n_eff(Z, Ui_eV):
    """
    Compute effective quantum number.
    
    n_eff = Z / sqrt(Ui/U_H)
    
    Parameters
    ----------
    Z : int or array_like
        Charge state (Z = j for charge j)
    Ui_eV : float or array_like
        Ionization potential (eV)
        
    Returns
    -------
    n_eff : float or array_like
        Effective quantum number
    """
    return Z / np.sqrt(Ui_eV / U_H)


def adk_rate(E_abs, Z, Ui_eV, clip_E=True, E_floor=1e-4):
    """
    Compute ADK ionization rate using the formula from instructions2.md.
    
    W_j = 1.61 * omega_au * (Z^2 / n_eff^4.5) 
          * (10.87 * Z^3 / n_eff^4 * E_au / E)^(2*n_eff - 1.5)
          * exp(-2/3 * Z^3 / n_eff^3 * E_au / E)
    
    Parameters
    ----------
    E_abs : float or array_like
        Electric field amplitude (V/m)
    Z : int or array_like
        Charge state (Z = j for charge j)
    Ui_eV : float or array_like
        Ionization potential (eV)
    clip_E : bool, optional
        Clip E to minimum value to avoid division by zero (default: True)
    E_floor : float, optional
        Minimum E value (V/m, default: 1e-4)
        
    Returns
    -------
    W : float or array_like
        Ionization rate (s^-1)
    """
    E_abs = np.asarray(E_abs)
    Z = np.asarray(Z)
    Ui_eV = np.asarray(Ui_eV)
    
    # Numerical safety against division by near-zero E
    if clip_E:
        E_abs = np.maximum(E_abs, E_floor)
    
    # Compute effective quantum number
    neff = n_eff(Z, Ui_eV)
    
    # ADK formula from instructions2.md
    pref = 1.61 * omega_au * (Z**2) / (neff**4.5)
    base = 10.87 * (Z**3) / (neff**4) * (E_au / E_abs)
    expo = - (2.0/3.0) * (Z**3) / (neff**3) * (E_au / E_abs)
    
    # Power exponent: (2*neff - 1.5)
    power_exp = 2.0 * neff - 1.5
    
    # Numerical stability: use log-space computation for power operation
    # W = pref * base^power_exp * exp(expo)
    # log(W) = log(pref) + power_exp * log(base) + expo
    # This avoids overflow in base^power_exp when power_exp is large
    
    # Clip base to reasonable range to avoid overflow
    base_clipped = np.clip(base, 1e-10, 1e10)
    
    # Compute in log space for numerical stability
    log_W = np.log(pref) + power_exp * np.log(base_clipped) + expo
    
    # Clip log_W to prevent overflow in exp
    log_W_clipped = np.clip(log_W, -700, 700)  # exp(700) is near float64 max
    
    # Compute rate
    W = np.exp(log_W_clipped)
    
    # Set rate to zero where field is too small or where computation failed
    if clip_E:
        W = np.where(E_abs < E_floor, 0.0, W)
    
    # Additional safety: clip rates to reasonable maximum (1e20 s^-1)
    W = np.clip(W, 0.0, 1e20)
    
    # Handle NaN/Inf
    W = np.where(np.isfinite(W), W, 0.0)
    
    return W


class ADKIonizer:
    """
    ADK ionization rate calculator for noble gases.
    
    Wrapper around adk_rate() for backward compatibility.
    
    Parameters
    ----------
    I_p : float
        Ionization potential (eV)
    Z : int, optional
        Charge state (default: 1)
    """
    
    def __init__(self, I_p, Z=1):
        """
        Initialize ADK ionizer.
        
        Parameters
        ----------
        I_p : float
            Ionization potential in eV
        Z : int
            Charge state (1 for neutral -> singly ionized)
        """
        self.I_p = I_p  # eV
        self.Z = Z
    
    def ionization_rate(self, E):
        """
        Compute ADK ionization rate for given electric field.
        
        Parameters
        ----------
        E : array_like
            Electric field amplitude (V/m)
            
        Returns
        -------
        W : array_like
            Ionization rate (s^-1)
        """
        return adk_rate(E, Z=self.Z, Ui_eV=self.I_p)
    
    def stepwise_ionization_rate(self, E, charge_state=0, max_charge=None):
        """
        Compute ionization rate accounting for multiple charge states.
        
        For stepwise ionization, we need rates for each transition:
        neutral -> +1, +1 -> +2, etc.
        
        Parameters
        ----------
        E : array_like
            Electric field amplitude (V/m)
        charge_state : int
            Current charge state (0 = neutral, 1 = singly ionized, etc.)
        max_charge : int, optional
            Maximum charge state to consider
            
        Returns
        -------
        rates : dict
            Dictionary mapping charge_state -> ionization_rate
        """
        rates = {}
        current_charge = charge_state
        
        if max_charge is None:
            max_charge = 8  # Reasonable default for noble gases
        
        while current_charge < max_charge:
            # Get ionization potential for next ionization
            # For now, we use a simplified model
            # In practice, you'd look up I_p for each charge state
            next_charge = current_charge + 1
            
            # Approximate I_p scaling: I_p(n) ~ I_p(1) * n^2
            # This is a rough approximation; should use NIST data
            I_p_n = self.I_p * (next_charge)**2
            
            # Create temporary ADK ionizer for this charge state
            ionizer = ADKIonizer(I_p_n, Z=next_charge)
            W = ionizer.ionization_rate(E)
            
            rates[next_charge] = W
            current_charge = next_charge
        
        return rates


# ============================================================================
# Load NIST ionization data
# ============================================================================

def load_nist_data(nist_file=None):
    """
    Load ionization potentials from NIST YAML file.
    
    Parameters
    ----------
    nist_file : str or Path, optional
        Path to NIST YAML file. If None, uses default location.
        
    Returns
    -------
    I_p_dict : dict
        Dictionary mapping (gas_name, charge_state) -> I_p (eV)
        Includes all charge states found in YAML.
    """
    if nist_file is None:
        # Default location relative to package
        base_dir = Path(__file__).parent.parent
        nist_file = base_dir / 'data' / 'nist_atoms.yaml'
    
    I_p_dict = {}
    
    try:
        with open(nist_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        # Parse YAML structure: {gas_name: {stages: [{q: 0, Ip_eV: ...}, ...]}}
        for gas_name, gas_data in data.items():
            if 'stages' not in gas_data:
                continue
            
            for stage in gas_data['stages']:
                charge_state = stage.get('q', 0)
                I_p = stage.get('Ip_eV', None)
                
                if I_p is not None:
                    I_p_dict[(gas_name, charge_state)] = float(I_p)
    
    except FileNotFoundError:
        print(f"Warning: NIST data file not found at {nist_file}. Using defaults.")
        # Fallback to hardcoded values
        I_p_dict = {
            ('He', 0): 24.587,
            ('Ne', 0): 21.564,
            ('Ar', 0): 15.759,
            ('Kr', 0): 13.999,
            ('Xe', 0): 12.130,
        }
    except Exception as e:
        print(f"Warning: Error reading NIST data: {e}. Using defaults.")
        I_p_dict = {
            ('He', 0): 24.587,
            ('Ne', 0): 21.564,
            ('Ar', 0): 15.759,
            ('Kr', 0): 13.999,
            ('Xe', 0): 12.130,
        }
    
    return I_p_dict


# Cache NIST data on first load
_NIST_CACHE = None

def get_nist_I_p(gas_name, charge_state=0):
    """
    Get ionization potential from NIST data.
    
    Parameters
    ----------
    gas_name : str
        Gas name ('He', 'Ne', 'Ar', 'Kr', 'Xe')
    charge_state : int
        Charge state (0 = neutral, 1 = singly ionized, etc.)
        
    Returns
    -------
    I_p : float
        Ionization potential (eV)
        
    Notes
    -----
    For charge_state=0, uses NIST data from CSV.
    For higher charge states, falls back to approximations.
    """
    global _NIST_CACHE
    
    if _NIST_CACHE is None:
        _NIST_CACHE = load_nist_data()
    
    # Try to get from NIST data
    if (gas_name, charge_state) in _NIST_CACHE:
        return _NIST_CACHE[(gas_name, charge_state)]
    
    # Fallback: approximate for higher charge states
    # Use known values or approximations
    if charge_state == 0:
        # Should have been in NIST data, fallback to defaults
        defaults = {
            'He': 24.587,
            'Ne': 21.564,
            'Ar': 15.759,
            'Kr': 13.999,
            'Xe': 12.130,
        }
        return defaults.get(gas_name, 15.0)
    else:
        # Approximate: I_p(n) ~ I_p(0) * (n+1)^2 (rough approximation)
        I_p_0 = get_nist_I_p(gas_name, 0)
        return I_p_0 * (charge_state + 1)**2


# ============================================================================
# Pre-configured ionizers for common noble gases
# ============================================================================

def create_ionizer(gas_name, charge_state=0):
    """
    Create ADK ionizer for a common noble gas.
    
    Uses NIST data for first ionization when available.
    
    Parameters
    ----------
    gas_name : str
        Gas name ('He', 'Ne', 'Ar', 'Kr', 'Xe')
    charge_state : int
        Charge state (0 = neutral -> +1)
        
    Returns
    -------
    ionizer : ADKIonizer
        Configured ADK ionizer
    """
    # Get ionization potential from NIST data
    I_p = get_nist_I_p(gas_name, charge_state)
    
    # Z = charge_state + 1 (charge of resulting ion)
    Z = charge_state + 1
    
    return ADKIonizer(I_p, Z=Z)


# ============================================================================
# Stepwise ionization with multiple charge states
# ============================================================================

class MultiChargeIonizer:
    """
    Handles stepwise ionization through multiple charge states.
    
    This class manages ionization through sequential charge states,
    tracking the population in each state.
    """
    
    def __init__(self, gas_name):
        """
        Initialize multi-charge ionizer.
        
        Parameters
        ----------
        gas_name : str
            Gas name
        """
        self.gas_name = gas_name
        self.ionizers = {}
        
        # Ionization potentials for each charge state (eV)
        # These should ideally come from NIST data
        self.I_p_by_charge = self._get_ionization_potentials(gas_name)
        
        # Create ionizer for each charge state
        # Note: charge is the charge state (0=neutral, 1=+1, etc.)
        # Z for ADK is charge+1 (charge of resulting ion)
        for charge, I_p in self.I_p_by_charge.items():
            if charge > 0:  # Only create ionizers for transitions from charge-1 -> charge
                self.ionizers[charge] = ADKIonizer(I_p, Z=charge)
    
    def _get_ionization_potentials(self, gas_name):
        """
        Get ionization potentials for all charge states.
        
        Uses NIST data from CSV file.
        
        Returns dictionary mapping charge_state -> I_p (eV)
        """
        I_p_dict = {}
        
        # Load all NIST data
        global _NIST_CACHE
        if _NIST_CACHE is None:
            _NIST_CACHE = load_nist_data()
        
        # Extract all charge states for this gas
        for (g, charge), I_p in _NIST_CACHE.items():
            if g == gas_name:
                I_p_dict[charge] = I_p
        
        # Sort by charge state
        I_p_dict = dict(sorted(I_p_dict.items()))
        
        return I_p_dict
    
    def compute_rates(self, E):
        """
        Compute ionization rates for all charge states.
        
        Parameters
        ----------
        E : array_like
            Electric field amplitude (V/m)
            
        Returns
        -------
        rates : dict
            Dictionary mapping charge_state -> rate (s^-1)
        """
        rates = {}
        for charge, ionizer in self.ionizers.items():
            rates[charge] = ionizer.ionization_rate(E)
        return rates

