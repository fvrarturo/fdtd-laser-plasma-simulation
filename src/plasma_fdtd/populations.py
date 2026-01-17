"""
Stepwise population ODE system for ionization.

Implements the stepwise ionization equations:
- ∂_t N_0 = -W_1 N_0
- ∂_t N_j = W_j N_{j-1} - W_{j+1} N_j
- ∂_t N_{j_max} = W_{j_max} N_{j_max-1}
- n_e = sum(j * N_j)
"""

import numpy as np


def update_populations_euler(N, W, dt):
    """
    Update populations using Euler method.
    
    Parameters
    ----------
    N : array_like, shape (S,) or (Nz, S)
        Populations at a cell or all cells [N0, N1, ..., N_{S-1}] where S = j_max+1
        N[0] = neutral, N[1] = singly ionized, etc.
        If shape is (Nz, S), updates all cells simultaneously
    W : array_like, shape (S,) or (Nz, S)
        ADK rates aligned to transitions:
        W[0] = 0 (unused) or W[:, 0] = 0
        W[1] = rate from neutral -> +1
        W[2] = rate from +1 -> +2
        ...
        W[j] = rate to produce charge state j
    dt : float
        Time step (s)
        
    Returns
    -------
    N_new : array_like
        Updated populations, same shape as N
    """
    N = np.asarray(N)
    W = np.asarray(W)
    
    # Handle both scalar (single cell) and vectorized (all cells) cases
    if N.ndim == 1:
        # Single cell case
        S = len(N)
        dN = np.zeros_like(N)
        
        # dN0/dt = -W1 * N0
        dN[0] = -W[1] * N[0]
        
        # middle states: dN_j/dt = W_j * N_{j-1} - W_{j+1} * N_j
        for j in range(1, S-1):
            dN[j] = W[j] * N[j-1] - W[j+1] * N[j]
        
        # top state: dN_{S-1}/dt = W_{S-1} * N_{S-2}
        dN[S-1] = W[S-1] * N[S-2]
        
        return N + dt * dN
    else:
        # Vectorized case: shape (Nz, S)
        Nz, S = N.shape
        dN = np.zeros_like(N)
        
        # dN0/dt = -W1 * N0 (all cells)
        dN[:, 0] = -W[:, 1] * N[:, 0]
        
        # middle states: dN_j/dt = W_j * N_{j-1} - W_{j+1} * N_j (all cells)
        for j in range(1, S-1):
            dN[:, j] = W[:, j] * N[:, j-1] - W[:, j+1] * N[:, j]
        
        # top state: dN_{S-1}/dt = W_{S-1} * N_{S-2} (all cells)
        dN[:, S-1] = W[:, S-1] * N[:, S-2]
        
        return N + dt * dN


def electron_density_from_pop(N):
    """
    Compute electron density from population array.
    
    n_e = sum(j * N_j) where j is the charge state
    
    Parameters
    ----------
    N : array_like, shape (S,)
        Populations [N0, N1, ..., N_{S-1}]
        where charge of state j is j
        
    Returns
    -------
    n_e : float
        Electron density (same units as N)
    """
    charges = np.arange(len(N))  # [0, 1, 2, ..., S-1]
    return np.dot(N, charges)


def build_W_vector(E_abs, Ui_list_eV):
    """
    Build W vector from electric field and ionization potentials.
    
    Parameters
    ----------
    E_abs : float or array_like
        Electric field amplitude (V/m). Can be scalar or array of shape (Nz,)
    Ui_list_eV : array_like, shape (S,)
        Ionization potentials [dummy, Ui1, Ui2, ..., Ui_{S-1}]
        so that index==charge
        Ui_list_eV[0] = dummy (unused)
        Ui_list_eV[1] = ionization potential for 0 -> +1
        Ui_list_eV[2] = ionization potential for +1 -> +2
        ...
        
    Returns
    -------
    W : array_like, shape (S,) or (Nz, S)
        W[0] = 0 (unused) or W[:, 0] = 0
        W[q] is rate to produce charge q (s^-1) or W[:, q] for all cells
        W[q] is the rate from charge state q-1 to charge state q
    """
    from .ionization_adk import adk_rate
    
    E_abs = np.asarray(E_abs)
    S = len(Ui_list_eV)
    
    # Handle scalar vs array input
    if E_abs.ndim == 0:
        # Scalar input - return shape (S,)
        W = np.zeros(S)
        for q in range(1, S):
            Z = q
            Ui_eV = Ui_list_eV[q]
            W[q] = adk_rate(E_abs, Z=Z, Ui_eV=Ui_eV)
        return W
    else:
        # Array input - return shape (Nz, S) - VECTORIZED
        Nz = len(E_abs)
        W = np.zeros((Nz, S))
        
        # Vectorize across all charge states
        for q in range(1, S):
            Z = q
            Ui_eV = Ui_list_eV[q]
            # adk_rate is already vectorized for E_abs arrays
            W[:, q] = adk_rate(E_abs, Z=Z, Ui_eV=Ui_eV)
        
        return W

