"""
Boundary conditions for FDTD simulation.

Implements Perfectly Matched Layer (PML) absorbing boundaries to minimize
reflections at domain edges.
"""

import numpy as np


class PMLBoundary:
    """
    Perfectly Matched Layer (PML) absorbing boundary.
    
    PML absorbs outgoing waves with minimal reflection by introducing
    artificial conductivity that increases gradually into the boundary.
    
    Parameters
    ----------
    N_pml : int
        Number of PML cells at each boundary
    sigma_max : float, optional
        Maximum conductivity parameter
    m : float, optional
        Polynomial grading exponent (typically 3-4)
    """
    
    def __init__(self, N_pml, sigma_max=None, m=3.0,
                 apply_left=True, apply_right=True):
        """
        Initialize PML boundary.
        
        Parameters
        ----------
        N_pml : int
            Number of PML cells at each boundary
        sigma_max : float, optional
            Maximum conductivity. If None, computed from grid parameters.
        m : float
            Polynomial grading exponent
        """
        self.N_pml = N_pml
        self.m = m
        self.sigma_max = sigma_max
        self.apply_left = apply_left
        self.apply_right = apply_right
        
        self.sigma_E = None
        self.sigma_H = None
        
    def setup(self, Nz, dz, dt, c, epsilon_0, mu_0):
        """
        Set up PML conductivity profiles.
        
        Parameters
        ----------
        Nz : int
            Total number of grid points
        dz : float
            Spatial step (m)
        dt : float
            Time step (s)
        c : float
            Speed of light (m/s)
        epsilon_0 : float
            Vacuum permittivity
        mu_0 : float
            Vacuum permeability
        """
        if self.sigma_max is None:
            # Optimal sigma_max for polynomial grading
            # sigma_max = (m+1) / (150 * pi * dz)
            self.sigma_max = (self.m + 1.0) / (150.0 * np.pi * dz)
        
        # Initialize conductivity arrays
        self.sigma_E = np.zeros(Nz)
        # H field lives on Nz-1 staggered cells; size correctly so we can damp it
        self.sigma_H = np.zeros(max(Nz - 1, 0))
        
        # Left boundary (z = 0)
        if self.apply_left:
            for i in range(self.N_pml):
                # Distance into PML (normalized)
                rho = (self.N_pml - i) / self.N_pml
                
                # Polynomial grading
                sigma = self.sigma_max * (rho ** self.m)
                
                self.sigma_E[i] = sigma
        
        # Right boundary (z = L)
        if self.apply_right:
            for i in range(self.N_pml):
                # Grid index from right
                idx = Nz - 1 - i
                
                # Distance into PML (normalized)
                rho = (self.N_pml - i) / self.N_pml
                
                # Polynomial grading
                sigma = self.sigma_max * (rho ** self.m)
                
                self.sigma_E[idx] = sigma
        
        # H-field uses staggered grid (one less point), average sigma_E
        # H has Nz-1 points, so sigma_H should have Nz-1 points
        for i in range(len(self.sigma_H)):
            self.sigma_H[i] = 0.5 * (self.sigma_E[i] + self.sigma_E[i + 1])
    
    def apply_E(self, E, H_y, dz, dt, epsilon_0):
        """
        Apply PML damping to E-field update.
        
        In PML, the update becomes:
        dE/dt = (1/epsilon_0) * (-dH/dz - J) - sigma_E * E / epsilon_0
        
        Parameters
        ----------
        E : array_like
            Electric field
        H_y : array_like
            Magnetic field
        dz : float
            Spatial step
        dt : float
            Time step
        epsilon_0 : float
            Vacuum permittivity
        """
        # Compute dH/dz (central difference for staggered grid)
        dH_dz = np.zeros_like(E)
        dH_dz[1:-1] = (H_y[1:] - H_y[:-1]) / dz
        
        # Boundary conditions for dH/dz
        dH_dz[0] = (H_y[0] - 0) / dz  # Left boundary
        dH_dz[-1] = (0 - H_y[-1]) / dz  # Right boundary
        
        # PML damping term
        damping = self.sigma_E * E / epsilon_0
        
        return damping
    
    def apply_H(self, H_y, E, dz, dt, mu_0):
        """
        Apply PML damping to H-field update.
        
        In PML, the update becomes:
        dH/dt = -(1/mu_0) * dE/dz - sigma_H * H / mu_0
        
        Parameters
        ----------
        H_y : array_like
            Magnetic field (Nz-1 points)
        E : array_like
            Electric field (Nz points)
        dz : float
            Spatial step
        dt : float
            Time step
        mu_0 : float
            Vacuum permeability
        """
        # sigma_H should match H_y shape (Nz-1 points)
        if len(self.sigma_H) != len(H_y):
            # Adjust if needed
            damping = np.zeros_like(H_y)
        else:
            # PML damping term
            damping = self.sigma_H * H_y / mu_0
        
        return damping


class MurBoundary:
    """
    Mur absorbing boundary condition (simpler alternative to PML).
    
    Uses first-order Mur ABC which is easier to implement but less accurate
    than PML for wide-angle waves.
    """
    
    def __init__(self):
        """Initialize Mur boundary."""
        pass
    
    def apply_left(self, E, E_old, H_y, dz, dt, c):
        """
        Apply Mur ABC at left boundary (z=0).
        
        Note: Left boundary is usually the source, so we don't apply ABC there.
        This is kept for compatibility but typically not used.
        """
        # Don't apply at source boundary
        pass
    
    def apply_right(self, E, E_old, H_y, dz, dt, c):
        """
        Apply Mur ABC at right boundary (z=L).
        
        First-order Mur:
        E[N]^{n+1} = E[N-1]^{n} + (c*dt - dz)/(c*dt + dz) * (E[N-1]^{n+1} - E[N]^{n})
        
        Parameters
        ----------
        E : array_like
            Electric field at current time
        E_old : array_like
            Electric field at previous time
        H_y : array_like
            Magnetic field
        dz : float
            Spatial step
        dt : float
            Time step
        c : float
            Speed of light
        """
        # First-order Mur formula for outgoing waves
        if len(E) > 2:
            coeff = (c * dt - dz) / (c * dt + dz)
            # Use points N-2 and N-1 (more stable)
            E[-1] = E_old[-2] + coeff * (E[-2] - E_old[-1])


class PeriodicBoundary:
    """
    Periodic boundary conditions (wrap around).
    
    Useful for testing but not for realistic simulations with outgoing waves.
    """
    
    def __init__(self):
        """Initialize periodic boundary."""
        pass
    
    def apply_E(self, E):
        """Apply periodic boundary to E-field."""
        # No-op for periodic - handled in FDTD update
        pass
    
    def apply_H(self, H_y):
        """Apply periodic boundary to H-field."""
        # No-op for periodic - handled in FDTD update
        pass


def create_boundary(boundary_type, **kwargs):
    """
    Factory function to create boundary condition.
    
    Parameters
    ----------
    boundary_type : str
        Type of boundary ('PML', 'Mur', or 'periodic')
    **kwargs
        Arguments passed to boundary constructor
        
    Returns
    -------
    boundary : boundary object
        Configured boundary condition
    """
    if boundary_type.lower() == 'pml':
        return PMLBoundary(**kwargs)
    elif boundary_type.lower() == 'mur':
        return MurBoundary(**kwargs)
    elif boundary_type.lower() == 'periodic':
        return PeriodicBoundary(**kwargs)
    else:
        raise ValueError(f"Unknown boundary type: {boundary_type}")
