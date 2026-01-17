"""
Plasma current density evolution via Drude model.

The current density J evolves according to:
    dJ/dt = (q_e^2 * n_e / m_e) * E - nu * J

where:
    n_e = free electron density
    E = electric field
    nu = collision frequency (set to 0 for collisionless case)
"""

import numpy as np
from .units_gaussian import q_e, m_e


class PlasmaCurrent:
    """
    Drude model for plasma current evolution.
    
    Parameters
    ----------
    nu : float, optional
        Collision frequency (s^-1). Default 0 (collisionless).
    """
    
    def __init__(self, nu=0.0):
        """
        Initialize plasma current calculator.
        
        Parameters
        ----------
        nu : float
            Collision frequency (s^-1). Set to 0 for collisionless plasma.
        """
        self.nu = nu
    
    def update_current(self, J, n_e, E, dt):
        """
        Update current density using explicit Euler step.
        
        dJ/dt = (q_e^2 * n_e / m_e) * E - nu * J
        
        Parameters
        ----------
        J : array_like
            Current density at time n (A/m^2)
        n_e : array_like
            Free electron density (m^-3)
        E : array_like
            Electric field (V/m)
        dt : float
            Time step (s)
            
        Returns
        -------
        J_new : array_like
            Current density at time n+1 (A/m^2)
        """
        J = np.asarray(J)
        n_e = np.asarray(n_e)
        E = np.asarray(E)
        
        # Drude model update
        # J^{n+1} = J^n + dt * ((q_e^2 * n_e / m_e) * E^n - nu * J^n)
        prefactor = q_e**2 / m_e
        
        source_term = prefactor * n_e * E
        damping_term = self.nu * J
        
        # Handle NaN/Inf in inputs
        source_term = np.where(np.isfinite(source_term), source_term, 0.0)
        damping_term = np.where(np.isfinite(damping_term), damping_term, 0.0)
        J = np.where(np.isfinite(J), J, 0.0)
        
        J_new = J + dt * (source_term - damping_term)
        J_new = np.where(np.isfinite(J_new), J_new, 0.0)
        
        return J_new
    
    def update_current_leapfrog(self, J_half, n_e, E, dt):
        """
        Update current density using leapfrog scheme.
        
        For staggered time stepping: J is at n+1/2, E and n_e at n.
        Updates J to n+3/2.
        
        Parameters
        ----------
        J_half : array_like
            Current density at time n+1/2 (A/m^2)
        n_e : array_like
            Free electron density at time n (m^-3)
        E : array_like
            Electric field at time n (V/m)
        dt : float
            Time step (s)
            
        Returns
        -------
        J_new_half : array_like
            Current density at time n+3/2 (A/m^2)
        """
        J_half = np.asarray(J_half)
        n_e = np.asarray(n_e)
        E = np.asarray(E)
        
        # Leapfrog update: J^{n+3/2} = J^{n+1/2} + dt * source_term(E^n)
        # Note: For stability, we evaluate source at time n
        prefactor = q_e**2 / m_e
        source_term = prefactor * n_e * E
        
        # Damping term (explicit, evaluated at n+1/2)
        damping_term = self.nu * J_half
        
        J_new_half = J_half + dt * (source_term - damping_term)
        
        return J_new_half
    
    def compute_current_rate(self, J, n_e, E):
        """
        Compute the time derivative of current density.
        
        dJ/dt = (q_e^2 * n_e / m_e) * E - nu * J
        
        Parameters
        ----------
        J : array_like
            Current density (A/m^2)
        n_e : array_like
            Free electron density (m^-3)
        E : array_like
            Electric field (V/m)
            
        Returns
        -------
        dJ_dt : array_like
            Rate of change of current density (A/(m^2 s))
        """
        J = np.asarray(J)
        n_e = np.asarray(n_e)
        E = np.asarray(E)
        
        prefactor = q_e**2 / m_e
        source_term = prefactor * n_e * E
        damping_term = self.nu * J
        
        dJ_dt = source_term - damping_term
        
        return dJ_dt
    
    def compute_plasma_frequency(self, n_e):
        """
        Compute plasma frequency for given electron density.
        
        omega_p = sqrt(q_e^2 * n_e / (m_e * epsilon_0))
        
        Parameters
        ----------
        n_e : array_like
            Free electron density (m^-3)
            
        Returns
        -------
        omega_p : array_like
            Plasma frequency (rad/s)
        """
        from .units_gaussian import epsilon_0
        
        n_e = np.asarray(n_e)
        omega_p = np.sqrt(q_e**2 * n_e / (m_e * epsilon_0))
        
        return omega_p
    
    def compute_critical_density(self, lambda_0):
        """
        Compute critical plasma density for given wavelength.
        
        n_c = m_e * epsilon_0 * omega^2 / q_e^2
            = m_e * epsilon_0 * (2*pi*c/lambda_0)^2 / q_e^2
        
        Above this density, the plasma becomes opaque.
        
        Parameters
        ----------
        lambda_0 : float
            Laser wavelength (m)
            
        Returns
        -------
        n_c : float
            Critical density (m^-3)
        """
        from .units_gaussian import epsilon_0, c
        
        omega = 2.0 * np.pi * c / lambda_0
        n_c = m_e * epsilon_0 * omega**2 / q_e**2
        
        return n_c
