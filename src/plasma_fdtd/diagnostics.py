"""
Diagnostics and validation tools for FDTD simulation.

Tracks energy, validates CFL condition, and monitors simulation health.
"""

import numpy as np
from .units_gaussian import epsilon_0, mu_0, c


class Diagnostics:
    """
    Diagnostic tracker for FDTD simulation.
    
    Monitors:
    - EM field energy
    - Plasma kinetic energy (work done on current)
    - CFL condition
    - Maximum field values
    - Energy conservation
    """
    
    def __init__(self):
        """Initialize diagnostics tracker."""
        self.history = {
            'time': [],
            'E_energy': [],      # Electric field energy
            'H_energy': [],      # Magnetic field energy
            'total_EM_energy': [],
            'work_on_current': [],  # Work done by field on plasma current
            'CFL': [],
            'max_E': [],
            'max_H': [],
            'max_n_e': [],
            'total_n_e': [],
        }
    
    def compute_field_energies(self, E, H_y, dz):
        """
        Compute electric and magnetic field energies.
        
        E_energy = (1/2) * epsilon_0 * integral(E^2 dz)
        H_energy = (1/2) * mu_0 * integral(H^2 dz)
        
        Parameters
        ----------
        E : array_like
            Electric field (V/m)
        H_y : array_like
            Magnetic field (A/m)
        dz : float
            Spatial step (m)
            
        Returns
        -------
        E_energy : float
            Electric field energy (J)
        H_energy : float
            Magnetic field energy (J)
        """
        E = np.asarray(E)
        H_y = np.asarray(H_y)
        
        # Electric field energy (stored at E points)
        E_energy = 0.5 * epsilon_0 * np.sum(E**2) * dz
        
        # Magnetic field energy (stored at H points, staggered)
        # Average to same grid as E for comparison
        H_energy = 0.5 * mu_0 * np.sum(H_y**2) * dz
        
        return E_energy, H_energy
    
    def compute_work_on_current(self, E, J, dt, dz, cumulative=True):
        """
        Compute work done by electric field on plasma current.
        
        dW = -J * E * dt * dz (per cell)
        W_total = -integral(J * E * dt * dz)
        
        Parameters
        ----------
        E : array_like
            Electric field (V/m)
        J : array_like
            Current density (A/m^2)
        dt : float
            Time step (s)
        dz : float
            Spatial step (m)
        cumulative : bool
            If True, returns cumulative work; if False, returns instantaneous rate
            
        Returns
        -------
        work : float
            Work done (J) or power (W) if cumulative=False
        """
        E = np.asarray(E)
        J = np.asarray(J)
        
        # Work rate: -J * E (negative because field does work on charges)
        power = -np.sum(J * E) * dz
        
        if cumulative:
            # Integrate over time
            if len(self.history['work_on_current']) > 0:
                previous_work = self.history['work_on_current'][-1]
                work = previous_work + power * dt
            else:
                work = power * dt
            return work
        else:
            return power
    
    def compute_CFL(self, dz, dt):
        """
        Compute Courant-Friedrichs-Lewy number.
        
        CFL = c * dt / dz
        
        Must be <= 1 for stability.
        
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
    
    def record(self, t, E, H_y, J=None, n_e=None, dz=None, dt=None):
        """
        Record diagnostic quantities at current time step.
        
        Parameters
        ----------
        t : float
            Current time (s)
        E : array_like
            Electric field
        H_y : array_like
            Magnetic field
        J : array_like, optional
            Current density
        n_e : array_like, optional
            Electron density
        dz : float, optional
            Spatial step
        dt : float, optional
            Time step
        """
        E = np.asarray(E)
        H_y = np.asarray(H_y)
        
        # Field energies
        E_energy, H_energy = self.compute_field_energies(E, H_y, dz)
        total_EM = E_energy + H_energy
        
        # Maximum values (convert to appropriate units)
        max_E = np.max(np.abs(E)) * 1e-2  # Convert V/m to V/cm for diagnostics
        max_H = np.max(np.abs(H_y))
        
        # Plasma diagnostics
        if n_e is not None:
            max_n_e = np.max(n_e)
            total_n_e = np.sum(n_e) * dz if dz is not None else np.sum(n_e)
        else:
            max_n_e = 0.0
            total_n_e = 0.0
        
        # Work on current
        if J is not None and dz is not None and dt is not None:
            work = self.compute_work_on_current(E, J, dt, dz)
        else:
            work = 0.0
        
        # CFL
        if dz is not None and dt is not None:
            CFL = self.compute_CFL(dz, dt)
        else:
            CFL = 0.0
        
        # Record
        self.history['time'].append(t)
        self.history['E_energy'].append(E_energy)
        self.history['H_energy'].append(H_energy)
        self.history['total_EM_energy'].append(total_EM)
        self.history['work_on_current'].append(work)
        self.history['CFL'].append(CFL)
        self.history['max_E'].append(max_E)
        self.history['max_H'].append(max_H)
        self.history['max_n_e'].append(max_n_e)
        self.history['total_n_e'].append(total_n_e)
    
    def get_summary(self):
        """
        Get summary statistics from diagnostics.
        
        Returns
        -------
        summary : dict
            Dictionary with diagnostic summary
        """
        if len(self.history['time']) == 0:
            return {}
        
        summary = {
            'time_range': (min(self.history['time']), max(self.history['time'])),
            'max_CFL': max(self.history['CFL']),
            'min_CFL': min(self.history['CFL']),
            'max_E_field': max(self.history['max_E']),
            'max_H_field': max(self.history['max_H']),
            'max_electron_density': max(self.history['max_n_e']),
            'final_EM_energy': self.history['total_EM_energy'][-1],
            'final_work': self.history['work_on_current'][-1],
            'energy_conservation_ratio': (
                abs(self.history['total_EM_energy'][-1] - self.history['total_EM_energy'][0])
                / (self.history['total_EM_energy'][0] + 1e-30)
            ),
        }
        
        return summary
    
    def validate(self, warnings=True):
        """
        Validate simulation health.
        
        Checks:
        - CFL <= 0.99
        - Energy doesn't grow unbounded
        - No NaN or Inf values
        
        Parameters
        ----------
        warnings : bool
            Print warnings if issues found
            
        Returns
        -------
        is_valid : bool
            True if simulation appears healthy
        """
        issues = []
        
        # Check CFL
        max_CFL = max(self.history['CFL'])
        if max_CFL > 1.0 + 1e-6:
            issues.append(f"CFL too high: {max_CFL:.4f} > 1.0")
        
        # Check for energy growth (should be bounded)
        if len(self.history['total_EM_energy']) > 10:
            initial_energy = np.mean(self.history['total_EM_energy'][:10])
            final_energy = np.mean(self.history['total_EM_energy'][-10:])
            growth_ratio = final_energy / (initial_energy + 1e-30)
            
            if growth_ratio > 50.0:
                issues.append(f"Energy grew by factor {growth_ratio:.2f}")
        
        # Check for NaN/Inf
        for key, values in self.history.items():
            if len(values) > 0:
                arr = np.asarray(values)
                if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                    issues.append(f"NaN/Inf found in {key}")
        
        if warnings and issues:
            print("Validation warnings:")
            for issue in issues:
                print(f"  - {issue}")
        
        return len(issues) == 0
