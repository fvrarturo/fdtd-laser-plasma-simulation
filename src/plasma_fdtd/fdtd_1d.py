"""
1D FDTD solver for laser-plasma interaction using an advective
Langdon-Dawson differencing scheme.

E is decomposed into right/left propagating characteristics updated
along vacuum characteristics, matching the method described in the report.
"""

import numpy as np
from .units_gaussian import (
    c, epsilon_0, mu_0, q_e, m_e,
    intensity_to_field_amplitude, compute_a0, compute_CFL,
    wavelength_nm_to_m, time_fs_to_s, length_mm_to_m,
    density_cm3_to_m3
)
from .ionization_adk import create_ionizer, ADKIonizer, MultiChargeIonizer, load_nist_data
from .populations import update_populations_euler, electron_density_from_pop, build_W_vector
from .plasma_current import PlasmaCurrent
from .diagnostics import Diagnostics


class FDTD1D:
    """Advective-differencing FDTD solver with stepwise ionization."""
    def __init__(self, config):
        """
        Initialize FDTD solver.
        
        Parameters
        ----------
        config : dict
            Configuration dictionary with keys:
            - 'grid': dict with dz, dt, L, N_steps, boundary_type
            - 'pulse': dict with lambda_0_nm, duration_fs, I_0_Wcm2
            - 'medium': dict with gas_name, n_0_cm3
        """
        self.config = config
        
        # Parse grid configuration
        grid_config = config['grid']
        self.dz = float(grid_config['dz'])  # m
        dt_config = float(grid_config['dt'])
        self.L = float(grid_config['L'])  # m
        self.N_steps = grid_config.get('N_steps', None)
        
        # Number of grid points
        self.Nz = int(np.ceil(self.L / self.dz)) + 1
        self.z = np.linspace(0, self.L, self.Nz)
        
        # Enforce advective differencing condition Δz = c Δt when possible
        advective_dt = self.dz / c
        if not np.isclose(dt_config, advective_dt, rtol=1e-6):
            print(
                f"Warning: dt ({dt_config:.3e} s) does not satisfy Δz=cΔt. "
                f"Using advective dt {advective_dt:.3e} s instead."
            )
        self.dt = advective_dt
        self.CFL = compute_CFL(self.dz, self.dt)
        
        # Parse pulse configuration
        pulse_config = config['pulse']
        self.lambda_0 = wavelength_nm_to_m(float(pulse_config['lambda_0_nm']))  # m
        self.duration = time_fs_to_s(float(pulse_config['duration_fs']))  # s
        self.I_0 = float(pulse_config['I_0_Wcm2'])  # W/cm^2
        
        # Convert intensity to field amplitude
        self.E_0 = intensity_to_field_amplitude(self.I_0, units='SI')  # V/m
        
        # Parse medium configuration
        medium_config = config['medium']
        self.gas_name = medium_config['gas_name']
        self.n_0 = density_cm3_to_m3(float(medium_config['n_0_cm3']))  # m^-3
        
        # Validate CFL
        CFL = compute_CFL(self.dz, self.dt)
        if CFL > 1.0 + 1e-9:
            raise ValueError(f"CFL condition violated: {CFL:.4f} > 1.0")
        
        # Validate non-relativistic
        a0 = compute_a0(self.E_0, self.lambda_0)
        if a0 >= 1.0:
            print(f"Warning: a0 = {a0:.2f} >= 1, entering relativistic regime")
        
        # Initialize fields
        self.Z0 = np.sqrt(mu_0 / epsilon_0)
        self.E_forward = np.zeros(self.Nz)  # Right-propagating component
        self.E_backward = np.zeros(self.Nz)  # Left-propagating component
        self.E_x = np.zeros(self.Nz)  # Total electric field
        self.H_y = np.zeros(self.Nz)  # Magnetic field (derived)
        
        # Initialize plasma quantities
        self.n_e = np.zeros(self.Nz)  # m^-3
        self.n_neutral = np.full(self.Nz, self.n_0)  # m^-3 (kept for backward compatibility)
        self.J_x = np.zeros(self.Nz)  # A/m^2 (stored at half time step)
        
        # Initialize stepwise ionization
        # Get max charge state from config or use default
        max_charge = medium_config.get('max_charge_stage', 8)
        self.max_charge = max_charge
        self.S = max_charge + 1  # Number of states: 0, 1, ..., max_charge
        
        # Initialize populations: N[j] = density of charge state j
        # N[0] = neutral, N[1] = +1, ..., N[max_charge] = +max_charge
        self.N = np.zeros((self.Nz, self.S))  # Shape: (Nz, S)
        self.N[:, 0] = self.n_0  # All neutral initially
        
        # Load ionization potentials for all charge states
        # Note: Ui_eV[j] is the ionization potential to transition from charge j-1 to charge j
        # NIST data: q:0 = neutral (Ar I), its I_p is to go to q:1 (Ar II, +1 charge)
        # So for transition to charge j, we need NIST data at q: j-1
        nist_data = load_nist_data()
        self.Ui_eV = np.zeros(self.S)  # Ui_eV[0] = dummy, Ui_eV[j] = I_p for transition to charge j
        for j in range(1, self.S):
            # For transition to charge j, use NIST data at q: j-1
            # Example: transition to charge 1 (0->1) uses q:0's I_p
            key = (self.gas_name, j-1)
            if key in nist_data:
                self.Ui_eV[j] = nist_data[key]
            else:
                # Fallback: approximate scaling
                if j == 1:
                    # Try to get first ionization from neutral
                    key0 = (self.gas_name, 0)
                    if key0 in nist_data:
                        self.Ui_eV[j] = nist_data[key0]
                    else:
                        self.Ui_eV[j] = 15.0  # Default fallback for first ionization
                else:
                    # Rough approximation: each stage is harder
                    self.Ui_eV[j] = self.Ui_eV[j-1] * 1.5
        
        # Initialize ADK ionizer (for backward compatibility, but we'll use stepwise)
        self.ionizer = MultiChargeIonizer(self.gas_name)
        
        # Initialize plasma current
        nu = config.get('nu', 0.0)  # Collision frequency
        self.plasma_current = PlasmaCurrent(nu=nu)
        
        # Auto-stop time (seconds) to end simulation after pulse exits
        auto_stop_fs = grid_config.get('auto_stop_time_fs', None)
        if auto_stop_fs is not None:
            self.auto_stop_time = time_fs_to_s(float(auto_stop_fs))
        else:
            traverse_time = self.L / c
            self.auto_stop_time = traverse_time + 4.0 * self.duration

        # Determine output sampling index (last physical cell)
        self.exit_index = self.Nz - 1
        
        # Initialize diagnostics
        self.diagnostics = Diagnostics()
        
        # Time tracking
        self.t = 0.0
        self.step = 0
        
        # Storage for output
        self.save_fields = grid_config.get('save_fields', True)
        self.save_plasma = grid_config.get('save_plasma', True)
        self.save_interval = grid_config.get('save_interval', 10)  # Default: save every 10 steps
        
        self.E_history = []
        self.H_history = []
        self.n_e_history = []
        self.J_history = []
        self.t_history = []
        # Ensure total fields consistent
        self.update_total_fields()
    
    def update_total_fields(self):
        """Recompute total E and H from characteristic components."""
        self.E_x = self.E_forward + self.E_backward
        self.H_y = (self.E_forward - self.E_backward) / self.Z0
    
    def inject_pulse(self, t):
        """
        Inject Gaussian pulse at z=0.
        
        E(t) = E_0 * exp(-(t-t_0)^2 / (2*sigma^2)) * sin(omega*t)
        
        where sigma = duration / (2*sqrt(2*ln(2))) for FWHM
        
        Parameters
        ----------
        t : float
            Current time (s)
        """
        # Gaussian envelope
        t_0 = 2.0 * self.duration  # Center pulse
        sigma = self.duration / (2.0 * np.sqrt(2.0 * np.log(2.0)))  # FWHM -> sigma
        
        # Envelope
        envelope = np.exp(-0.5 * ((t - t_0) / sigma)**2)
        
        # Carrier frequency
        omega = 2.0 * np.pi * c / self.lambda_0
        
        # Field value at z=0
        E_source = self.E_0 * envelope * np.sin(omega * t)
        
        # Inject right-propagating characteristic at left boundary
        self.E_forward[0] = E_source
        self.update_total_fields()
    
    def update_J(self):
        """
        Update plasma current density using Drude model.
        
        J^{n+1} = J^n + dt * ((q_e^2*n_e/m_e)*E^n - nu*J^n)
        """
        # Update current
        self.J_x = self.plasma_current.update_current(
            self.J_x, self.n_e, self.E_x, self.dt
        )
    
    def update_fields(self):
        """
        Advect characteristic fields using Langdon-Dawson style differencing.
        """
        J_avg = 0.5 * (self.J_x[1:] + self.J_x[:-1])
        
        # Right-going field propagates to increasing z
        E_f_new = self.E_forward.copy()
        E_f_new[1:] = self.E_forward[:-1] - self.Z0 * self.dt * J_avg
        # Left boundary set by source
        E_f_new[0] = self.E_forward[0]
        
        # Left-going field propagates toward decreasing z
        E_b_new = self.E_backward.copy()
        E_b_new[:-1] = self.E_backward[1:] - self.Z0 * self.dt * J_avg
        # No incoming wave from right
        E_b_new[-1] = 0.0
        
        self.E_forward = E_f_new
        self.E_backward = E_b_new
        self.update_total_fields()
    
    def update_ionization(self):
        """
        Update populations using stepwise ionization ODEs (VECTORIZED).
        
        ∂_t N_0 = -W_1 N_0
        ∂_t N_j = W_j N_{j-1} - W_{j+1} N_j
        ∂_t N_{j_max} = W_{j_max} N_{j_max-1}
        n_e = sum(j * N_j)
        """
        # Vectorized computation for all cells at once
        E_abs = np.abs(self.E_x)  # Shape: (Nz,)
        
        # Build W vector for all cells at once - shape (Nz, S)
        W = build_W_vector(E_abs, self.Ui_eV)  # Returns (Nz, S)
        
        # Update all populations simultaneously - shape (Nz, S)
        self.N = update_populations_euler(self.N, W, self.dt)  # Returns (Nz, S)
        
        # Ensure charge conservation: sum(N_j) = n_0 for each cell
        total_pop = np.sum(self.N, axis=1)  # Shape: (Nz,)
        
        # Handle numerical issues: keep populations non-negative
        self.N = np.maximum(self.N, 0.0)
        
        # Recompute total after clipping
        total_pop = np.sum(self.N, axis=1)
        
        # Avoid division by zero and handle very large/small populations
        valid = (total_pop > 1e-10) & np.isfinite(total_pop)
        if np.any(valid):
            # Renormalize to preserve total density (vectorized)
            scale = (self.n_0 / total_pop[valid])[:, np.newaxis]
            self.N[valid] = self.N[valid] * scale
        
        # Reset cells with zero or invalid population
        invalid = ~valid
        if np.any(invalid):
            self.N[invalid, 0] = self.n_0
            self.N[invalid, 1:] = 0.0
        
        # Final safety: ensure all populations are finite and non-negative
        self.N = np.where(np.isfinite(self.N), np.maximum(self.N, 0.0), 0.0)
        
        # Compute electron density from populations (vectorized)
        # n_e = sum(j * N_j) for each cell
        charges = np.arange(self.S)  # [0, 1, 2, ..., S-1]
        self.n_e = np.dot(self.N, charges)  # Shape: (Nz,)
        
        # Update neutral density (for backward compatibility)
        self.n_neutral = self.N[:, 0]
    
    def step_time(self):
        """
        Perform one complete time step.
        
        Update sequence:
        1. Inject pulse (right-going boundary)
        2. Update plasma current (Drude model)
        3. Advect characteristic fields
        4. Update ionization
        5. Record diagnostics
        """
        # Inject pulse
        self.inject_pulse(self.t)
        
        # Update J (explicit, uses E at time n)
        self.update_J()
        
        # Update characteristic fields and recompute totals
        self.update_fields()
        
        # Update ionization (uses E at time n)
        self.update_ionization()
        
        # Record diagnostics
        self.diagnostics.record(
            self.t, self.E_x, self.H_y, self.J_x, self.n_e,
            self.dz, self.dt
        )
        
        # Save data if needed
        if (self.save_fields or self.save_plasma) and \
           (self.step % self.save_interval == 0):
            if self.save_fields:
                self.E_history.append(self.E_x.copy())
                self.H_history.append(self.H_y.copy())
            if self.save_plasma:
                self.n_e_history.append(self.n_e.copy())
                self.J_history.append(self.J_x.copy())
            self.t_history.append(self.t)
        
        # Advance time
        self.t += self.dt
        self.step += 1
    
    def run(self, max_steps=None, progress_interval=1000):
        """
        Run simulation for specified number of steps.
        
        Parameters
        ----------
        max_steps : int, optional
            Maximum number of steps. If None, uses config value.
        progress_interval : int
            Print progress every N steps
        """
        if max_steps is None:
            max_steps = self.N_steps if self.N_steps is not None else 10000
        
        print(f"Starting FDTD simulation...")
        print(f"  Grid: {self.Nz} points, dz = {self.dz*1e6:.2f} um")
        print(f"  Time: {max_steps} steps, dt = {self.dt*1e15:.2f} fs")
        print(f"  CFL: {compute_CFL(self.dz, self.dt):.4f}")
        print(f"  Pulse: lambda = {self.lambda_0*1e9:.1f} nm, "
              f"I = {self.I_0:.2e} W/cm^2")
        print(f"  Medium: {self.gas_name}, n_0 = {self.n_0*1e-6:.2e} cm^-3")
        
        auto_stop_time = self.auto_stop_time
        actual_steps = 0
        for step in range(max_steps):
            self.step_time()
            actual_steps += 1
            
            if (step + 1) % progress_interval == 0:
                max_E = np.max(np.abs(self.E_x)) * 1e-2  # V/m to V/cm
                max_n_e = np.max(self.n_e)
                print(f"  Step {step+1}/{max_steps}: "
                      f"t = {self.t*1e15:.2f} fs, "
                      f"max|E| = {max_E:.2e} V/cm, "
                      f"max(n_e) = {max_n_e*1e-6:.2e} cm^-3")
            
            if auto_stop_time is not None and self.t >= auto_stop_time:
                print(f"  Auto-stop triggered at t = {self.t*1e15:.2f} fs "
                      f"(step {step+1})")
                break
        
        print("Simulation complete.")
        
        # Validate results
        is_valid = self.diagnostics.validate()
        if is_valid:
            print("  Validation passed.")
        else:
            print("  Validation warnings found (see above).")
    
    def get_output(self):
        """
        Get simulation output arrays.
        
        Returns
        -------
        output : dict
            Dictionary with arrays:
            - 'z': spatial grid (m)
            - 't': time array (s)
            - 'E': electric field history (if saved)
            - 'H': magnetic field history (if saved)
            - 'n_e': electron density history (if saved)
            - 'J': current density history (if saved)
            - 'diagnostics': diagnostics object
        """
        output = {
            'z': self.z,
            't': np.array(self.t_history) if self.t_history else None,
            'E': np.array(self.E_history) if self.E_history else None,
            'H': np.array(self.H_history) if self.H_history else None,
            'n_e': np.array(self.n_e_history) if self.n_e_history else None,
            'J': np.array(self.J_history) if self.J_history else None,
            'diagnostics': self.diagnostics,
            'config': self.config,
            'exit_index': self.exit_index,
        }
        return output
