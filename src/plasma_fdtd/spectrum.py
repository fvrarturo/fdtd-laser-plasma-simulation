"""
Spectral analysis tools for FDTD simulation output.

Computes FFT spectra, measures wavelength shifts, and validates against
theoretical predictions.
"""

import numpy as np
from scipy.signal import hilbert
from .units_gaussian import c, compute_wavelength_shift_coefficient


def compute_spectrum(E_t, t, window=None):
    """
    Compute power spectrum of electric field time series.
    
    Parameters
    ----------
    E_t : array_like
        Electric field vs time (V/m)
    t : array_like
        Time array (s)
    window : array_like, optional
        Window function to apply before FFT
        
    Returns
    -------
    omega : array_like
        Angular frequency (rad/s)
    S_omega : array_like
        Power spectral density (arbitrary units)
    lambda_vals : array_like
        Wavelength array (m)
    S_lambda : array_like
        Power spectral density vs wavelength
    """
    E_t = np.asarray(E_t)
    t = np.asarray(t)
    
    N = len(E_t)
    
    # Build window if requested
    if window is None:
        window_arr = np.hanning(N)
    elif callable(window):
        window_arr = window(N)
    else:
        window_arr = np.asarray(window)
        if len(window_arr) != N:
            raise ValueError("Window length must match signal length")
    
    # Apply window and remove DC offset
    E_t_windowed = (E_t * window_arr) if window_arr is not None else E_t
    E_t_windowed = E_t_windowed - np.mean(E_t_windowed)
    
    # Compute FFT
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    
    # Frequency array
    omega = 2.0 * np.pi * np.fft.fftfreq(N, dt)
    omega = np.fft.fftshift(omega)  # Shift zero frequency to center
    
    # FFT of field
    E_omega = np.fft.fft(E_t_windowed)
    E_omega = np.fft.fftshift(E_omega)
    
    # Power spectral density
    S_omega = np.abs(E_omega)**2
    
    # Convert to wavelength
    lambda_vals = 2.0 * np.pi * c / np.abs(omega + 1e-30)
    lambda_vals = lambda_vals[omega > 0]  # Only positive frequencies
    S_lambda = S_omega[omega > 0]
    
    # Sort by wavelength
    sort_idx = np.argsort(lambda_vals)
    lambda_vals = lambda_vals[sort_idx]
    S_lambda = S_lambda[sort_idx]
    
    return omega, S_omega, lambda_vals, S_lambda


def find_spectral_peak(lambda_vals, S_lambda):
    """
    Find peak wavelength in spectrum.
    
    Parameters
    ----------
    lambda_vals : array_like
        Wavelength array (m)
    S_lambda : array_like
        Power spectral density
        
    Returns
    -------
    lambda_peak : float
        Peak wavelength (m)
    peak_power : float
        Power at peak
    """
    lambda_vals = np.asarray(lambda_vals)
    S_lambda = np.asarray(S_lambda)
    
    peak_idx = np.argmax(S_lambda)
    lambda_peak = lambda_vals[peak_idx]
    peak_power = S_lambda[peak_idx]
    
    return lambda_peak, peak_power


def compute_wavelength_shift(lambda_vals, S_lambda, lambda_0):
    """
    Compute wavelength shift from spectrum.
    
    Parameters
    ----------
    lambda_vals : array_like
        Wavelength array (m)
    S_lambda : array_like
        Power spectral density
    lambda_0 : float
        Initial center wavelength (m)
        
    Returns
    -------
    delta_lambda : float
        Wavelength shift (m)
    lambda_peak : float
        Peak wavelength (m)
    """
    lambda_vals = np.asarray(lambda_vals)
    S_lambda = np.asarray(S_lambda)
    
    valid = np.isfinite(lambda_vals) & np.isfinite(S_lambda)
    if not np.any(valid):
        return 0.0, lambda_0
    
    lambda_vals = lambda_vals[valid]
    S_lambda = S_lambda[valid]
    
    weight_sum = np.sum(S_lambda)
    if weight_sum <= 0.0:
        return 0.0, lambda_0
    
    lambda_weighted = np.sum(lambda_vals * S_lambda) / weight_sum
    delta_lambda = lambda_weighted - lambda_0
    
    lambda_peak, _ = find_spectral_peak(lambda_vals, S_lambda)
    
    return delta_lambda, lambda_peak


def compute_wavelength_shift_from_frequency(omega, S_omega, lambda_0,
                                            min_fraction=0.1,
                                            bandwidth_fraction=0.2):
    """
    Compute wavelength shift by weighting in frequency space to avoid
    low-frequency numerical noise.
    
    Parameters
    ----------
    omega : array_like
        Angular frequency array (rad/s)
    S_omega : array_like
        Spectral power density vs omega
    lambda_0 : float
        Initial wavelength (m)
    min_fraction : float
        Minimum fraction of carrier frequency to include in weighting.
    bandwidth_fraction : float
        Half-width of passband around carrier (fraction of omega_0) used for
        weighting. Must be > 0.
    
    Returns
    -------
    delta_lambda : float
        Weighted wavelength shift (m)
    lambda_peak : float
        Peak wavelength after filtering (m)
    lambda_vals : ndarray
        Filtered wavelength axis (m)
    S_lambda : ndarray
        Spectral density mapped onto lambda_vals
    """
    omega = np.asarray(omega)
    S_omega = np.asarray(S_omega)
    
    omega_0 = 2.0 * np.pi * c / lambda_0
    
    pos_mask = omega > 0.0
    omega_pos = omega[pos_mask]
    S_pos = S_omega[pos_mask]
    
    if omega_pos.size == 0 or np.sum(S_pos) <= 0.0:
        return 0.0, lambda_0, np.array([], dtype=float), np.array([], dtype=float)
    
    omega_cut = max(min_fraction * omega_0, 1e-9)
    band_mask = omega_pos >= omega_cut
    if not np.any(band_mask):
        band_mask = np.ones_like(omega_pos, dtype=bool)
    
    omega_band = omega_pos[band_mask]
    S_band = S_pos[band_mask]
    
    if bandwidth_fraction <= 0.0:
        bandwidth_fraction = 0.2
    
    upper_mask = np.abs(omega_band - omega_0) <= bandwidth_fraction * omega_0
    if np.any(upper_mask):
        omega_band = omega_band[upper_mask]
        S_band = S_band[upper_mask]
    
    if omega_band.size == 0 or np.sum(S_band) <= 0.0:
        return 0.0, lambda_0, np.array([], dtype=float), np.array([], dtype=float)
    
    weight_sum = np.sum(S_band)
    omega_weighted = np.sum(omega_band * S_band) / weight_sum
    delta_omega = omega_weighted - omega_0
    delta_lambda = -(lambda_0**2 / (2.0 * np.pi * c)) * delta_omega
    
    peak_idx = np.argmax(S_band)
    lambda_peak = 2.0 * np.pi * c / omega_band[peak_idx]
    
    lambda_vals = 2.0 * np.pi * c / omega_band
    sort_idx = np.argsort(lambda_vals)
    lambda_vals = lambda_vals[sort_idx]
    S_lambda = S_band[sort_idx]
    
    return delta_lambda, lambda_peak, lambda_vals, S_lambda


def compute_theoretical_wavelength_shift(lambda_0, n_e_history, z, t,
                                         time_index=None):
    """
    Compute theoretical wavelength shift from electron density evolution.
    
    Delta_lambda = -C * integral(partial_t n_e dz)
    
    where C = q_e^2 * lambda_0 / (3 * epsilon_0 * 2*pi * c^3 * m_e)
    
    Parameters
    ----------
    lambda_0 : float
        Center wavelength (m)
    n_e_history : array_like
        Electron density history n_e(z, t) (m^-3)
        Shape: (n_timesteps, n_z)
    z : array_like
        Spatial grid (m)
    t : array_like
        Time array (s)
        
    time_index : int, optional
        Time index (in n_e_history) at which to evaluate ∂_t n_e.
        If None, uses the index of maximum |∂_t n_e| integrated over z.
        
    Returns
    -------
    delta_lambda : float
        Theoretical wavelength shift (m)
    """
    n_e_history = np.asarray(n_e_history)
    z = np.asarray(z)
    t = np.asarray(t)
    
    # Get coefficient
    C = compute_wavelength_shift_coefficient(lambda_0)
    
    if n_e_history.ndim != 2:
        raise ValueError("n_e_history must have shape (n_t, n_z)")
    
    n_t, n_z = n_e_history.shape
    if n_t < 2 or n_z < 2:
        return 0.0
    
    # Time derivative using actual time array
    partial_t = np.gradient(n_e_history, t, axis=0)
    
    # Integrate over space for each time slice
    integral_z = np.trapz(partial_t, z, axis=1)
    
    if time_index is None:
        idx = int(np.argmax(np.abs(integral_z)))
    else:
        idx = int(np.clip(time_index, 0, n_t - 1))
    
    delta_lambda = -C * integral_z[idx]
    return delta_lambda


def compute_envelope(E_t, t):
    """
    Extract amplitude envelope using Hilbert transform.
    
    Parameters
    ----------
    E_t : array_like
        Electric field vs time
    t : array_like
        Time array
        
    Returns
    -------
    envelope : array_like
        Amplitude envelope
    phase : array_like
        Instantaneous phase
    """
    E_t = np.asarray(E_t)
    
    # Analytic signal via Hilbert transform
    analytic_signal = hilbert(E_t)
    
    # Amplitude envelope
    envelope = np.abs(analytic_signal)
    
    # Phase
    phase = np.angle(analytic_signal)
    
    return envelope, phase


def analyze_transmitted_pulse(E_out, t_out, lambda_0):
    """
    Analyze transmitted pulse spectrum and compute shifts.
    
    Parameters
    ----------
    E_out : array_like
        Transmitted electric field (after pulse exits medium)
    t_out : array_like
        Time array for output
    lambda_0 : float
        Initial center wavelength (m)
        
    Returns
    -------
    results : dict
        Dictionary with spectral analysis results
    """
    # Compute spectrum
    omega, S_omega, _, _ = compute_spectrum(E_out, t_out)
    
    # Compute frequency-weighted shift and filtered lambda spectrum
    delta_lambda_sim, lambda_peak, lambda_vals, S_lambda = \
        compute_wavelength_shift_from_frequency(omega, S_omega, lambda_0)
    
    if lambda_vals.size:
        _, peak_power = find_spectral_peak(lambda_vals, S_lambda)
    else:
        peak_power = 0.0
    
    # Extract envelope
    envelope, phase = compute_envelope(E_out, t_out)
    
    results = {
        'lambda_vals': lambda_vals,
        'S_lambda': S_lambda,
        'omega': omega,
        'S_omega': S_omega,
        'lambda_peak': lambda_peak,
        'peak_power': peak_power,
        'delta_lambda_sim': delta_lambda_sim,
        'envelope': envelope,
        'phase': phase,
    }
    
    return results


def compare_shifts(delta_lambda_sim, delta_lambda_theory, tolerance=0.2):
    """
    Compare simulated and theoretical wavelength shifts.
    
    Parameters
    ----------
    delta_lambda_sim : float
        Simulated wavelength shift (m)
    delta_lambda_theory : float
        Theoretical wavelength shift (m)
    tolerance : float
        Fractional tolerance (default 0.2 = 20%)
        
    Returns
    -------
    match : bool
        True if shifts match within tolerance
    relative_error : float
        Relative error between shifts
    """
    if abs(delta_lambda_theory) < 1e-30:
        # Avoid division by zero
        match = abs(delta_lambda_sim) < tolerance * 1e-9  # Use absolute tolerance
        relative_error = abs(delta_lambda_sim) if abs(delta_lambda_sim) > 0 else 0.0
    else:
        relative_error = abs((delta_lambda_sim - delta_lambda_theory) / delta_lambda_theory)
        match = relative_error <= tolerance
    
    return match, relative_error
