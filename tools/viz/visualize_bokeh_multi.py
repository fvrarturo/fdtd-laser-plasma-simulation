#!/usr/bin/env python
"""
Multi-gas Bokeh dashboard for comparing all gas simulations.

Usage:
    python tools/viz/visualize_bokeh_multi.py --base data/runs/all_gases
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import h5py
import json
from scipy.signal import hilbert

from bokeh.plotting import figure, curdoc
from bokeh.layouts import column, row
from bokeh.models import HoverTool, Slider, ColumnDataSource
from bokeh.server.server import Server
from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler
from bokeh.palettes import Category10

MAX_TIME_SAMPLES = 600
MAX_SPACE_SAMPLES = 600

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

GASES = ['He', 'Ne', 'Ar', 'Kr', 'Xe']

def _compute_stride(length, max_samples):
    if max_samples is None or length <= max_samples:
        return 1
    return max(1, int(np.ceil(length / max_samples)))


def load_simulation_data(run_dir):
    """Load simulation data from a run directory."""
    run_dir = Path(run_dir)
    data = {}
    
    if (run_dir / 'fields.h5').exists():
        with h5py.File(run_dir / 'fields.h5', 'r') as f:
            E_ds = f['E']
            z_ds = f['z']
            t_ds = f['t']
            lambda_0_nm = f.attrs.get('lambda_0_nm', None)
            exit_index_full = int(f.attrs.get('exit_index', E_ds.shape[1] - 1))
            
            t_len, z_len = E_ds.shape
            t_stride = _compute_stride(t_len, MAX_TIME_SAMPLES)
            z_stride = _compute_stride(z_len, MAX_SPACE_SAMPLES)
            
            data['E'] = np.array(E_ds[::t_stride, ::z_stride], dtype=np.float32)
            data['z'] = np.array(z_ds[::z_stride], dtype=np.float64)
            data['t'] = np.array(t_ds[::t_stride], dtype=np.float64)
            data['strides'] = {'t': t_stride, 'z': z_stride}
            data['lambda_0_nm'] = lambda_0_nm
            data['exit_index_full'] = exit_index_full
            data['exit_index'] = min(
                data['E'].shape[1] - 1,
                max(0, exit_index_full // max(z_stride, 1))
            )
            print(f"Loaded {run_dir.name}: E shape {data['E'].shape} (stride_t={t_stride}, stride_z={z_stride}), exit_index={data['exit_index']}")
    
    if (run_dir / 'plasma.h5').exists():
        with h5py.File(run_dir / 'plasma.h5', 'r') as f:
            t_stride = data.get('strides', {}).get('t', 1)
            z_stride = data.get('strides', {}).get('z', 1)
            data['n_e'] = np.array(f['n_e'][::t_stride, ::z_stride], dtype=np.float32)
    
    if (run_dir / 'diagnostics.json').exists():
        with open(run_dir / 'diagnostics.json', 'r') as f:
            data['diagnostics'] = json.load(f)
    
    if (run_dir / 'spectrum.json').exists():
        with open(run_dir / 'spectrum.json', 'r') as f:
            spectrum = json.load(f)
            # Handle numpy array serialization
            if 'lambda_vals' in spectrum:
                lambda_data = spectrum['lambda_vals']
                if isinstance(lambda_data, str):
                    import ast
                    try:
                        lambda_data = ast.literal_eval(lambda_data)
                    except:
                        pass
                spectrum['lambda_vals'] = np.array(lambda_data, dtype=float) if not isinstance(lambda_data, np.ndarray) else lambda_data
            data['spectrum'] = spectrum
    
    return data

def create_app(base_dir):
    """Create multi-gas Bokeh dashboard."""
    base_dir = Path(base_dir)
    
    # Load data for all gases
    all_data = {}
    available_gases = []
    
    for gas in GASES:
        run_dir = base_dir / gas
        if run_dir.exists() and (run_dir / 'fields.h5').exists():
            try:
                data = load_simulation_data(run_dir)
                if 'E' in data and len(data['E']) > 0:
                    all_data[gas] = data
                    available_gases.append(gas)
            except Exception as e:
                print(f"Warning: Could not load {gas}: {e}")
    
    if not available_gases:
        print("Error: No simulation data found!")
        return None
    
    print(f"Loaded data for: {', '.join(available_gases)}")
    
    # Use first gas for reference dimensions
    ref_gas = available_gases[0]
    ref_data = all_data[ref_gas]
    
    E_ref = ref_data['E']
    z = ref_data['z'] * 1e6  # μm
    t = ref_data['t'] * 1e15  # fs
    
    # Find common time array length (may differ slightly)
    min_t_steps = min(len(all_data[gas]['t']) for gas in available_gases)
    time_idx = 0
    
    # Create data sources for each gas
    sources = {}
    for gas in available_gases:
        data = all_data[gas]
        E = data['E']
        # Truncate to common length if needed
        if len(E) > min_t_steps:
            E = E[:min_t_steps]
        
        n_e = data.get('n_e', None)
        if n_e is not None and len(n_e) > min_t_steps:
            n_e = n_e[:min_t_steps]
        
        sources[gas] = {
            'E': ColumnDataSource(data={
                'z': z,
                'E': E[time_idx, :] * 1e-2,  # V/cm
            }),
            'n_e': ColumnDataSource(data={
                'z': z,
                'n_e': (n_e[time_idx, :] * 1e-6) if n_e is not None else np.zeros_like(z),  # cm^-3
            }) if n_e is not None else None,
        }
    
    # Time slider
    time_slider = Slider(
        start=0, end=min_t_steps-1, value=time_idx, step=1,
        title=f"Time Step (max: {t[-1]:.1f} fs)",
        width=800
    )
    
    colors = Category10[5]  # Colors for different gases
    
    # Combined comparison plots (update with time slider)
    p_compare_E = figure(
        width=800, height=400,
        title="Electric Field Comparison (All Gases) - Updates with Time Slider",
        x_axis_label="Position (μm)",
        y_axis_label="E (V/cm)",
        tools="pan,box_zoom,reset,save"
    )
    
    p_compare_ne = figure(
        width=800, height=400,
        title="Electron Density Comparison (All Gases) - Updates with Time Slider",
        x_axis_label="Position (μm)",
        y_axis_label="n_e (cm⁻³)",
        tools="pan,box_zoom,reset,save",
        y_axis_type="log"
    )
    
    # Add lines for each gas to comparison plots (these will update with slider)
    compare_lines_E = {}
    compare_lines_ne = {}
    for i, gas in enumerate(available_gases):
        source_E = sources[gas]['E']
        source_ne = sources[gas]['n_e']
        
        line_E = p_compare_E.line('z', 'E', source=source_E, line_width=2, 
                                  color=colors[i % len(colors)], legend_label=gas)
        compare_lines_E[gas] = line_E
        
        if source_ne:
            line_ne = p_compare_ne.line('z', 'n_e', source=source_ne, line_width=2,
                                       color=colors[i % len(colors)], legend_label=gas)
            compare_lines_ne[gas] = line_ne
    
    p_compare_E.legend.location = "top_right"
    p_compare_ne.legend.location = "top_right"
    
    # ============================================================================
    # Plot 1: Ionization vs Time (Average ionization per atom Z_bar(t))
    # ============================================================================
    p_ionization = None
    
    if available_gases:
        # Compute average ionization per atom: Z_bar(t) = (1/L) * integral(n_e(x,t)/n_0) dx
        ionization_data = {}
        z_m = z * 1e-6  # Convert back to meters for integration
        dz_m = z_m[1] - z_m[0] if len(z_m) > 1 else z_m[0]
        L_m = z_m[-1] - z_m[0] if len(z_m) > 1 else z_m[0]
        
        for gas in available_gases:
            data = all_data[gas]
            n_e = data.get('n_e', None)
            if n_e is not None:
                # Get n_0 from diagnostics or use a reasonable default
                n_0_cm3 = 1.25e20  # Default, could load from config
                if 'diagnostics' in data and 'config' in data['diagnostics']:
                    config = data['diagnostics'].get('config', {})
                    if 'medium' in config:
                        n_0_cm3 = config['medium'].get('n_0_cm3', n_0_cm3)
                n_0_m3 = n_0_cm3 * 1e6  # Convert to m^-3
                
                # Compute Z_bar(t) = (1/L) * sum(n_e(x,t)/n_0) * dz
                Z_bar = []
                t_arr = []
                for idx in range(min(len(n_e), min_t_steps)):
                    n_e_slice = n_e[idx, :] * 1e6  # Convert to m^-3
                    # Average ionization: integral(n_e/n_0) / L
                    Z_bar_val = np.sum(n_e_slice / n_0_m3) * dz_m / L_m if L_m > 0 else 0
                    Z_bar.append(Z_bar_val)
                    t_arr.append(t[idx] if idx < len(t) else t[-1])
                
                ionization_data[gas] = {
                    'time': np.array(t_arr),
                    'Z_bar': np.array(Z_bar)
                }
        
        if ionization_data:
            p_ionization = figure(
                width=800, height=400,
                title="Average Ionization per Atom vs Time (All Gases)",
                x_axis_label="Time (fs)",
                y_axis_label="Average Ionization per Atom, Z̄(t)",
                tools="pan,box_zoom,reset,save"
            )
            
            for i, gas in enumerate(available_gases):
                if gas in ionization_data:
                    data = ionization_data[gas]
                    p_ionization.line(data['time'], data['Z_bar'], 
                                    line_width=2, color=colors[i % len(colors)], 
                                    legend_label=gas)
            
            p_ionization.legend.location = "top_left"
    
    # Wavelength shift analysis plots
    p_spectrum_stacked = None
    p_shift_comparison = None
    
    if available_gases:
        # Collect spectrum data for all gases
        spectrum_data = {}
        for gas in available_gases:
            if 'spectrum' in all_data[gas]:
                spec = all_data[gas]['spectrum']
                # Handle numpy array serialization
                if 'lambda_vals' in spec:
                    lambda_data = spec['lambda_vals']
                    if isinstance(lambda_data, str):
                        import ast
                        try:
                            lambda_data = ast.literal_eval(lambda_data)
                        except:
                            pass
                    if not isinstance(lambda_data, np.ndarray):
                        lambda_data = np.array(lambda_data, dtype=float)
                    spec['lambda_vals'] = lambda_data
                
                if 'S_lambda' in spec:
                    S_data = spec['S_lambda']
                    if isinstance(S_data, str):
                        import ast
                        try:
                            S_data = ast.literal_eval(S_data)
                        except:
                            pass
                    if not isinstance(S_data, np.ndarray):
                        S_data = np.array(S_data, dtype=float)
                    spec['S_lambda'] = S_data
                
                spectrum_data[gas] = spec
        
        # Initialize plot variables
        p_spectrum_stacked = None
        p_shift_comparison = None
        p_shift_validation = None
        
        if spectrum_data:
            # Get initial wavelength from first gas's config or use default 620 nm
            lambda_0_nm = 620.0  # Default as per user specification
            if available_gases:
                first_gas = available_gases[0]
                if 'diagnostics' in all_data[first_gas] and 'config' in all_data[first_gas]['diagnostics']:
                    config = all_data[first_gas]['diagnostics'].get('config', {})
                    if 'pulse' in config:
                        lambda_0_nm = config['pulse'].get('lambda_0_nm', lambda_0_nm)
            
            # Create vertically stacked spectra plots (one subplot per gas)
            spectrum_plots = []
            
            # First pass: determine common x-range across all spectra
            all_lambda_mins = []
            all_lambda_maxs = []
            for gas in available_gases:
                if gas in spectrum_data:
                    spec = spectrum_data[gas]
                    if 'lambda_vals' in spec and 'S_lambda' in spec:
                        lambda_vals = spec['lambda_vals'] * 1e9  # Convert to nm
                        valid = np.isfinite(lambda_vals) & (lambda_vals > 0)
                        lambda_vals = lambda_vals[valid]
                        if len(lambda_vals) > 0:
                            all_lambda_mins.append(lambda_vals.min())
                            all_lambda_maxs.append(lambda_vals.max())
            
            # Common x-range (add some padding)
            if all_lambda_mins and all_lambda_maxs:
                common_x_min = max(500, min(all_lambda_mins) - 10)
                common_x_max = min(800, max(all_lambda_maxs) + 10)
            else:
                common_x_min = 500
                common_x_max = 800
            
            # Second pass: create plots with shared x-range
            for i, gas in enumerate(available_gases):
                if gas in spectrum_data:
                    spec = spectrum_data[gas]
                    if 'lambda_vals' in spec and 'S_lambda' in spec:
                        lambda_vals = spec['lambda_vals'] * 1e9  # Convert to nm
                        S_lambda = spec['S_lambda']
                        
                        # Filter valid values
                        valid = np.isfinite(lambda_vals) & np.isfinite(S_lambda) & (lambda_vals > 0)
                        lambda_vals = lambda_vals[valid]
                        S_lambda = S_lambda[valid]
                        
                        if len(lambda_vals) > 0:
                            # Create individual subplot for this gas
                            delta_lambda_str = f"{spec.get('delta_lambda_sim', 0)*1e9:.2f} nm" if 'delta_lambda_sim' in spec else "N/A"
                            p_spec = figure(
                                width=900, height=150,
                                title=f"{gas} - Transmitted Pulse Spectrum (Δλ = {delta_lambda_str})",
                                x_axis_label="Wavelength (nm)" if i == len(available_gases) - 1 else "",
                                y_axis_label="Energy (arb. units)" if i == len(available_gases) // 2 else "",
                                tools="pan,box_zoom,reset,save",
                                x_range=(common_x_min, common_x_max)
                            )
                            
                            # Plot spectrum
                            p_spec.line(lambda_vals, S_lambda,
                                      line_width=2, color=colors[i % len(colors)],
                                      legend_label=gas)
                            
                            # Add vertical line at initial wavelength (620 nm)
                            max_S = np.max(S_lambda) if len(S_lambda) > 0 else 1
                            min_S = np.min(S_lambda) if len(S_lambda) > 0 else 0
                            p_spec.line([lambda_0_nm, lambda_0_nm], [min_S, max_S],
                                      line_dash='dashed', color='red', line_width=2,
                                      legend_label=f'Initial: {lambda_0_nm:.0f} nm')
                            
                            # Mark peak wavelength if available
                            if 'lambda_peak' in spec:
                                try:
                                    lambda_peak = float(spec['lambda_peak']) * 1e9
                                    peak_power = float(spec.get('peak_power', max_S))
                                    p_spec.scatter([lambda_peak], [peak_power],
                                                  size=8, color=colors[i % len(colors)],
                                                  marker='circle', alpha=0.7)
                                except (ValueError, TypeError):
                                    pass
                            
                            # Remove x-axis labels for non-bottom plots to reduce clutter
                            if i < len(available_gases) - 1:
                                p_spec.xaxis.major_label_text_font_size = '0pt'
                            
                            p_spec.legend.location = "top_right"
                            p_spec.legend.background_fill_alpha = 0.7
                            spectrum_plots.append(p_spec)
            
            # Stack all spectrum plots vertically
            if spectrum_plots:
                from bokeh.layouts import gridplot
                p_spectrum_stacked = column(*spectrum_plots)
            
            # Plot 2: Wavelength shift comparison
            p_shift_comparison = figure(
                width=800, height=400,
                title="Wavelength Shift Comparison (Simulated vs Theoretical)",
                x_axis_label="Gas",
                y_axis_label="Δλ (nm)",
                tools="pan,box_zoom,reset,save"
            )
            
            gases_shift = []
            shifts_sim = []
            shifts_theory = []
            colors_shift = []
            
            for i, gas in enumerate(available_gases):
                if gas in spectrum_data:
                    spec = spectrum_data[gas]
                    if 'delta_lambda_sim' in spec:
                        try:
                            delta_sim = float(spec['delta_lambda_sim']) * 1e9  # nm
                            delta_theory = float(spec.get('delta_lambda_theory', 0)) * 1e9 if 'delta_lambda_theory' in spec else None
                            
                            gases_shift.append(gas)
                            shifts_sim.append(delta_sim)
                            shifts_theory.append(delta_theory if delta_theory is not None else 0)
                            colors_shift.append(colors[i % len(colors)])
                        except (ValueError, TypeError):
                            pass
            
            if gases_shift:
                x_pos = np.arange(len(gases_shift))
                width = 0.35
                
                # Simulated shifts
                p_shift_comparison.vbar(x=x_pos - width/2, top=shifts_sim, width=width,
                                       legend_label='Simulated', color=colors_shift[:len(gases_shift)], alpha=0.7)
                
                # Theoretical shifts
                theory_valid = [t is not None and not np.isnan(t) and t != 0 for t in shifts_theory]
                if any(theory_valid):
                    p_shift_comparison.vbar(x=[x_pos[i] + width/2 for i in range(len(gases_shift)) if theory_valid[i]], 
                                           top=[shifts_theory[i] for i in range(len(gases_shift)) if theory_valid[i]], 
                                           width=width,
                                           legend_label='Theoretical', color='orange', alpha=0.7)
                
                p_shift_comparison.xaxis.ticker = x_pos
                p_shift_comparison.xaxis.major_label_overrides = {x_pos[i]: gases_shift[i] for i in range(len(gases_shift))}
                p_shift_comparison.legend.location = "top_left"
                
                # Plot 3: Validation scatter plot (simulated vs theoretical)
                theory_values = [shifts_theory[i] if shifts_theory[i] is not None and not np.isnan(shifts_theory[i]) and shifts_theory[i] != 0 else None 
                                for i in range(len(gases_shift))]
                has_theory = any(v is not None for v in theory_values)
                
                if has_theory and sum(1 for v in theory_values if v is not None) > 1:
                    p_shift_validation = figure(
                        width=600, height=400,
                        title="Validation: Simulated vs Theoretical Shift",
                        x_axis_label="Δλ Theoretical (nm)",
                        y_axis_label="Δλ Simulated (nm)",
                        tools="pan,box_zoom,reset,save"
                    )
                    
                    theory_vals = []
                    sim_vals = []
                    gas_labels = []
                    plot_colors = []
                    
                    for i in range(len(gases_shift)):
                        if theory_values[i] is not None:
                            theory_vals.append(theory_values[i])
                            sim_vals.append(shifts_sim[i])
                            gas_labels.append(gases_shift[i])
                            plot_colors.append(colors_shift[i])
                    
                    if len(theory_vals) > 0:
                        p_shift_validation.scatter(theory_vals, sim_vals, 
                                                  size=15, color=plot_colors, alpha=0.7,
                                                  legend_label="Data")
                        
                        # Add 1:1 reference line
                        min_val = min(min(theory_vals), min(sim_vals))
                        max_val = max(max(theory_vals), max(sim_vals))
                        range_val = max_val - min_val
                        if range_val > 0:
                            p_shift_validation.line([min_val - range_val*0.1, max_val + range_val*0.1], 
                                                   [min_val - range_val*0.1, max_val + range_val*0.1],
                                                   line_dash='dashed', color='black', line_width=2,
                                                   legend_label="1:1 line")
                        
                        p_shift_validation.legend.location = "top_left"
    
    # ============================================================================
    # Plot 3: Phase Shift and Envelope Evolution
    # ============================================================================
    p_envelope = None
    p_phase = None
    
    if available_gases:
        # Compute envelope and phase for each gas at output (x=L)
        envelope_data = {}
        
        for gas in available_gases:
            data = all_data[gas]
            E = data['E']
            t_s = data['t']  # Time in seconds
            
            # Get transmitted field at right boundary (x=L, last spatial point)
            if len(E.shape) == 2 and E.shape[1] > 0:
                exit_idx = data.get('exit_index', E.shape[1] - 1)
                exit_idx = max(0, min(E.shape[1] - 1, exit_idx))
                E_out = E[:, exit_idx]  # Field at exit plane
                
                # Compute envelope and phase using Hilbert transform
                analytic_signal = hilbert(E_out)
                envelope = np.abs(analytic_signal)
                phase = np.angle(analytic_signal)
                
                # Also get input field (at x=0, first spatial point)
                E_in = E[:, 0]
                analytic_in = hilbert(E_in)
                phase_in = np.angle(analytic_in)
                
                # Phase shift: Delta_phi = phi_out - phi_in
                phase_shift = phase - phase_in
                
                envelope_data[gas] = {
                    'time': t_s * 1e15,  # fs
                    'envelope_out': envelope,
                    'envelope_in': np.abs(analytic_in),
                    'phase_shift': phase_shift
                }
        
        if envelope_data:
            # Plot A: Envelope overlay (input vs output)
            p_envelope = figure(
                width=800, height=400,
                title="Pulse Envelope: Input vs Output (All Gases)",
                x_axis_label="Time (fs)",
                y_axis_label="Electric Field Amplitude (V/m)",
                tools="pan,box_zoom,reset,save"
            )
            
            for i, gas in enumerate(available_gases):
                if gas in envelope_data:
                    data = envelope_data[gas]
                    # Output envelopes (colored)
                    p_envelope.line(data['time'], data['envelope_out'],
                                   line_width=2, color=colors[i % len(colors)],
                                   legend_label=f"{gas} (output)", alpha=0.8)
                    # Input envelope (gray, dashed) - only plot once
                    if i == 0:
                        p_envelope.line(data['time'], data['envelope_in'],
                                       line_width=2, color='gray', line_dash='dashed',
                                       legend_label='Input (all gases)', alpha=0.6)
            
            p_envelope.legend.location = "top_right"
            
            # Plot B: Phase shift vs time
            p_phase = figure(
                width=800, height=400,
                title="Phase Shift vs Time (All Gases)",
                x_axis_label="Time (fs)",
                y_axis_label="Phase Shift, Δφ(t) (radians)",
                tools="pan,box_zoom,reset,save"
            )
            
            for i, gas in enumerate(available_gases):
                if gas in envelope_data:
                    data = envelope_data[gas]
                    p_phase.line(data['time'], data['phase_shift'],
                               line_width=2, color=colors[i % len(colors)],
                               legend_label=gas)
            
            p_phase.legend.location = "top_left"
    
    # ============================================================================
    # Plot 4: Envelope Distortion Heatmap (2D E(x,t))
    # ============================================================================
    p_heatmap = None
    
    # Use first gas for heatmap (can add selector later)
    if available_gases:
        ref_gas = available_gases[0]
        data = all_data[ref_gas]
        E_heat = data['E']
        
        # Create heatmap data
        if len(E_heat.shape) == 2:
            # Use envelope at each position over time
            E_envelope = np.zeros_like(E_heat)
            for idx in range(min(len(E_heat), min_t_steps)):
                E_slice = E_heat[idx, :]
                analytic = hilbert(E_slice)
                E_envelope[idx, :] = np.abs(analytic)
            
            # Normalize for visualization
            E_norm = E_envelope / (np.max(E_envelope) + 1e-30)
            
            # Prepare data for image glyph
            p_heatmap = figure(
                width=800, height=400,
                title=f"Envelope Distortion: |E(x,t)| - {ref_gas}",
                x_axis_label="Position (μm)",
                y_axis_label="Time (fs)",
                tools="pan,box_zoom,reset,save"
            )
            
            # Use image glyph for heatmap
            # Flip y-axis so time increases upward
            E_norm_flipped = np.flipud(E_norm[:min_t_steps, :])
            
            p_heatmap.image(image=[E_norm_flipped], 
                          x=z[0], y=t[0], 
                          dw=z[-1]-z[0], dh=t[-1]-t[0],
                          palette="Inferno256")
            
    # Callback for slider - updates all time-dependent plots
    def update_data(attr, old, new):
        idx = time_slider.value
        
        # Update field and density plots for each gas
        for gas in available_gases:
            data = all_data[gas]
            E = data['E']
            if idx < len(E):
                sources[gas]['E'].data = {
                    'z': z,
                    'E': E[idx, :] * 1e-2,
                }
            
            n_e = data.get('n_e', None)
            if n_e is not None and idx < len(n_e):
                sources[gas]['n_e'].data = {
                    'z': z,
                    'n_e': n_e[idx, :] * 1e-6,
                }
        
    
    time_slider.on_change('value', update_data)
    
    # ============================================================================
    # Layout - organized according to analysis plan
    # ============================================================================
    comparison_row = row(p_compare_E, p_compare_ne)
    
    layout_elements = [
        time_slider,
        comparison_row,
    ]
    
    # Add ionization vs time plot
    if p_ionization:
        layout_elements.append(p_ionization)
    
    # Add wavelength shift plots
    # Stacked spectra plot (vertically stacked, one per gas)
    if p_spectrum_stacked:
        layout_elements.append(p_spectrum_stacked)
    
    # Shift comparison and validation plots
    if p_shift_comparison or p_shift_validation:
        shift_plots = []
        if p_shift_comparison:
            shift_plots.append(p_shift_comparison)
        if p_shift_validation:
            shift_plots.append(p_shift_validation)
        
        if len(shift_plots) == 2:
            shift_row = row(*shift_plots)
            layout_elements.append(shift_row)
        elif len(shift_plots) == 1:
            layout_elements.append(shift_plots[0])
    
    # Add phase and envelope plots
    if p_envelope and p_phase:
        phase_row = row(p_envelope, p_phase)
        layout_elements.append(phase_row)
    elif p_envelope:
        layout_elements.append(p_envelope)
    elif p_phase:
        layout_elements.append(p_phase)
    
    # Add envelope distortion heatmap
    if p_heatmap:
        layout_elements.append(p_heatmap)
    
    layout = column(*layout_elements)
    
    return layout

def _build_parser():
    parser = argparse.ArgumentParser(description='Multi-gas Bokeh dashboard')
    parser.add_argument('--base', type=str, required=True,
                       help='Base directory containing gas subdirectories')
    parser.add_argument('--port', type=int, default=5006,
                       help='Port for Bokeh server')
    return parser


def main():
    parser = _build_parser()
    
    args = parser.parse_args()
    
    base_dir = Path(args.base)
    if not base_dir.exists():
        print(f"Error: Directory not found: {base_dir}")
        return
    
    print(f"Loading simulations from: {base_dir}")
    
    def make_document(doc):
        layout = create_app(base_dir)
        if layout:
            doc.add_root(layout)
        else:
            from bokeh.plotting import figure
            p = figure(title="Error: No data found")
            doc.add_root(p)
    
    print(f"\nStarting Bokeh server on http://localhost:{args.port}/")
    print("Open this URL in your browser to view the dashboard")
    print("Press Ctrl+C to stop the server\n")
    
    app = Application(FunctionHandler(make_document))
    server = Server({"/": app}, port=args.port)
    server.start()
    
    try:
        server.io_loop.add_callback(server.show, "/")
        server.io_loop.start()
    except KeyboardInterrupt:
        print("\nShutting down server...")

if __name__ == '__main__':
    main()

else:
    # Running under ``bokeh serve``: parse provided ``--args`` and build document
    parser = _build_parser()
    args, _ = parser.parse_known_args()
    base_dir = Path(args.base)
    
    if not base_dir.exists():
        print(f"Error: Directory not found: {base_dir}")
        from bokeh.plotting import figure
        curdoc().add_root(figure(title="Error: Simulation data not found"))
    else:
        layout = create_app(base_dir)
        if layout:
            curdoc().add_root(layout)
        else:
            from bokeh.plotting import figure
            curdoc().add_root(figure(title="Error: No data available"))

