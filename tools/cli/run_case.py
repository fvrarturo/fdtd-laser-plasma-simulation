#!/usr/bin/env python
"""
Run a single FDTD simulation case.

Usage:
    python tools/cli/run_case.py \
        --pulse config/pulse.yml \
        --grid config/grid.yml \
        --medium config/medium.yml \
        --out data/runs/case_name
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
import h5py
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.plasma_fdtd.fdtd_1d import FDTD1D
from src.plasma_fdtd.spectrum import (
    compute_theoretical_wavelength_shift,
    analyze_transmitted_pulse
)


def load_config(pulse_file, grid_file, medium_file):
    """
    Load configuration from YAML files.
    
    Parameters
    ----------
    pulse_file : str
        Path to pulse config
    grid_file : str
        Path to grid config
    medium_file : str
        Path to medium config
        
    Returns
    -------
    config : dict
        Combined configuration dictionary
    """
    with open(pulse_file, 'r') as f:
        pulse_config = yaml.safe_load(f)
    
    with open(grid_file, 'r') as f:
        grid_config = yaml.safe_load(f)
    
    with open(medium_file, 'r') as f:
        medium_config = yaml.safe_load(f)
    
    config = {
        'pulse': pulse_config,
        'grid': grid_config,
        'medium': medium_config,
    }
    
    return config


def save_results(output_dir, output, diagnostics, obs_offset=200):
    """
    Save simulation results to files.
    
    Saves:
    - fields.h5: E(z,t), H(z,t)
    - plasma.h5: n_e(z,t), J(z,t)
    - diagnostics.json: diagnostic summary
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save fields
    if output['E'] is not None and output['H'] is not None:
        with h5py.File(output_dir / 'fields.h5', 'w') as f:
            E_data = np.asarray(output['E'], dtype=np.float32)
            H_data = np.asarray(output['H'], dtype=np.float32)
            z_data = np.asarray(output['z'], dtype=np.float64)
            t_data = np.asarray(output['t'], dtype=np.float64)
            exit_idx = output.get('exit_index', E_data.shape[1] - 1)
            
            f.create_dataset(
                'E', data=E_data, dtype=np.float32,
                compression='gzip', compression_opts=4, chunks=True
            )
            f.create_dataset(
                'H', data=H_data, dtype=np.float32,
                compression='gzip', compression_opts=4, chunks=True
            )
            f.create_dataset('z', data=z_data, dtype=np.float64)
            f.create_dataset('t', data=t_data, dtype=np.float64)
            
            # Store metadata
            f.attrs['lambda_0_nm'] = output['config']['pulse']['lambda_0_nm']
            f.attrs['I_0_Wcm2'] = output['config']['pulse']['I_0_Wcm2']
            f.attrs['gas_name'] = output['config']['medium']['gas_name']
            f.attrs['exit_index'] = int(exit_idx)
            exit_window = int(output['config']['grid'].get('exit_window_cells', 1) or 1)
            f.attrs['exit_window_cells'] = exit_window
    
    # Save plasma quantities
    if output['n_e'] is not None and output['J'] is not None:
        with h5py.File(output_dir / 'plasma.h5', 'w') as f:
            n_e_data = np.asarray(output['n_e'], dtype=np.float32)
            J_data = np.asarray(output['J'], dtype=np.float32)
            z_data = np.asarray(output['z'], dtype=np.float64)
            t_data = np.asarray(output['t'], dtype=np.float64)
            exit_idx = output.get('exit_index', n_e_data.shape[1] - 1)
            
            f.create_dataset(
                'n_e', data=n_e_data, dtype=np.float32,
                compression='gzip', compression_opts=4, chunks=True
            )
            f.create_dataset(
                'J', data=J_data, dtype=np.float32,
                compression='gzip', compression_opts=4, chunks=True
            )
            f.create_dataset('z', data=z_data, dtype=np.float64)
            f.create_dataset('t', data=t_data, dtype=np.float64)
            f.attrs['exit_index'] = int(exit_idx)
    
    # Save diagnostics
    summary = diagnostics.get_summary()
    
    # Add full history to diagnostics JSON
    diagnostics_dict = {
        'summary': summary,
        'history': {
            'time': diagnostics.history['time'],
            'E_energy': diagnostics.history['E_energy'],
            'H_energy': diagnostics.history['H_energy'],
            'total_EM_energy': diagnostics.history['total_EM_energy'],
            'work_on_current': diagnostics.history['work_on_current'],
            'CFL': diagnostics.history['CFL'],
            'max_E': diagnostics.history['max_E'],
            'max_H': diagnostics.history['max_H'],
            'max_n_e': diagnostics.history['max_n_e'],
        }
    }
    
    with open(output_dir / 'diagnostics.json', 'w') as f:
        json.dump(diagnostics_dict, f, indent=2, default=str)
    
    # Compute spectral analysis
    if output['E'] is not None and output['t'] is not None:
        # Get transmitted field (last spatial point or average over exit region)
        exit_idx = output.get('exit_index', output['E'].shape[1] - 1)
        exit_idx = max(0, min(output['E'].shape[1] - 1, exit_idx))
        grid_cfg = output['config'].get('grid', {})
        exit_window = int(grid_cfg.get('exit_window_cells', 1) or 1)
        exit_window = max(1, exit_window)
        start_idx = max(0, exit_idx - exit_window + 1)
        E_slice = output['E'][:, start_idx:exit_idx + 1]
        if E_slice.ndim == 2 and E_slice.shape[1] > 1:
            E_transmitted = np.mean(E_slice, axis=1)
        else:
            E_transmitted = E_slice[:, 0]
        t_out = output['t']
        peak_idx = int(np.argmax(np.abs(E_transmitted))) if len(E_transmitted) > 0 else 0
        time_index = max(0, peak_idx - max(0, obs_offset))
        
        # Analyze spectrum
        lambda_0 = output['config']['pulse']['lambda_0_nm'] * 1e-9  # m
        spectrum_results = analyze_transmitted_pulse(
            E_transmitted, t_out, lambda_0
        )
        
        # Compute theoretical shift
        if output['n_e'] is not None:
            delta_lambda_theory = compute_theoretical_wavelength_shift(
                lambda_0, output['n_e'], output['z'], output['t'],
                time_index=time_index
            )
            spectrum_results['delta_lambda_theory'] = delta_lambda_theory
        
        # Save spectrum results
        # Convert numpy arrays to lists for JSON serialization
        spectrum_save = {}
        for key, value in spectrum_results.items():
            if isinstance(value, np.ndarray):
                spectrum_save[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                spectrum_save[key] = float(value)
            else:
                spectrum_save[key] = value
        
        spectrum_file = output_dir / 'spectrum.json'
        with open(spectrum_file, 'w') as f:
            json.dump(spectrum_save, f, indent=2)
        
        print(f"\nSpectral analysis:")
        print(f"  Peak wavelength: {spectrum_results['lambda_peak']*1e9:.2f} nm")
        print(f"  Shift (simulated): {spectrum_results['delta_lambda_sim']*1e9:.4f} nm")
        if 'delta_lambda_theory' in spectrum_results:
            print(f"  Shift (theoretical): {spectrum_results['delta_lambda_theory']*1e9:.4f} nm")
            rel_error = abs(spectrum_results['delta_lambda_sim'] - 
                          spectrum_results['delta_lambda_theory']) / \
                       (abs(spectrum_results['delta_lambda_theory']) + 1e-30)
            print(f"  Relative error: {rel_error*100:.1f}%")
    
    print(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Run FDTD laser-plasma simulation'
    )
    parser.add_argument(
        '--pulse', type=str, required=True,
        help='Path to pulse configuration YAML'
    )
    parser.add_argument(
        '--grid', type=str, required=True,
        help='Path to grid configuration YAML'
    )
    parser.add_argument(
        '--medium', type=str, required=True,
        help='Path to medium configuration YAML'
    )
    parser.add_argument(
        '--out', type=str, required=True,
        help='Output directory path'
    )
    parser.add_argument(
        '--max-steps', type=int, default=None,
        help='Maximum number of time steps (overrides config)'
    )
    parser.add_argument(
        '--save-interval', type=int, default=None,
        help='Save data every N steps (overrides config, default: 10 for more detail)'
    )
    parser.add_argument(
        '--obs-offset', type=int, default=200,
        help='Time index offset (in steps) before transmitted peak for theoretical shift'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = load_config(args.pulse, args.grid, args.medium)
    
    # Create and run simulation
    print("Initializing FDTD solver...")
    solver = FDTD1D(config)
    
    # Override save interval if specified
    if args.save_interval is not None:
        solver.save_interval = args.save_interval
        print(f"  Save interval set to: {args.save_interval} steps")
    
    print("Running simulation...")
    solver.run(max_steps=args.max_steps)
    
    # Get output
    print("Collecting results...")
    output = solver.get_output()
    
    # Save results
    save_results(args.out, output, solver.diagnostics, obs_offset=args.obs_offset)
    
    print("\nSimulation complete!")


if __name__ == '__main__':
    main()
