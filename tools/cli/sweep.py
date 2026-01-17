#!/usr/bin/env python
"""
Run parameter sweep over intensities, densities, and gases.

Usage:
    python tools/cli/sweep.py \
        --pulse-base config/pulse.yml \
        --grid config/grid.yml \
        --medium-base config/medium.yml \
        --out data/runs
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import yaml
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tools.cli.run_case import load_config, main as run_single_case


def create_sweep_configs(pulse_base, grid_file, medium_base, 
                         intensities, densities, gases):
    """
    Generate configuration dictionaries for parameter sweep.
    
    Parameters
    ----------
    pulse_base : str
        Base pulse config file
    grid_file : str
        Grid config file
    medium_base : str
        Base medium config file
    intensities : list
        List of intensities (W/cm^2)
    densities : list
        List of densities (cm^-3)
    gases : list
        List of gas names
        
    Returns
    -------
    cases : list
        List of (case_name, config_dict) tuples
    """
    cases = []
    
    for gas in gases:
        for I_0 in intensities:
            for n_0 in densities:
                # Create case name
                case_name = f"{gas}_I{int(I_0):.0e}_n{int(n_0):.0e}"
                
                # Load base configs
                with open(pulse_base, 'r') as f:
                    pulse_config = yaml.safe_load(f)
                pulse_config['I_0_Wcm2'] = I_0
                
                with open(grid_file, 'r') as f:
                    grid_config = yaml.safe_load(f)
                
                with open(medium_base, 'r') as f:
                    medium_config = yaml.safe_load(f)
                medium_config['gas_name'] = gas
                medium_config['n_0_cm3'] = n_0
                
                config = {
                    'pulse': pulse_config,
                    'grid': grid_config,
                    'medium': medium_config,
                }
                
                cases.append((case_name, config))
    
    return cases


def run_sweep(pulse_base, grid_file, medium_base, output_dir,
              intensities=None, densities=None, gases=None):
    """
    Run parameter sweep.
    
    Parameters
    ----------
    pulse_base : str
        Base pulse config
    grid_file : str
        Grid config
    medium_base : str
        Base medium config
    output_dir : str
        Base output directory
    intensities : list, optional
        Intensities to sweep (default: [5e15, 1e16, 2e16])
    densities : list, optional
        Densities to sweep (default: [5e17, 1e18, 5e18])
    gases : list, optional
        Gases to sweep (default: ['He', 'Ne', 'Ar'])
    """
    if intensities is None:
        intensities = [5e15, 1e16, 2e16]
    if densities is None:
        densities = [5e17, 1e18, 5e18]
    if gases is None:
        gases = ['He', 'Ne', 'Ar']
    
    # Generate cases
    cases = create_sweep_configs(
        pulse_base, grid_file, medium_base,
        intensities, densities, gases
    )
    
    print(f"Running {len(cases)} cases...")
    print(f"  Gases: {gases}")
    print(f"  Intensities: {intensities} W/cm^2")
    print(f"  Densities: {densities} cm^-3")
    
    # Results summary
    results = []
    
    # Run each case
    for i, (case_name, config) in enumerate(cases):
        print(f"\n{'='*60}")
        print(f"Case {i+1}/{len(cases)}: {case_name}")
        print(f"{'='*60}")
        
        case_output_dir = Path(output_dir) / case_name
        
        # Save config for this case
        case_output_dir.mkdir(parents=True, exist_ok=True)
        with open(case_output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        # Run simulation (import here to avoid circular imports)
        from src.plasma_fdtd.fdtd_1d import FDTD1D
        from src.plasma_fdtd.spectrum import (
            compute_theoretical_wavelength_shift,
            analyze_transmitted_pulse
        )
        
        solver = FDTD1D(config)
        solver.run()
        
        output = solver.get_output()
        diagnostics = solver.diagnostics
        
        # Save full results
        import h5py
        if output['E'] is not None:
            with h5py.File(case_output_dir / 'fields.h5', 'w') as f:
                f.create_dataset('E', data=output['E'])
                f.create_dataset('z', data=output['z'])
                f.create_dataset('t', data=output['t'])
        
        if output['n_e'] is not None:
            with h5py.File(case_output_dir / 'plasma.h5', 'w') as f:
                f.create_dataset('n_e', data=output['n_e'])
                f.create_dataset('z', data=output['z'])
                f.create_dataset('t', data=output['t'])
        
        # Spectral analysis
        if output['E'] is not None and output['t'] is not None:
            E_transmitted = output['E'][:, -1]
            t_out = output['t']
            lambda_0 = config['pulse']['lambda_0_nm'] * 1e-9
            
            spectrum_results = analyze_transmitted_pulse(
                E_transmitted, t_out, lambda_0
            )
            
            if output['n_e'] is not None:
                delta_lambda_theory = compute_theoretical_wavelength_shift(
                    lambda_0, output['n_e'], output['z'], output['t']
                )
                spectrum_results['delta_lambda_theory'] = delta_lambda_theory
            
            # Save spectrum
            with open(case_output_dir / 'spectrum.json', 'w') as f:
                json.dump(spectrum_results, f, indent=2, default=str)
        
        # Collect summary
        summary = diagnostics.get_summary()
        result = {
            'case_name': case_name,
            'gas': config['medium']['gas_name'],
            'I_0_Wcm2': config['pulse']['I_0_Wcm2'],
            'n_0_cm3': config['medium']['n_0_cm3'],
            'max_n_e_cm3': summary.get('max_electron_density', 0) * 1e-6,
            'max_E_Vcm': summary.get('max_E_field', 0) * 1e-2,
            'final_EM_energy_J': summary.get('final_EM_energy', 0),
            'max_CFL': summary.get('max_CFL', 0),
        }
        
        if 'delta_lambda_sim' in spectrum_results:
            result['delta_lambda_sim_nm'] = spectrum_results['delta_lambda_sim'] * 1e9
        if 'delta_lambda_theory' in spectrum_results:
            result['delta_lambda_theory_nm'] = spectrum_results['delta_lambda_theory'] * 1e9
        
        results.append(result)
    
    # Save summary CSV
    summary_file = Path(output_dir) / 'sweep_summary.csv'
    if results:
        fieldnames = list(results[0].keys())
        with open(summary_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
    
    print(f"\n{'='*60}")
    print(f"Sweep complete! Results saved to: {output_dir}")
    print(f"Summary CSV: {summary_file}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description='Run parameter sweep'
    )
    parser.add_argument(
        '--pulse-base', type=str, required=True,
        help='Base pulse config file'
    )
    parser.add_argument(
        '--grid', type=str, required=True,
        help='Grid config file'
    )
    parser.add_argument(
        '--medium-base', type=str, required=True,
        help='Base medium config file'
    )
    parser.add_argument(
        '--out', type=str, required=True,
        help='Output directory'
    )
    parser.add_argument(
        '--intensities', type=float, nargs='+',
        default=[5e15, 1e16, 2e16],
        help='Intensities to sweep (W/cm^2)'
    )
    parser.add_argument(
        '--densities', type=float, nargs='+',
        default=[5e17, 1e18, 5e18],
        help='Densities to sweep (cm^-3)'
    )
    parser.add_argument(
        '--gases', type=str, nargs='+',
        default=['He', 'Ne', 'Ar'],
        help='Gases to sweep'
    )
    
    args = parser.parse_args()
    
    run_sweep(
        args.pulse_base, args.grid, args.medium_base, args.out,
        args.intensities, args.densities, args.gases
    )


if __name__ == '__main__':
    main()

