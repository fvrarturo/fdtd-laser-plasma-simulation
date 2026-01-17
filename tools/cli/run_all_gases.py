#!/usr/bin/env python
"""
Run simulations for all noble gases and prepare for dashboard visualization.

Usage:
    python tools/cli/run_all_gases.py --out data/runs/all_gases
"""

import argparse
import subprocess
import sys
from pathlib import Path

GASES = ['He', 'Ne', 'Ar', 'Kr', 'Xe']

def run_simulation(gas, output_base, max_steps=5000, save_interval=10):
    """Run simulation for a single gas."""
    output_dir = Path(output_base) / gas
    
    print(f"\n{'='*60}")
    print(f"Running simulation for {gas}")
    print(f"{'='*60}")
    
    # Create temporary medium config for this gas
    import yaml
    with open('config/medium.yml', 'r') as f:
        medium_config = yaml.safe_load(f)
    medium_config['gas_name'] = gas
    
    medium_temp = Path(output_base) / f'medium_{gas}.yml'
    medium_temp.parent.mkdir(parents=True, exist_ok=True)
    with open(medium_temp, 'w') as f:
        yaml.dump(medium_config, f)
    
    cmd = [
        sys.executable, 'tools/cli/run_case.py',
        '--pulse', 'config/pulse.yml',
        '--grid', 'config/grid.yml',
        '--medium', str(medium_temp),
        '--out', str(output_dir),
        '--max-steps', str(max_steps),
        '--save-interval', str(save_interval)
    ]
    
    # Change to project root
    project_root = Path(__file__).parent.parent
    old_cwd = Path.cwd()
    
    try:
        import os
        os.chdir(project_root)
        result = subprocess.run(cmd, cwd=project_root)
    finally:
        os.chdir(old_cwd)
        # Clean up temp file
        if medium_temp.exists():
            medium_temp.unlink()
    
    if result.returncode == 0:
        print(f"✓ {gas} simulation complete")
        return output_dir
    else:
        print(f"✗ {gas} simulation failed (return code: {result.returncode})")
        return None

def main():
    parser = argparse.ArgumentParser(description='Run simulations for all gases')
    parser.add_argument(
        '--out', type=str, default='data/runs/all_gases',
        help='Base output directory'
    )
    parser.add_argument(
        '--max-steps', type=int, default=None,
        help='Maximum time steps per simulation (default: read from config/grid.yml)'
    )
    parser.add_argument(
        '--save-interval', type=int, default=None,
        help='Save interval for detailed visualization (default: read from config/grid.yml)'
    )
    
    args = parser.parse_args()
    
    # Load grid config to get default N_steps and save_interval
    import yaml
    grid_config_path = Path(__file__).parent.parent / 'config' / 'grid.yml'
    if grid_config_path.exists():
        with open(grid_config_path, 'r') as f:
            grid_config = yaml.safe_load(f)
        default_max_steps = grid_config.get('N_steps', 25000)
        default_save_interval = grid_config.get('save_interval', 10)
    else:
        default_max_steps = 25000
        default_save_interval = 10
    
    max_steps = args.max_steps if args.max_steps is not None else default_max_steps
    save_interval = args.save_interval if args.save_interval is not None else default_save_interval
    
    output_base = Path(args.out)
    output_base.mkdir(parents=True, exist_ok=True)
    
    print(f"Running simulations for gases: {', '.join(GASES)}")
    print(f"Output directory: {output_base}")
    print(f"Max steps per run: {max_steps} (from config: {default_max_steps})")
    print(f"Save interval: {save_interval} (from config: {default_save_interval})")
    
    completed_runs = {}
    
    for gas in GASES:
        run_dir = run_simulation(gas, output_base, max_steps, save_interval)
        if run_dir:
            completed_runs[gas] = run_dir
    
    print(f"\n{'='*60}")
    print(f"Simulations complete!")
    print(f"{len(completed_runs)}/{len(GASES)} gases completed")
    print(f"{'='*60}")
    
    if completed_runs:
        print("\nCompleted runs:")
        for gas, run_dir in completed_runs.items():
            print(f"  {gas}: {run_dir}")
        
        print(f"\nTo visualize with Bokeh:")
        print(f"  python tools/viz/visualize_bokeh_multi.py --base {output_base}")
    
    return completed_runs

if __name__ == '__main__':
    main()

