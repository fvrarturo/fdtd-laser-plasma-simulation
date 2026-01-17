#!/usr/bin/env python
"""
Interactive Bokeh visualization for FDTD simulation results.

Usage:
    python tools/viz/visualize_bokeh.py --run data/runs/test_case_final
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import h5py
import json

from bokeh.plotting import figure, show, curdoc
from bokeh.layouts import column, row
from bokeh.models import HoverTool, Slider, ColumnDataSource
from bokeh.server.server import Server
from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def load_simulation_data(run_dir):
    """Load all simulation data."""
    run_dir = Path(run_dir)
    data = {}
    
    # Load fields
    if (run_dir / 'fields.h5').exists():
        with h5py.File(run_dir / 'fields.h5', 'r') as f:
            data['E'] = np.array(f['E'])
            data['H'] = np.array(f['H']) if 'H' in f else None
            data['z'] = np.array(f['z'])
            data['t'] = np.array(f['t'])
    
    # Load plasma
    if (run_dir / 'plasma.h5').exists():
        with h5py.File(run_dir / 'plasma.h5', 'r') as f:
            data['n_e'] = np.array(f['n_e'])
            data['J'] = np.array(f['J']) if 'J' in f else None
    
    # Load diagnostics
    if (run_dir / 'diagnostics.json').exists():
        with open(run_dir / 'diagnostics.json', 'r') as f:
            data['diagnostics'] = json.load(f)
    
    # Load spectrum
    if (run_dir / 'spectrum.json').exists():
        with open(run_dir / 'spectrum.json', 'r') as f:
            data['spectrum'] = json.load(f)
    
    return data


def create_app(run_dir):
    """Create Bokeh application."""
    data = load_simulation_data(run_dir)
    
    if 'E' not in data or len(data['E']) == 0:
        print("Error: No field data found!")
        return None
    
    E = data['E']
    z = data['z'] * 1e6  # Convert to μm
    t = data['t'] * 1e15  # Convert to fs
    
    # Ensure arrays are proper numpy arrays
    if not isinstance(E, np.ndarray):
        E = np.array(E)
    if not isinstance(z, np.ndarray):
        z = np.array(z)
    if not isinstance(t, np.ndarray):
        t = np.array(t)
    
    n_e = data.get('n_e', None)
    if n_e is not None and not isinstance(n_e, np.ndarray):
        n_e = np.array(n_e)
    
    diagnostics = data.get('diagnostics', {})
    spectrum = data.get('spectrum', {})
    
    # Initialize with first time step
    time_idx = 0
    
    # Create data sources
    source_E = ColumnDataSource(data={
        'z': z,
        'E': E[time_idx, :] * 1e-2,  # V/cm
    })
    
    if n_e is not None:
        source_ne = ColumnDataSource(data={
            'z': z,
            'n_e': n_e[time_idx, :] * 1e-6,  # cm^-3
        })
    
    # Time slider
    time_slider = Slider(
        start=0, end=len(t)-1, value=time_idx, step=1,
        title="Time Step"
    )
    
    # Electric field plot
    p1 = figure(
        width=800, height=400,
        title="Electric Field vs Position",
        x_axis_label="Position (μm)",
        y_axis_label="E (V/cm)",
        tools="pan,box_zoom,reset,save"
    )
    line_E = p1.line('z', 'E', source=source_E, line_width=2, color='blue')
    p1.add_tools(HoverTool(tooltips=[("z", "@z{0.2f} μm"), ("E", "@E{0.2e} V/cm")]))
    
    # Electron density plot
    p2 = None
    if n_e is not None:
        p2 = figure(
            width=800, height=400,
            title="Electron Density vs Position",
            x_axis_label="Position (μm)",
            y_axis_label="n_e (cm⁻³)",
            tools="pan,box_zoom,reset,save"
        )
        line_ne = p2.line('z', 'n_e', source=source_ne, line_width=2, color='red')
        p2.add_tools(HoverTool(tooltips=[("z", "@z{0.2f} μm"), ("n_e", "@n_e{0.2e} cm⁻³")]))
        p2.yaxis.formatter.use_scientific = True
    
    # Diagnostics plot
    if 'history' in diagnostics:
        hist = diagnostics['history']
        p3 = figure(
            width=800, height=400,
            title="Diagnostics vs Time",
            x_axis_label="Time (fs)",
            y_axis_label="Value",
            tools="pan,box_zoom,reset,save",
            y_axis_type="log"
        )
        
        t_hist = np.array(hist['time']) * 1e15  # fs
        
        # Energy
        p3.line(t_hist, hist['total_EM_energy'], legend_label="EM Energy (J)", color='blue')
        p3.line(t_hist, hist['max_E'], legend_label="Max E (V/m)", color='green', line_dash='dashed')
        
        if 'max_n_e' in hist:
            p3.line(t_hist, np.array(hist['max_n_e']) * 1e-6, legend_label="Max n_e (cm⁻³)", color='red')
        
        p3.legend.location = "top_left"
    
    # Spectrum plot
    p4 = None
    if spectrum and 'lambda_vals' in spectrum and 'S_lambda' in spectrum:
        try:
            p4 = figure(
                width=800, height=400,
                title="Transmitted Pulse Spectrum",
                x_axis_label="Wavelength (nm)",
                y_axis_label="Power Spectral Density",
                tools="pan,box_zoom,reset,save"
            )
            
            # Convert to numpy arrays, handling JSON serialization
            # JSON may have saved arrays as strings or lists
            lambda_data = spectrum['lambda_vals']
            if isinstance(lambda_data, str):
                # Try to parse if it's a string representation
                import ast
                try:
                    lambda_data = ast.literal_eval(lambda_data)
                except:
                    lambda_data = json.loads(lambda_data)
            
            S_data = spectrum['S_lambda']
            if isinstance(S_data, str):
                import ast
                try:
                    S_data = ast.literal_eval(S_data)
                except:
                    S_data = json.loads(S_data)
            
            lambda_vals = np.array(lambda_data, dtype=float) * 1e9  # nm
            S_lambda = np.array(S_data, dtype=float)
            
            # Filter out invalid values
            valid = np.isfinite(lambda_vals) & np.isfinite(S_lambda) & (lambda_vals > 0)
            lambda_vals = lambda_vals[valid]
            S_lambda = S_lambda[valid]
            
            if len(lambda_vals) > 0:
                p4.line(lambda_vals, S_lambda, line_width=2, color='purple')
                
                if 'lambda_peak' in spectrum:
                    try:
                        lambda_peak = float(spectrum['lambda_peak']) * 1e9
                        p4.line([lambda_peak, lambda_peak], [0, np.max(S_lambda)],
                               line_dash='dashed', color='red', 
                               legend_label=f"Peak: {lambda_peak:.2f} nm")
                    except (ValueError, TypeError):
                        pass
        except (ValueError, TypeError, KeyError) as e:
            print(f"Warning: Could not create spectrum plot: {e}")
            p4 = None
    
    # Callback for slider
    def update_data(attr, old, new):
        idx = time_slider.value
        source_E.data = {
            'z': z,
            'E': E[idx, :] * 1e-2,
        }
        if n_e is not None:
            source_ne.data = {
                'z': z,
                'n_e': n_e[idx, :] * 1e-6,
            }
    
    time_slider.on_change('value', update_data)
    
    # Layout
    plots = [p1]
    if p2:
        plots.append(p2)
    if p3:
        plots.append(p3)
    if p4:
        plots.append(p4)
    
    layout = column(
        time_slider,
        *plots
    )
    
    return layout


def main():
    parser = argparse.ArgumentParser(description='Visualize FDTD results with Bokeh')
    parser.add_argument('--run', type=str, required=True,
                       help='Path to simulation run directory')
    parser.add_argument('--port', type=int, default=5006,
                       help='Port for Bokeh server (default: 5006)')
    
    args = parser.parse_args()
    
    run_dir = Path(args.run)
    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}")
        return
    
    print(f"Loading simulation data from: {run_dir}")
    
    def make_document(doc):
        layout = create_app(run_dir)
        if layout:
            doc.add_root(layout)
        else:
            doc.add_root(column())
    
    print(f"\nStarting Bokeh server on http://localhost:{args.port}/")
    print("Open this URL in your browser to view the interactive visualization")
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

