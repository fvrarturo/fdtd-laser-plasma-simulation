# 1D FDTD Laser-Plasma Interaction Simulation

Reproduction of a 1D Maxwell/FDTD simulation of high-intensity femtosecond laser pulses propagating through noble gases. The model couples electromagnetic field propagation to stepwise tunnel ionization, using the evolving free-electron density to predict plasma-induced self-blue-shift of the pulse spectrum.

## Overview

This codebase implements:
- **1D FDTD solver** with Yee grid for Maxwell equations
- **ADK tunneling ionization** model for noble gases
- **Drude model** for plasma current evolution
- **PML absorbing boundaries** to minimize reflections
- **Spectral analysis** tools to measure wavelength shifts
- **Validation** against theoretical wavelength shift formula

## Installation

### Requirements

- Python 3.11+
- NumPy, SciPy, Matplotlib
- h5py, PyYAML

## Quick Start

### Single Run

Run a single simulation case:

```bash
python tools/cli/run_case.py \
    --pulse config/pulse.yml \
    --grid config/grid.yml \
    --medium config/medium.yml \
    --out data/runs/test_case
```

Results will be saved to `data/runs/test_case/`:
- `fields.h5`: Electric and magnetic field histories
- `plasma.h5`: Electron density and current density histories
- `diagnostics.json`: Energy, CFL, and validation metrics
- `spectrum.json`: Spectral analysis and wavelength shift

### Parameter Sweep

Run a parameter sweep over intensities, densities, and gases:

```bash
python tools/cli/sweep.py \
    --pulse-base config/pulse.yml \
    --grid config/grid.yml \
    --medium-base config/medium.yml \
    --out data/runs/sweep \
    --intensities 5e15 1e16 2e16 \
    --densities 5e17 1e18 5e18 \
    --gases He Ne Ar
```

Results include:
- Individual case directories with full data
- `sweep_summary.csv`: Summary table of all cases

### Interactive Visualization (Bokeh)

View simulation results interactively:

```bash
python tools/viz/visualize_bokeh.py --run data/runs/test_case_final
```

Then open `http://localhost:5006/` in your browser. Features:
- Time slider to scroll through simulation
- Electric field and electron density plots
- Diagnostics and spectrum visualization
- Interactive hover tools

## Configuration

### Pulse Configuration (`config/pulse.yml`)

- `lambda_0_nm`: Center wavelength (nm)
- `duration_fs`: Pulse duration FWHM (fs)
- `I_0_Wcm2`: Peak intensity (W/cm²)

### Grid Configuration (`config/grid.yml`)

- `dz`: Spatial step (m) - should resolve wavelength (~30-40 pts/λ)
- `L`: Domain length (m)
- `dt`: Time step (s) - must satisfy CFL: `c*dt <= dz`
- `N_steps`: Number of time steps
- `boundary_type`: 'PML', 'Mur', or 'periodic'
- `N_pml`: Number of PML cells (if using PML)

### Medium Configuration (`config/medium.yml`)

- `gas_name`: 'He', 'Ne', 'Ar', 'Kr', or 'Xe'
- `n_0_cm3`: Initial neutral density (cm⁻³)
- `nu`: Collision frequency (s⁻¹), default 0 (collisionless)

## Physics

### Maxwell Equations (1D)

- **Faraday**: `∂H/∂t = -(1/μ₀) ∂E/∂z`
- **Ampère**: `∂E/∂t = (1/ε₀)(-∂H/∂z - J)`

### Plasma Current (Drude Model)

- `∂J/∂t = (qₑ²nₑ/mₑ)E - νJ`

### Ionization (ADK)

- `∂nₑ/∂t = W_ADK(E)(n_neutral - nₑ)`

### Wavelength Shift (Validation)

Theoretical shift:
```
Δλ = -[qₑ²λ₀/(3ε₀·2πc³mₑ)] ∫∫ ∂nₑ/∂t dz dt
```

This is compared against the simulated shift from FFT analysis of the transmitted pulse spectrum.

## Validation Checklist

Before trusting results, verify:

- [ ] CFL ≤ 0.99 (printed in diagnostics)
- [ ] a₀ < 1 (non-relativistic; checked at startup)
- [ ] No boundary ringing (inspect field plots)
- [ ] Energy stable (check diagnostics.json)
- [ ] |Δλ_sim - Δλ_theory| ≤ 20% (validation target)

## Project Structure

```
Plasma_Physics/
├── config/              # YAML configuration files
│   ├── pulse.yml
│   ├── grid.yml
│   └── medium.yml
├── src/                 # Source code
│   └── plasma_fdtd/     # Main package
│       ├── fdtd_1d.py       # Main FDTD solver
│       ├── ionization_adk.py # ADK ionization model
│       ├── plasma_current.py # Drude current model
│       ├── boundaries.py    # PML/Mur boundaries
│       ├── diagnostics.py   # Energy tracking
│       ├── spectrum.py      # FFT and spectral analysis
│       └── units_gaussian.py # Unit conversions
├── tools/               # Command-line tools and utilities
│   ├── cli/             # CLI scripts
│   │   ├── run_case.py      # Single run script
│   │   ├── run_all_gases.py # Run all gases
│   │   ├── sweep.py         # Parameter sweep script
│   │   └── recompute_spectra.py # Recompute spectra
│   └── viz/             # Visualization scripts
│       ├── visualize_bokeh.py # Interactive Bokeh dashboard
│       ├── visualize_bokeh_multi.py # Multi-gas dashboard
│       └── visualize_bokeh_argon.py # Argon-focused dashboard
├── data/
│   ├── nist_atoms.yaml  # Gas ionization potentials
│   └── runs/            # Simulation outputs
├── notebooks/
│   └── analysis.ipynb   # Analysis and plotting
└── README.md
```

## Known Limitations

1. **1D approximation**: Ignores transverse effects and defocusing
2. **Non-relativistic**: Breaks down when a₀ ≥ 1
3. **Single ionization**: Simplified model; full stepwise ionization needs NIST data
4. **Long interactions**: May create unphysical return-path plasma without recombination
5. **Boundary artifacts**: Can occur if grid is too coarse or PML misconfigured

## Troubleshooting

### CFL Violation
- Reduce `dt` in `config/grid.yml`
- Ensure `c*dt <= dz`

### Energy Growth
- Check boundary conditions
- Verify PML is properly configured
- Reduce intensity if entering relativistic regime

### Wavelength Shift Mismatch
- Check grid resolution (should be ~30-40 pts/λ)
- Verify ionization model parameters
- Ensure pulse fully exits domain before analysis

### Slow Performance
- Reduce `save_interval` or disable field saving
- Use fewer time steps for testing
- Consider Numba JIT compilation (future enhancement)

## Citations

If using this code, please cite the original paper methodology:
- ADK ionization: Ammosov, Delone, Krainov (1986)
- FDTD method: Yee (1966)
- PML boundaries: Berenger (1994)
