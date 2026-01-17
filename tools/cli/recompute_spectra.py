#!/usr/bin/env python
"""
Recompute spectral analysis for existing simulation runs.

Usage:
    python tools/cli/recompute_spectra.py --base data/runs/all_gases
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.plasma_fdtd.spectrum import (  # noqa: E402
    analyze_transmitted_pulse,
    compute_theoretical_wavelength_shift,
)


def load_fields(run_dir):
    fields_path = run_dir / "fields.h5"
    if not fields_path.exists():
        raise FileNotFoundError(f"Missing fields.h5 in {run_dir}")

    with h5py.File(fields_path, "r") as f:
        E = f["E"][()]
        t = f["t"][()]
        z = f["z"][()]
        lambda_0_nm = f.attrs.get("lambda_0_nm", None)
        exit_index = int(f.attrs.get("exit_index", E.shape[1] - 1))
        exit_window = int(f.attrs.get("exit_window_cells", 1))

    if lambda_0_nm is None:
        raise KeyError(f"fields.h5 in {run_dir} missing lambda_0_nm attribute")

    return E, t, z, lambda_0_nm, exit_index, exit_window


def load_plasma(run_dir):
    plasma_path = run_dir / "plasma.h5"
    if not plasma_path.exists():
        return None, None

    with h5py.File(plasma_path, "r") as f:
        n_e = f["n_e"][()]
        z = f["z"][()]
        t = f["t"][()]

    return n_e, (z, t)


def save_spectrum(run_dir, spectrum_results):
    spectrum_file = run_dir / "spectrum.json"
    spectrum_save = {}
    for key, value in spectrum_results.items():
        if isinstance(value, np.ndarray):
            spectrum_save[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            spectrum_save[key] = float(value)
        else:
            spectrum_save[key] = value

    with open(spectrum_file, "w") as f:
        json.dump(spectrum_save, f, indent=2)


def recompute_spectrum(run_dir, obs_offset):
    print(f"\nProcessing {run_dir} ...")
    E, t, z, lambda_0_nm, exit_index, exit_window = load_fields(run_dir)

    if E.ndim != 2 or E.shape[1] == 0:
        raise ValueError(f"Unexpected E array shape {E.shape} in {run_dir}")

    lambda_0 = lambda_0_nm * 1e-9

    exit_index = min(max(exit_index, 0), E.shape[1] - 1)
    exit_window = max(1, min(exit_window, exit_index + 1))
    start_idx = max(0, exit_index - exit_window + 1)
    E_slice = E[:, start_idx:exit_index + 1]
    if E_slice.ndim == 2 and E_slice.shape[1] > 1:
        E_transmitted = np.mean(E_slice, axis=1)
    else:
        E_transmitted = E_slice[:, 0]
    peak_idx = int(np.argmax(np.abs(E_transmitted))) if len(E_transmitted) > 0 else 0
    time_index = max(0, peak_idx - max(0, obs_offset))
    spectrum_results = analyze_transmitted_pulse(E_transmitted, t, lambda_0)

    n_e, grid = load_plasma(run_dir)
    if n_e is not None and grid is not None:
        z_plasma, t_plasma = grid
        try:
            delta_lambda_theory = compute_theoretical_wavelength_shift(
                lambda_0, n_e, z_plasma, t_plasma, time_index=time_index
            )
            spectrum_results["delta_lambda_theory"] = delta_lambda_theory
        except Exception as exc:
            print(f"  Warning: theoretical shift failed: {exc}")

    save_spectrum(run_dir, spectrum_results)

    print("  Spectral analysis:")
    print(f"    Peak wavelength: {spectrum_results['lambda_peak'] * 1e9:.2f} nm")
    print(f"    Weighted shift: {spectrum_results['delta_lambda_sim'] * 1e9:.4f} nm")
    if "delta_lambda_theory" in spectrum_results:
        print(
            f"    Theoretical shift: {spectrum_results['delta_lambda_theory'] * 1e9:.4f} nm"
        )


def main():
    parser = argparse.ArgumentParser(description="Recompute spectra for saved runs")
    parser.add_argument(
        "--base",
        type=str,
        default="data/runs/all_gases",
        help="Base directory containing run subdirectories",
    )
    parser.add_argument(
        "--runs",
        type=str,
        nargs="*",
        help="Specific run subdirectories to process (default: all subdirectories)",
    )
    parser.add_argument(
        "--obs-offset",
        type=int,
        default=200,
        help="Time index offset (steps) before transmitted peak for theoretical shift",
    )
    args = parser.parse_args()

    base_dir = Path(args.base)
    if not base_dir.exists():
        print(f"Error: base directory not found: {base_dir}")
        return 1

    run_dirs = []
    if args.runs:
        for run_name in args.runs:
            run_dir = base_dir / run_name
            if run_dir.exists():
                run_dirs.append(run_dir)
            else:
                print(f"Warning: run directory not found: {run_dir}")
    else:
        run_dirs = [p for p in base_dir.iterdir() if p.is_dir()]

    if not run_dirs:
        print("No run directories found to process.")
        return 0

    for run_dir in sorted(run_dirs):
        try:
            recompute_spectrum(run_dir, obs_offset=max(0, args.obs_offset))
        except Exception as exc:
            print(f"  Error processing {run_dir}: {exc}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
