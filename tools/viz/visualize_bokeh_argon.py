#!/usr/bin/env python
"""
Focused Bokeh dashboard for a single Argon run (e.g., test_case_new).

Shows the headline plots from the report (field & ionization profiles,
spectrum) plus the recommended diagnostics for the exit region:
    • spatial snapshot near the exit window
    • transmitted waveform with an adjustable temporal gate

Usage:
    python tools/viz/visualize_bokeh_argon.py --run data/runs/test_case_new
"""

import argparse
from pathlib import Path

import h5py
import json
import numpy as np

from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler
from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    RangeSlider,
    Slider,
    Span,
)
from bokeh.plotting import figure
from bokeh.server.server import Server

MAX_TIME_SAMPLES = 600
MAX_SPACE_SAMPLES = 600


def _compute_stride(length, max_samples):
    if max_samples is None or length <= max_samples:
        return 1
    return max(1, int(np.ceil(length / max_samples)))


def load_run(run_path):
    """Load downsampled field data plus high-resolution exit information."""
    run_dir = Path(run_path)
    data = {}

    fields_file = run_dir / "fields.h5"
    if not fields_file.exists():
        raise FileNotFoundError(f"Missing fields.h5 in {run_dir}")

    with h5py.File(fields_file, "r") as f:
        E_ds = f["E"]
        t_ds = f["t"]
        z_ds = f["z"]
        exit_index = int(f.attrs.get("exit_index", E_ds.shape[1] - 1))
        exit_window = int(f.attrs.get("exit_window_cells", 1))
        lambda_nm = float(f.attrs.get("lambda_0_nm", np.nan))

        t_stride = _compute_stride(E_ds.shape[0], MAX_TIME_SAMPLES)
        z_stride = _compute_stride(E_ds.shape[1], MAX_SPACE_SAMPLES)

        data["E_line"] = np.array(E_ds[::t_stride, ::z_stride], dtype=np.float32)
        data["t_line"] = np.array(t_ds[::t_stride], dtype=np.float64)
        data["z_line"] = np.array(z_ds[::z_stride], dtype=np.float64)
        data["exit_index"] = exit_index // max(z_stride, 1)
        data["lambda_nm"] = lambda_nm

        # High-resolution exit-region block (for transmitted waveform/space profile)
        exit_window = max(1, min(exit_window, exit_index + 1))
        exit_start = max(0, exit_index - exit_window + 1)
        data["z_exit"] = np.array(z_ds[exit_start : exit_index + 1], dtype=np.float64)
        data["E_exit"] = np.array(E_ds[:, exit_start : exit_index + 1], dtype=np.float32)
        data["t_full"] = np.array(t_ds, dtype=np.float64)
        data["exit_window"] = exit_window

    plasma_file = run_dir / "plasma.h5"
    if plasma_file.exists():
        with h5py.File(plasma_file, "r") as f:
            if "n_e" in f:
                data["n_e_line"] = np.array(
                    f["n_e"][::t_stride, ::z_stride], dtype=np.float32
                )

    spectrum_file = run_dir / "spectrum.json"
    if spectrum_file.exists():
        with open(spectrum_file, "r") as f:
            spec = json.load(f)
            if "lambda_vals" in spec and "S_lambda" in spec:
                data["spectrum"] = {
                    "lambda_vals": np.array(spec["lambda_vals"], dtype=float),
                    "S_lambda": np.array(spec["S_lambda"], dtype=float),
                    "lambda_peak": spec.get("lambda_peak", None),
                    "delta_lambda_sim": spec.get("delta_lambda_sim", None),
                }

    return data


def build_document(run_path, doc):
    data = load_run(run_path)

    E_line = data["E_line"] * 1e-2  # V/cm
    z_line_um = data["z_line"] * 1e6
    t_line_fs = data["t_line"] * 1e15
    n_e_line = data.get("n_e_line", None)
    if n_e_line is not None:
        n_e_line_cm = n_e_line * 1e-6

    # Exit-region data
    z_exit_um = data["z_exit"] * 1e6
    E_exit_cm = data["E_exit"] * 1e-2
    t_full_fs = data["t_full"] * 1e15
    E_transmitted = np.mean(E_exit_cm, axis=1)

    lambda_nm = data.get("lambda_nm", np.nan)
    spec = data.get("spectrum", None)

    # Data sources
    field_source = ColumnDataSource(data={"z": z_line_um, "E": E_line[0]})
    ne_source = ColumnDataSource(
        data={"z": z_line_um, "n_e": n_e_line_cm[0]} if n_e_line is not None else {}
    )
    exit_source = ColumnDataSource(data={"z_exit": z_exit_um, "E_exit": E_exit_cm[0]})
    transmitted_source = ColumnDataSource(
        data={"t": t_full_fs, "E": E_transmitted}
    )
    gate_source = ColumnDataSource(data={"t_gate": [], "E_gate": []})

    if spec:
        spectrum_source = ColumnDataSource(
            data={
                "lambda_nm": spec["lambda_vals"] * 1e9,
                "S_lambda": spec["S_lambda"],
            }
        )
    else:
        spectrum_source = None

    # Sliders
    time_slider = Slider(
        title="Field / Ionization Time Index",
        start=0,
        end=len(t_line_fs) - 1,
        value=0,
        step=1,
        width=600,
    )

    exit_slider = Slider(
        title="Exit Window Time Index",
        start=0,
        end=len(t_full_fs) - 1,
        value=0,
        step=1,
        width=600,
    )

    gate_slider = RangeSlider(
        title="Transmitted Window (fs)",
        start=float(t_full_fs[0]),
        end=float(t_full_fs[-1]),
        value=(float(t_full_fs[0]), float(t_full_fs[0] + 200)),
        step=1.0,
        width=600,
    )

    # Figures
    p_field = figure(
        width=700,
        height=300,
        title="Electric Field vs Position (Argon)",
        x_axis_label="z (μm)",
        y_axis_label="E (V/cm)",
        tools="pan,box_zoom,reset,save",
    )
    p_field.line("z", "E", source=field_source, line_width=2, color="navy")

    if n_e_line is not None:
        p_ne = figure(
            width=700,
            height=300,
            title="Electron Density vs Position",
            x_axis_label="z (μm)",
            y_axis_label="n_e (cm⁻³)",
            y_axis_type="log",
            tools="pan,box_zoom,reset,save",
        )
        p_ne.line("z", "n_e", source=ne_source, line_width=2, color="crimson")
    else:
        p_ne = None

    p_exit = figure(
        width=700,
        height=300,
        title="Exit-Window Field Profile",
        x_axis_label="z (μm, last window)",
        y_axis_label="E (V/cm)",
        tools="pan,box_zoom,reset,save",
    )
    p_exit.line("z_exit", "E_exit", source=exit_source, line_width=2, color="olive")

    p_time = figure(
        width=700,
        height=300,
        title="Transmitted Field (Averaged Exit Window)",
        x_axis_label="t (fs)",
        y_axis_label="E (V/cm)",
        tools="pan,box_zoom,reset,save",
    )
    p_time.line("t", "E", source=transmitted_source, line_width=1.5, color="black")
    p_time.line(
        "t_gate",
        "E_gate",
        source=gate_source,
        line_width=3,
        color="tomato",
        legend_label="Selected window",
    )
    p_time.legend.location = "top_right"

    if spectrum_source is not None:
        p_spec = figure(
            width=700,
            height=300,
            title="Spectrum of Transmitted Pulse",
            x_axis_label="Wavelength (nm)",
            y_axis_label="Power (arb.)",
            tools="pan,box_zoom,reset,save",
        )
        p_spec.line("lambda_nm", "S_lambda", source=spectrum_source, line_width=2)
        if np.isfinite(lambda_nm):
            span = Span(location=lambda_nm, dimension="height", line_color="green", line_dash="dashed")
            p_spec.add_layout(span)
    else:
        p_spec = None

    # Callbacks
    def update_field(attr, old, new):
        idx = int(time_slider.value)
        field_source.data = {"z": z_line_um, "E": E_line[idx]}
        if n_e_line is not None:
            ne_source.data = {"z": z_line_um, "n_e": n_e_line_cm[idx]}

    def update_exit(attr, old, new):
        idx = int(exit_slider.value)
        idx = max(0, min(idx, len(t_full_fs) - 1))
        exit_source.data = {"z_exit": z_exit_um, "E_exit": E_exit_cm[idx]}

    def update_gate(attr, old, new):
        t0, t1 = gate_slider.value
        mask = (t_full_fs >= t0) & (t_full_fs <= t1)
        gate_source.data = {
            "t_gate": t_full_fs[mask],
            "E_gate": E_transmitted[mask],
        }

    time_slider.on_change("value", update_field)
    exit_slider.on_change("value", update_exit)
    gate_slider.on_change("value", update_gate)

    # Initialize gate source
    update_gate(None, None, None)

    layout_elements = [
        column(time_slider, p_field, *( [p_ne] if p_ne else [] )),
        column(exit_slider, p_exit),
        column(gate_slider, p_time),
    ]

    if p_spec is not None:
        layout_elements.append(column(p_spec))

    doc.add_root(row(*layout_elements))
    doc.title = f"Argon Run Viewer ({Path(run_path).name})"


def main():
    parser = argparse.ArgumentParser(description="Bokeh viewer for a single Argon run")
    parser.add_argument(
        "--run",
        type=str,
        default="data/runs/test_case_new",
        help="Path to the run directory",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5007,
        help="Port for the Bokeh server",
    )
    args = parser.parse_args()

    handler = FunctionHandler(lambda doc: build_document(args.run, doc))
    app = Application(handler)

    server = Server({"/": app}, port=args.port, allow_websocket_origin=["localhost:{}".format(args.port)])
    url = f"http://localhost:{args.port}/"
    print(f"Bokeh app available at {url}")
    server.start()
    server.io_loop.add_callback(server.show, "/")
    server.io_loop.start()


if __name__ == "__main__":
    main()
