"""I/O and final tide-gauge comparison for observation-driven reconstruction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.signal import butter, sosfiltfilt


def zero_phase_bandpass(
    time_seconds: np.ndarray,
    trace: np.ndarray,
    period_seconds: tuple[float, float] = (300.0, 2000.0),
    order: int = 4,
) -> np.ndarray:
    """Apply a configurable zero-phase bandpass specified by period bounds."""
    shortest_period, longest_period = period_seconds
    if shortest_period <= 0 or longest_period <= shortest_period:
        raise ValueError("Bandpass periods must be positive and increasing.")
    if order < 1:
        raise ValueError("Bandpass order must be at least one.")
    trace = np.asarray(trace, dtype=float)
    valid = np.isfinite(time_seconds) & np.isfinite(trace)
    result = np.full_like(trace, np.nan, dtype=float)
    dt = float(np.nanmedian(np.diff(np.asarray(time_seconds)[valid])))
    sos = butter(
        order,
        [1.0 / longest_period, 1.0 / shortest_period],
        btype="bandpass",
        fs=1.0 / dt,
        output="sos",
    )
    centered = trace[valid] - np.nanmedian(trace[valid])
    result[valid] = sosfiltfilt(sos, centered)
    return result


def cc_shift(
    time_seconds: np.ndarray,
    observed: np.ndarray,
    reconstructed: np.ndarray,
    window_seconds: tuple[float, float] = (0.0, 4000.0),
    shift_bounds_seconds: tuple[float, float] = (-400.0, 400.0),
    shift_step_seconds: float = 1.0,
    minimum_samples: int = 30,
) -> tuple[float, float]:
    """Find the correlation-maximizing shift over a configurable time window."""
    if shift_step_seconds <= 0:
        raise ValueError("CC shift step must be positive.")
    shifts = np.arange(
        shift_bounds_seconds[0],
        shift_bounds_seconds[1] + 0.5 * shift_step_seconds,
        shift_step_seconds,
    )
    window = (time_seconds >= window_seconds[0]) & (time_seconds <= window_seconds[1])
    best_shift, best_cc = 0.0, -np.inf
    for shift in shifts:
        reconstruction = np.interp(time_seconds[window] - shift, time_seconds, reconstructed, left=np.nan, right=np.nan)
        valid = np.isfinite(observed[window]) & np.isfinite(reconstruction)
        if np.count_nonzero(valid) < minimum_samples:
            continue
        left = observed[window][valid] - np.mean(observed[window][valid])
        right = reconstruction[valid] - np.mean(reconstruction[valid])
        denominator = np.sqrt(np.sum(left * left) * np.sum(right * right))
        if denominator > 0:
            value = float(np.sum(left * right) / denominator)
            if value > best_cc:
                best_shift, best_cc = shift, value
    return best_shift, best_cc


def plot_zero_phase_cc_comparison(
    waveform_npz: Path,
    output_dir: Path,
    bandpass_period_seconds: tuple[float, float] = (300.0, 2000.0),
    bandpass_order: int = 4,
    selected_station_names: tuple[str, ...] = (
        "Coquimbo",
        "Puerto_Aldea",
        "Pichidangui",
        "Quintero",
        "Valparaiso",
    ),
    cc_window_seconds: tuple[float, float] = (0.0, 4000.0),
    cc_shift_bounds_seconds: tuple[float, float] = (-400.0, 400.0),
    cc_shift_step_seconds: float = 1.0,
    cc_minimum_samples: int = 30,
) -> pd.DataFrame:
    with np.load(waveform_npz, allow_pickle=True) as data:
        time = np.asarray(data["tide_time"], dtype=float)
        names = data["tide_name"].astype(str)
        latitude = np.asarray(data["tide_lat"], dtype=float)
        observed = np.asarray(data["observed_water_elevation_unfiltered"], dtype=float)
        reconstructed = np.asarray(data["reconstructed_water_elevation_unfiltered"], dtype=float)
    index = np.asarray(
        [np.where(names == name)[0][0] for name in selected_station_names], dtype=int
    )
    names, latitude = names[index], latitude[index]
    observed = np.vstack(
        [
            zero_phase_bandpass(time, trace, bandpass_period_seconds, bandpass_order)
            for trace in observed[index]
        ]
    )
    reconstructed = np.vstack(
        [
            zero_phase_bandpass(time, trace, bandpass_period_seconds, bandpass_order)
            for trace in reconstructed[index]
        ]
    )
    rows = []
    for name, obs, rec in zip(names, observed, reconstructed):
        shift, coefficient = cc_shift(
            time,
            obs,
            rec,
            window_seconds=cc_window_seconds,
            shift_bounds_seconds=cc_shift_bounds_seconds,
            shift_step_seconds=cc_shift_step_seconds,
            minimum_samples=cc_minimum_samples,
        )
        rows.append({"station": name, "cc_shift_s": shift, "cc_coefficient": coefficient})
    shifts = pd.DataFrame(rows)
    by_name = shifts.set_index("station")["cc_shift_s"]

    figure, axes = plt.subplots(1, 2, figsize=(6, 5), sharey=True, constrained_layout=True)
    for panel, axis in enumerate(axes):
        axis.set_title("(a) No CC shift" if panel == 0 else "(b) With CC shift", loc="left", fontweight="bold")
        for i in np.argsort(latitude):
            shifted_time = time if panel == 0 else time + by_name[names[i]]
            axis.plot(time, observed[i] * 0.5 + latitude[i], color="#333333", lw=0.7)
            axis.plot(shifted_time, reconstructed[i] * 0.5 + latitude[i], color="#e41a1c", ls="--", lw=0.9)
            axis.text(5055, latitude[i], names[i].replace("_", " "), va="center", fontsize=6)
        axis.set(xlim=(0, 5000), ylim=(-33.5, -28.5), xlabel="Time (s)")
        axis.grid(True, axis="x", ls=":", alpha=0.4)
    axes[0].set_ylabel("Latitude (degrees S)")
    axes[1].legend(handles=[Line2D([0], [0], color="#333333", label="Observation"), Line2D([0], [0], color="#e41a1c", ls="--", label="Reconstruction")], loc="upper right", fontsize=8)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "tide_gauge_zero_phase_no_shift_vs_cc_shift.pdf", bbox_inches="tight")
    figure.savefig(output_dir / "tide_gauge_zero_phase_no_shift_vs_cc_shift.png", dpi=600, bbox_inches="tight")
    shifts.to_csv(output_dir / "tide_gauge_zero_phase_cc_shifts.csv", index=False)
    return shifts
