"""Export and inspect the observation-driven PCoMCoT input package."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pandas as pd


def write_station_dat(path: Path, time_seconds: np.ndarray, elevation: np.ndarray) -> None:
    """Write one PCoMCoT Fortran-unformatted station waveform file."""
    time_seconds = np.asarray(time_seconds, dtype="<f8")
    elevation = np.asarray(elevation, dtype="<f8")
    if time_seconds.shape != elevation.shape:
        raise ValueError("Station time and elevation arrays must have equal shapes.")
    header_bytes = 12
    data_bytes = time_seconds.size * 8
    with path.open("wb") as handle:
        handle.write(struct.pack("<i", header_bytes))
        handle.write(struct.pack("<iii", time_seconds.size, 0, 0))
        handle.write(struct.pack("<i", header_bytes))
        for values in (time_seconds, elevation):
            handle.write(struct.pack("<i", data_bytes))
            handle.write(values.tobytes())
            handle.write(struct.pack("<i", data_bytes))


def _load_observation_grid(observation_npz: Path) -> dict[str, np.ndarray]:
    with np.load(observation_npz, allow_pickle=True) as data:
        return {
            "time_seconds": np.asarray(data["time_seconds"], dtype=float),
            "water_elevation": np.asarray(data["column_data"], dtype=float),
            "water_elevation_rate": np.asarray(data["column_data_rate"], dtype=float),
            "longitude": np.asarray(data["station_lon"], dtype=float),
            "latitude": np.asarray(data["station_lat"], dtype=float),
            "source_station_index": np.asarray(data["picked_indices"], dtype=int),
        }


def _station_weights(
    water_elevation: np.ndarray,
    time_seconds: np.ndarray,
    threshold_m: float,
    time_window_seconds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    mask = (time_seconds >= time_window_seconds[0]) & (time_seconds <= time_window_seconds[1])
    if np.count_nonzero(mask) < 2:
        raise ValueError("RMS time window has fewer than two samples.")
    rms_m = np.sqrt(np.nanmean(water_elevation[:, mask] ** 2, axis=1))
    weight = (np.isfinite(rms_m) & (rms_m >= threshold_m)).astype(int)
    return rms_m, weight


def _detrend_observation_grid(
    observation_npz: Path,
    time_window_seconds: tuple[float, float],
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    """Apply the legacy station-wise demean plus linear detrend in place."""
    with np.load(observation_npz, allow_pickle=True) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}

    time = np.asarray(payload["time_seconds"], dtype=float)
    elevation = np.asarray(payload["column_data"], dtype=float)
    already_detrended = int(
        np.asarray(payload.get("column_data_stationwise_demean_detrend", 0)).item()
    )
    fit_mask = (
        np.isfinite(time)
        & (time >= time_window_seconds[0])
        & (time < time_window_seconds[1])
    )
    if np.count_nonzero(fit_mask) < 2:
        raise ValueError("Demean/detrend interval has fewer than two time samples.")

    if already_detrended:
        return _load_observation_grid(observation_npz), {
            "detrend_applied": 0,
            "detrend_tmin_s": float(np.min(time[fit_mask])),
            "detrend_tmax_s": float(np.max(time[fit_mask])),
        }

    elevation_before_detrend = elevation.copy()
    fit_time = time[fit_mask]
    time_center = float(np.mean(fit_time))
    intercept = np.full(elevation.shape[0], np.nan, dtype=float)
    slope_m_per_s = np.full(elevation.shape[0], np.nan, dtype=float)

    for station_index, trace in enumerate(elevation):
        valid = fit_mask & np.isfinite(trace)
        if np.count_nonzero(valid) < 2:
            continue
        centered_time = time[valid] - time_center
        design = np.column_stack([np.ones(np.count_nonzero(valid)), centered_time])
        intercept_i, slope_i = np.linalg.lstsq(design, trace[valid], rcond=None)[0]
        elevation[station_index, valid] = trace[valid] - (
            intercept_i + slope_i * centered_time
        )
        intercept[station_index] = intercept_i
        slope_m_per_s[station_index] = slope_i

    payload["column_data"] = elevation
    payload["column_data_stationwise_demean_detrend"] = np.array(1, dtype=np.int8)
    payload["column_data_detrend_tmin_s"] = np.array(float(np.min(fit_time)))
    payload["column_data_detrend_tmax_s"] = np.array(float(np.max(fit_time)))
    payload["column_data_detrend_intercept_m"] = intercept
    payload["column_data_detrend_slope_m_per_s"] = slope_m_per_s
    temporary_path = observation_npz.with_name(
        observation_npz.stem + ".tmp_detrend.npz"
    )
    np.savez_compressed(temporary_path, **payload)
    temporary_path.replace(observation_npz)

    return _load_observation_grid(observation_npz), {
        "detrend_applied": 1,
        "detrend_tmin_s": float(np.min(fit_time)),
        "detrend_tmax_s": float(np.max(fit_time)),
        "rms_before_detrend_m": float(np.sqrt(np.nanmean(elevation_before_detrend**2))),
        "rms_after_detrend_m": float(np.sqrt(np.nanmean(elevation**2))),
    }


def _write_i_time_reversal(template: Path, output: Path, weight: np.ndarray) -> None:
    lines = template.read_text().splitlines()
    if len(lines) < 5:
        raise ValueError("Unexpected i_TimeReversal template format.")
    lines[0] = "./data_obs/"
    output.write_text("\n".join(lines[:5] + [" ".join(map(str, weight))]) + "\n")


def export_pcomcot_input(
    observation_npz: Path,
    i_time_reversal_template: Path,
    output_dir: Path,
    available_seconds: float = 7200.0,
    rms_threshold_m: float = 0.01,
    rms_time_window_seconds: tuple[float, float] = (0.0, 7200.0),
    detrend_time_window_seconds: tuple[float, float] = (0.0, 7200.0),
) -> dict[str, int | Path]:
    """Create a self-contained PCoMCoT input folder from the step 2 grid."""
    grid, detrend_summary = _detrend_observation_grid(
        observation_npz,
        detrend_time_window_seconds,
    )
    time = grid["time_seconds"]
    elevation = grid["water_elevation"]
    rms_m, weight = _station_weights(
        elevation, time, rms_threshold_m, rms_time_window_seconds
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    data_obs_dir = output_dir / "data_obs"
    data_obs_dir.mkdir(exist_ok=True)
    for stale_file in data_obs_dir.glob("Station*.dat"):
        stale_file.unlink()

    cutoff = int(np.searchsorted(time, available_seconds, side="left"))
    for station_number, trace in enumerate(elevation, start=1):
        waveform = trace.copy()
        waveform[cutoff:] = 0.0
        write_station_dat(
            data_obs_dir / f"Station{station_number:04d}.dat",
            time[::-1],
            waveform[::-1],
        )

    station_table = pd.DataFrame(
        {
            "station_number": np.arange(1, elevation.shape[0] + 1),
            "source_station_number": grid["source_station_index"] + 1,
            "longitude": grid["longitude"],
            "latitude": grid["latitude"],
            "rms_m": rms_m,
            "weight": weight,
        }
    )
    with (output_dir / "Stations.ctl").open("w") as handle:
        for row in station_table.itertuples(index=False):
            handle.write(f"{row.longitude:.6f} {row.latitude:.6f} {row.source_station_number:d}\n")
    station_table.to_csv(output_dir / "station_coordinates.csv", index=False)
    station_table.to_csv(output_dir / "station_rms_weights.csv", index=False)
    np.savez_compressed(
        output_dir / "station_rms_weights.npz",
        **{column: station_table[column].to_numpy() for column in station_table},
    )
    _write_i_time_reversal(i_time_reversal_template, output_dir / "i_TimeReversal", weight)
    shutil.copy2(observation_npz, output_dir / "observation_grid.npz")

    metadata = {
        "available_input_seconds": available_seconds,
        "rms_threshold_m": rms_threshold_m,
        "rms_time_window_seconds": list(rms_time_window_seconds),
        "detrend_time_window_seconds": list(detrend_time_window_seconds),
        "station_count": int(elevation.shape[0]),
        "sample_count": int(time.size),
        "sample_interval_seconds": float(np.nanmedian(np.diff(time))),
        "waveform_units": "water elevation, m",
        "time_units": "seconds after 2025-07-30 19:34:52 UTC",
        "target_model": "PCOMCOT F3.0 time-reversal branch",
        "model_provenance": (
            "Third-party PCOMCOT F3.0 time-reversal branch, privately provided "
            "by an author of An and Meng (2017)"
        ),
        "stationwise_demean_linear_detrend": True,
        "detrend_fit_window_seconds": [
            detrend_summary["detrend_tmin_s"],
            detrend_summary["detrend_tmax_s"],
        ],
        "station_file_time_order": "reverse chronological",
        "station_file_waveform_order": "reverse chronological",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {
        "output_dir": output_dir,
        "stations": int(elevation.shape[0]),
        "samples": int(time.size),
        "active_stations": int(np.count_nonzero(weight)),
    }
