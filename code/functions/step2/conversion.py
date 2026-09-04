"""DAS conversion and final cross-segment 2-D median reconstruction input."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

TIME_KAM_EQ = pd.Timestamp("2025-07-29T23:24:52")
START_INDEX = 71000 + 600 + 1000
OUTPUT_DT_SECONDS = 1.0
STATION_DOWNSAMPLE = 10
STATION_GRID_STOP = 5195
NEIGHBOR_COUNT = 4

SEGMENTS = {
    1: {"name": "CCN.N", "lon_key": "ccn_lon", "lat_key": "ccn_lat"},
    2: {"name": "SER.N", "lon_key": "sern_lon", "lat_key": "sern_lat"},
    3: {"name": "SER.S", "lon_key": "sers_lon", "lat_key": "sers_lat"},
}


def orient_distance_time(values: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Return a two-dimensional array organized as channel by time."""
    values = np.asarray(values, dtype=float)
    distance = np.asarray(distance, dtype=float)
    if values.shape[0] == distance.size:
        return values
    if values.shape[1] == distance.size:
        return values.T
    raise ValueError(f"Cannot orient array {values.shape} for {distance.size} distances.")


def select_distance_grid(
    values: np.ndarray, source_distance: np.ndarray, target_distance: np.ndarray
) -> np.ndarray:
    """Match a raw DAS matrix to the calibrated channel-distance grid."""
    values = orient_distance_time(values, source_distance)
    source_distance = np.asarray(source_distance, dtype=float)
    target_distance = np.asarray(target_distance, dtype=float)
    if np.array_equal(source_distance, target_distance):
        return values

    source_order = np.argsort(source_distance)
    sorted_distance = source_distance[source_order]
    insert = np.searchsorted(sorted_distance, target_distance)
    left = np.clip(insert - 1, 0, sorted_distance.size - 1)
    right = np.clip(insert, 0, sorted_distance.size - 1)
    nearest_sorted = np.where(
        np.abs(sorted_distance[left] - target_distance)
        <= np.abs(sorted_distance[right] - target_distance),
        left,
        right,
    )
    indices = source_order[nearest_sorted]
    if not np.allclose(source_distance[indices], target_distance, rtol=0.0, atol=1e-6):
        raise ValueError("The calibrated and raw DAS distance grids cannot be matched.")
    return values[indices, :]


def rms_profile(
    values: np.ndarray,
    time: pd.DatetimeIndex,
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp],
) -> np.ndarray:
    time = pd.to_datetime(time)
    mask = (time >= coefficient_window[0]) & (time <= coefficient_window[1])
    if np.count_nonzero(mask) < 2:
        raise ValueError("Coefficient window is not represented in this time axis.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rms = np.sqrt(np.nanmean(values[:, mask] ** 2, axis=1))
    rms[~np.isfinite(rms) | (rms <= 0)] = np.nan
    return rms


def fill_by_distance(values: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Linearly fill isolated missing calibration factors along one segment."""
    output = np.asarray(values, dtype=float).copy()
    distance = np.asarray(distance, dtype=float)
    valid = np.isfinite(output) & np.isfinite(distance)
    if np.count_nonzero(valid) < 2:
        raise ValueError("Fewer than two finite calibration coefficients.")
    order = np.argsort(distance[valid])
    output[~valid] = np.interp(
        distance[~valid], distance[valid][order], output[valid][order]
    )
    return output


def load_compare_file(
    data_dir: Path, segment: int
) -> dict[str, np.ndarray | pd.DatetimeIndex | float]:
    """Load the Step 1 matched synthetic/DAS product for one segment."""
    path = data_dir / f"synthetic_das_compare_seg{segment}.npz"
    with np.load(path, allow_pickle=True) as data:
        synthetic_distance = np.asarray(data["synthetic_distance"], dtype=float)
        das_distance = np.asarray(data["das_distance"], dtype=float)
        return {
            "synthetic_time": pd.to_datetime(data["timevecdate_derivative"]),
            "synthetic_distance": synthetic_distance,
            "synthetic_rate": orient_distance_time(
                data["timeseries_2d_derivative"], synthetic_distance
            ),
            "das_time": pd.to_datetime(data["das_time"]),
            "das_distance": das_distance,
            "das_rate": orient_distance_time(data["das_values"], das_distance),
            "synthetic_dt": float(data["synthetic_dt"]),
            "observation_dt": float(data["observation_dt"]),
        }


def fit_conversion_coefficient(
    compare: dict[str, np.ndarray | pd.DatetimeIndex | float],
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp],
) -> np.ndarray:
    """Fit the selected fixed channel-wise DAS-to-rate conversion factor."""
    synthetic_rms = rms_profile(
        np.asarray(compare["synthetic_rate"]),
        pd.DatetimeIndex(compare["synthetic_time"]),
        coefficient_window,
    )
    observed_rms = rms_profile(
        np.asarray(compare["das_rate"]),
        pd.DatetimeIndex(compare["das_time"]),
        coefficient_window,
    )
    synthetic_distance = np.asarray(compare["synthetic_distance"], dtype=float)
    observed_distance = np.asarray(compare["das_distance"], dtype=float)

    valid = np.isfinite(synthetic_distance) & np.isfinite(synthetic_rms)
    valid &= synthetic_rms > 0
    if np.count_nonzero(valid) < 2:
        raise ValueError("Synthetic waveform has insufficient finite RMS values.")
    order = np.argsort(synthetic_distance[valid])
    synthetic_on_observed = np.interp(
        observed_distance,
        synthetic_distance[valid][order],
        synthetic_rms[valid][order],
        left=np.nan,
        right=np.nan,
    )
    coefficient = np.full_like(observed_distance, np.nan, dtype=float)
    valid = np.isfinite(synthetic_on_observed) & np.isfinite(observed_rms)
    valid &= (synthetic_on_observed > 0) & (observed_rms > 0)
    coefficient[valid] = synthetic_on_observed[valid] / observed_rms[valid]
    return fill_by_distance(coefficient, observed_distance)
