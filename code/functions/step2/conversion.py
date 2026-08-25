"""Selected DAS-to-water-elevation-rate conversion used for the release."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


COEFFICIENT_WINDOW = (
    pd.Timestamp("2025-07-30T20:00:00"),
    pd.Timestamp("2025-07-30T23:00:00"),
)
SPATIAL_WINDOW_KM = 10.0
SPATIAL_CENTER_STEP_KM = 1.0
SPATIAL_REMOVE_FRACTION = 0.40
SPATIAL_MIN_COUNT = 3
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
    """Select channels on a calibrated distance grid without extrapolation."""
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
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp] = COEFFICIENT_WINDOW,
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
    values = np.asarray(values, dtype=float).copy()
    distance = np.asarray(distance, dtype=float)
    valid = np.isfinite(values) & np.isfinite(distance)
    if np.count_nonzero(valid) < 2:
        raise ValueError("Fewer than two finite calibration coefficients.")
    order = np.argsort(distance[valid])
    values[~valid] = np.interp(
        distance[~valid], distance[valid][order], values[valid][order]
    )
    return values


def load_compare_file(data_dir: Path, segment: int) -> dict:
    path = data_dir / f"synthetic_das_compare_seg{segment}.npz"
    with np.load(path, allow_pickle=True) as data:
        synthetic_time = pd.to_datetime(data["timevecdate_derivative"])
        synthetic_distance = np.asarray(data["synthetic_distance"], dtype=float)
        synthetic_rate = orient_distance_time(
            data["timeseries_2d_derivative"], synthetic_distance
        )
        das_time = pd.to_datetime(data["das_time"])
        das_distance = np.asarray(data["das_distance"], dtype=float)
        das_rate = orient_distance_time(data["das_values"], das_distance)
        return {
            "synthetic_time": synthetic_time,
            "synthetic_distance": synthetic_distance,
            "synthetic_rate": synthetic_rate,
            "das_time": das_time,
            "das_distance": das_distance,
            "das_rate": das_rate,
            "synthetic_dt": float(data["synthetic_dt"]),
            "observation_dt": float(data["observation_dt"]),
        }


def fit_conversion_coefficient(
    compare: dict,
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp] = COEFFICIENT_WINDOW,
) -> np.ndarray:
    synthetic_rms = rms_profile(
        compare["synthetic_rate"], compare["synthetic_time"], coefficient_window
    )
    observed_rms = rms_profile(
        compare["das_rate"], compare["das_time"], coefficient_window
    )
    synthetic_distance = compare["synthetic_distance"]
    observed_distance = compare["das_distance"]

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


def trimmed_median_by_time(
    samples: np.ndarray, remove_fraction: float = SPATIAL_REMOVE_FRACTION
) -> np.ndarray:
    """Median after excluding a fraction of the smallest absolute values."""
    result = np.full(samples.shape[1], np.nan, dtype=float)
    for time_index in range(samples.shape[1]):
        values = samples[:, time_index]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        n_remove = int(np.floor(values.size * remove_fraction))
        order = np.argsort(np.abs(values))
        result[time_index] = np.nanmedian(values[order[n_remove:]])
    return result


def apply_selected_spatial_median(
    water_elevation_rate: np.ndarray,
    distance_m: np.ndarray,
    spatial_window_km: float = SPATIAL_WINDOW_KM,
    spatial_center_step_km: float = SPATIAL_CENTER_STEP_KM,
    spatial_remove_fraction: float = SPATIAL_REMOVE_FRACTION,
    spatial_min_count: int = SPATIAL_MIN_COUNT,
) -> np.ndarray:
    """Apply a configurable 1-D spatial median without legacy flags."""
    if spatial_window_km <= 0 or spatial_center_step_km <= 0:
        raise ValueError("Spatial window and center step must be positive.")
    if not 0.0 <= spatial_remove_fraction < 1.0:
        raise ValueError("Spatial remove fraction must be in [0, 1).")
    if spatial_min_count < 1:
        raise ValueError("Spatial minimum count must be at least one.")
    values = orient_distance_time(water_elevation_rate, distance_m)
    distance_m = np.asarray(distance_m, dtype=float)
    output = values.copy()
    all_zero = np.all(~np.isfinite(values) | (values == 0.0), axis=1)
    source = np.isfinite(distance_m) & ~all_zero
    if np.count_nonzero(source) < spatial_min_count:
        return output

    distance_km = distance_m / 1000.0
    centers = np.arange(
        np.nanmin(distance_km),
        np.nanmax(distance_km) + 0.5 * spatial_center_step_km,
        spatial_center_step_km,
    )
    half_window = 0.5 * spatial_window_km
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    for center_index, center in enumerate(centers):
        in_window = source & (np.abs(distance_km - center) <= half_window)
        if np.count_nonzero(in_window) < spatial_min_count:
            continue
        reduced = trimmed_median_by_time(values[in_window, :], spatial_remove_fraction)
        left = -np.inf if center_index == 0 else midpoints[center_index - 1]
        right = np.inf if center_index == centers.size - 1 else midpoints[center_index]
        target = (distance_km >= left) & (distance_km < right)
        output[target, :] = reduced[None, :]
    return output


def save_coefficients(
    data_dir: Path,
    output_dir: Path,
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp] = COEFFICIENT_WINDOW,
    spatial_window_km: float = SPATIAL_WINDOW_KM,
    spatial_remove_fraction: float = SPATIAL_REMOVE_FRACTION,
) -> dict[int, np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    coefficients: dict[int, np.ndarray] = {}
    payload: dict[str, np.ndarray] = {
        "coefficient_window_start": np.datetime64(coefficient_window[0]),
        "coefficient_window_end": np.datetime64(coefficient_window[1]),
        "spatial_window_km": np.array(spatial_window_km),
        "spatial_remove_fraction": np.array(spatial_remove_fraction),
    }
    rows = []
    for segment in SEGMENTS:
        compare = load_compare_file(data_dir, segment)
        coefficient = fit_conversion_coefficient(compare, coefficient_window)
        coefficients[segment] = coefficient
        payload[f"seg{segment}_distance_m"] = compare["das_distance"]
        payload[f"seg{segment}_coefficient"] = coefficient
        for distance, value in zip(compare["das_distance"], coefficient):
            rows.append({"segment": segment, "distance_m": distance, "coefficient": value})
    np.savez_compressed(output_dir / "conversion_coefficients.npz", **payload)
    pd.DataFrame(rows).to_csv(output_dir / "conversion_coefficients.csv", index=False)
    return coefficients


def build_reconstruction_grid(
    data_dir: Path,
    stations_all0: Path,
    map_file: Path,
    output_file: Path,
    t_window_seconds: float = 4000.0,
    coefficient_window: tuple[pd.Timestamp, pd.Timestamp] = COEFFICIENT_WINDOW,
    spatial_window_km: float = SPATIAL_WINDOW_KM,
    spatial_center_step_km: float = SPATIAL_CENTER_STEP_KM,
    spatial_remove_fraction: float = SPATIAL_REMOVE_FRACTION,
    spatial_min_count: int = SPATIAL_MIN_COUNT,
) -> dict:
    """Convert, spatially median-filter, and map DAS data to reconstruction stations."""
    coefficients = save_coefficients(
        data_dir,
        output_file.parent,
        coefficient_window=coefficient_window,
        spatial_window_km=spatial_window_km,
        spatial_remove_fraction=spatial_remove_fraction,
    )
    map_data = np.load(map_file, allow_pickle=True)
    coordinates = []
    segment_ids = []
    channel_ids = []
    segment_data = {}
    input_intervals: tuple[float, float] | None = None
    for segment, metadata in SEGMENTS.items():
        compare = load_compare_file(data_dir, segment)
        intervals = (compare["synthetic_dt"], compare["observation_dt"])
        if input_intervals is None:
            input_intervals = intervals
        elif not np.allclose(input_intervals, intervals, rtol=0.0, atol=1e-12):
            raise ValueError("Sampling intervals differ among the segment inputs.")
        plot_path = data_dir / f"plot_data_seg{segment}.npz"
        with np.load(plot_path, allow_pickle=True) as plot:
            distance = np.asarray(plot["das_distance"], dtype=float)
            time = pd.to_datetime(plot["das_time"])
            raw_das = orient_distance_time(plot["das_img"], distance)
        calibrated_distance = compare["das_distance"]
        raw_das = select_distance_grid(raw_das, distance, calibrated_distance)
        distance = calibrated_distance
        converted = raw_das * coefficients[segment][:, None]
        filtered = apply_selected_spatial_median(
            converted,
            distance,
            spatial_window_km=spatial_window_km,
            spatial_center_step_km=spatial_center_step_km,
            spatial_remove_fraction=spatial_remove_fraction,
            spatial_min_count=spatial_min_count,
        )
        segment_data[segment] = {"distance": distance, "time": time, "rate": filtered}

        longitude = np.asarray(map_data[metadata["lon_key"]], dtype=float)
        latitude = np.asarray(map_data[metadata["lat_key"]], dtype=float)
        if longitude.size != distance.size:
            source = np.linspace(0.0, 1.0, longitude.size)
            target = np.linspace(0.0, 1.0, distance.size)
            longitude = np.interp(target, source, longitude)
            latitude = np.interp(target, source, latitude)
        coordinates.append(np.column_stack([longitude, latitude]))
        segment_ids.append(np.full(distance.size, segment, dtype=int))
        channel_ids.append(np.arange(distance.size, dtype=int))

    station_table = np.loadtxt(stations_all0)
    picked_indices = np.arange(
        0,
        min(STATION_GRID_STOP, station_table.shape[0]),
        STATION_DOWNSAMPLE,
        dtype=int,
    )
    station_lon = station_table[picked_indices, 0]
    station_lat = station_table[picked_indices, 1]
    tree = cKDTree(np.vstack(coordinates))
    neighbor_distance, flat_index = tree.query(
        np.column_stack([station_lon, station_lat]), k=NEIGHBOR_COUNT
    )
    weights = 1.0 / np.maximum(neighbor_distance, 1e-8) ** 2
    weights /= np.sum(weights, axis=1, keepdims=True)
    neighbor_segment = np.concatenate(segment_ids)[flat_index]
    neighbor_channel = np.concatenate(channel_ids)[flat_index]

    target_time = np.arange(0.0, t_window_seconds + 0.5 * OUTPUT_DT_SECONDS, OUTPUT_DT_SECONDS)
    target_abs_time = TIME_KAM_EQ + pd.to_timedelta(START_INDEX + target_time, unit="s")
    target_seconds = (target_abs_time - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
    rate = np.zeros((station_lon.size, target_time.size), dtype=np.float64)
    for segment in SEGMENTS:
        data = segment_data[segment]
        source_seconds = (data["time"] - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
        needed = np.argwhere(neighbor_segment == segment)
        for station_index, neighbor_index in needed:
            trace = data["rate"][neighbor_channel[station_index, neighbor_index]]
            valid = np.isfinite(trace)
            if np.count_nonzero(valid) >= 2:
                rate[station_index] += weights[station_index, neighbor_index] * np.interp(
                    target_seconds, source_seconds[valid], trace[valid], left=0.0, right=0.0
                )
    elevation = np.zeros_like(rate)
    elevation[:, 1:] = np.cumsum(
        0.5 * (rate[:, 1:] + rate[:, :-1]) * OUTPUT_DT_SECONDS, axis=1
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        time_seconds=target_time,
        absolute_time=target_abs_time.to_numpy(dtype="datetime64[ns]"),
        column_data=elevation,
        column_data_rate=rate,
        station_lon=station_lon,
        station_lat=station_lat,
        picked_indices=picked_indices,
        neighbor_distance_degree=neighbor_distance,
        neighbor_seg=neighbor_segment,
        neighbor_channel=neighbor_channel,
        neighbor_weight=weights,
        synthetic_dt=np.array(input_intervals[0]),
        observation_dt=np.array(input_intervals[1]),
        coefficient_window_start=np.datetime64(coefficient_window[0]),
        coefficient_window_end=np.datetime64(coefficient_window[1]),
        spatial_window_km=np.array(spatial_window_km),
        spatial_center_step_km=np.array(spatial_center_step_km),
        spatial_remove_fraction=np.array(spatial_remove_fraction),
        spatial_min_count=np.array(spatial_min_count),
    )
    return {"output_file": output_file, "station_count": station_lon.size, "sample_count": target_time.size}
