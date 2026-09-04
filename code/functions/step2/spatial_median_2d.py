"""Cross-segment geographic spatial median for the final reconstruction input."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


EARTH_RADIUS_KM = 6371.0088


def lonlat_to_xyz_km(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Convert longitude and latitude to Earth-centered Cartesian coordinates."""
    longitude_rad = np.deg2rad(np.asarray(longitude, dtype=float))
    latitude_rad = np.deg2rad(np.asarray(latitude, dtype=float))
    cos_latitude = np.cos(latitude_rad)
    return EARTH_RADIUS_KM * np.column_stack(
        [
            cos_latitude * np.cos(longitude_rad),
            cos_latitude * np.sin(longitude_rad),
            np.sin(latitude_rad),
        ]
    )


def cross_segment_spatial_median(
    segment_values: dict[int, np.ndarray],
    segment_distance_m: dict[int, np.ndarray],
    segment_longitude: dict[int, np.ndarray],
    segment_latitude: dict[int, np.ndarray],
    *,
    radius_km: float,
    center_step_km: float,
    min_count: int,
    remove_fraction: float,
    exclude_all_zero_channels: bool,
    all_zero_abs_threshold: float,
    shoreward_extrapolation_km: float,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, float | int]]]:
    """Median-filter the three cable segments together in geographic space.

    ``segment_values`` must already be converted from DAS strain rate to
    water-elevation rate. Onshore rows should be set to ``NaN`` before this
    function is called; consequently they cannot enter any geographic median.
    The result is returned on the original channel grid of each segment.
    """
    if radius_km <= 0 or center_step_km <= 0:
        raise ValueError("The geographic radius and center step must be positive.")
    if min_count < 1:
        raise ValueError("min_count must be at least one.")
    if not 0.0 <= remove_fraction < 1.0:
        raise ValueError("remove_fraction must be in [0, 1).")

    segments = tuple(sorted(segment_values))
    if not segments:
        return {}, {}

    time_count: int | None = None
    source_xyz_parts = []
    source_segment_parts = []
    source_channel_parts = []
    first_source_distance_km: dict[int, float] = {}

    for segment in segments:
        values = np.asarray(segment_values[segment], dtype=float)
        distance_m = np.asarray(segment_distance_m[segment], dtype=float)
        longitude = np.asarray(segment_longitude[segment], dtype=float)
        latitude = np.asarray(segment_latitude[segment], dtype=float)
        if values.ndim != 2 or values.shape[0] != distance_m.size:
            raise ValueError(f"seg{segment}: values and distance have incompatible shapes.")
        if longitude.size != distance_m.size or latitude.size != distance_m.size:
            raise ValueError(f"seg{segment}: coordinates and distance have incompatible shapes.")
        if time_count is None:
            time_count = values.shape[1]
        elif values.shape[1] != time_count:
            raise ValueError("All segments must share one time axis for the 2-D median.")

        all_zero = np.all(
            ~np.isfinite(values) | (np.abs(values) <= all_zero_abs_threshold), axis=1
        )
        source = np.isfinite(distance_m) & np.isfinite(longitude) & np.isfinite(latitude)
        if exclude_all_zero_channels:
            source &= ~all_zero
        source_index = np.flatnonzero(source)
        first_source_distance_km[segment] = (
            float(np.min(distance_m[source_index]) / 1000.0)
            if source_index.size
            else np.nan
        )
        source_xyz_parts.append(lonlat_to_xyz_km(longitude[source_index], latitude[source_index]))
        source_segment_parts.append(np.full(source_index.size, segment, dtype=int))
        source_channel_parts.append(source_index)

    source_xyz = np.vstack(source_xyz_parts)
    source_segment_id = np.concatenate(source_segment_parts)
    source_channel = np.concatenate(source_channel_parts)
    if source_xyz.shape[0] < min_count:
        return {
            segment: np.asarray(segment_values[segment], dtype=float).copy()
            for segment in segments
        }, {}
    source_tree = cKDTree(source_xyz)
    query_radius = 2.0 * EARTH_RADIUS_KM * np.sin(0.5 * radius_km / EARTH_RADIUS_KM)

    outputs: dict[int, np.ndarray] = {}
    diagnostics: dict[int, dict[str, float | int]] = {}
    for segment in segments:
        values = np.asarray(segment_values[segment], dtype=float)
        distance_km = np.asarray(segment_distance_m[segment], dtype=float) / 1000.0
        longitude = np.asarray(segment_longitude[segment], dtype=float)
        latitude = np.asarray(segment_latitude[segment], dtype=float)
        valid_distance = np.isfinite(distance_km)
        dmin = float(np.nanmin(distance_km[valid_distance]))
        dmax = float(np.nanmax(distance_km[valid_distance]))
        first_source_km = first_source_distance_km[segment]
        if not np.isfinite(first_source_km):
            outputs[segment] = np.full_like(values, np.nan, dtype=float)
            diagnostics[segment] = {
                "n_centers": 0,
                "neighbor_min": 0,
                "neighbor_max": 0,
                "first_source_distance_km": np.nan,
                "shoreward_extension_start_km": np.nan,
            }
            continue

        extension_km = max(0.0, float(shoreward_extrapolation_km))
        allowed_min_km = max(dmin, first_source_km - extension_km)
        centers = np.arange(allowed_min_km, dmax + 0.5 * center_step_km, center_step_km)
        if centers.size == 0 or centers[0] > allowed_min_km:
            centers = np.r_[allowed_min_km, centers]
        if centers[-1] < dmax:
            centers = np.r_[centers, dmax]

        order = np.argsort(distance_km[valid_distance])
        distance_sorted = distance_km[valid_distance][order]
        longitude_sorted = longitude[valid_distance][order]
        latitude_sorted = latitude[valid_distance][order]
        center_longitude = np.interp(centers, distance_sorted, longitude_sorted)
        center_latitude = np.interp(centers, distance_sorted, latitude_sorted)
        center_xyz = lonlat_to_xyz_km(center_longitude, center_latitude)

        center_values = np.full((centers.size, values.shape[1]), np.nan, dtype=float)
        neighbor_counts = np.zeros(centers.size, dtype=int)
        for center_index, neighbor_flat in enumerate(
            source_tree.query_ball_point(center_xyz, query_radius)
        ):
            if len(neighbor_flat) < min_count:
                continue
            neighbor_flat = np.asarray(neighbor_flat, dtype=int)
            pieces = []
            for input_segment in segments:
                selected = neighbor_flat[
                    source_segment_id[neighbor_flat] == input_segment
                ]
                if selected.size:
                    pieces.append(
                        np.asarray(segment_values[input_segment], dtype=float)[
                            source_channel[selected], :
                        ]
                    )
            if not pieces:
                continue
            sample = np.vstack(pieces)
            neighbor_counts[center_index] = sample.shape[0]
            center_values[center_index] = trimmed_median_by_time(sample, remove_fraction)

        filtered = values.copy()
        # Nothing landward of the explicitly permitted extension may be filled.
        filtered[valid_distance & (distance_km < allowed_min_km), :] = np.nan
        midpoints = 0.5 * (centers[:-1] + centers[1:])
        interior = valid_distance & (distance_km >= allowed_min_km) & (distance_km <= dmax)
        for center_index in range(centers.size):
            left = -np.inf if center_index == 0 else midpoints[center_index - 1]
            right = np.inf if center_index == centers.size - 1 else midpoints[center_index]
            target = interior & (distance_km >= left) & (distance_km < right)
            target_index = np.flatnonzero(target)
            valid_time = np.flatnonzero(np.isfinite(center_values[center_index]))
            if target_index.size and valid_time.size:
                filtered[np.ix_(target_index, valid_time)] = center_values[
                    center_index, valid_time
                ][None, :]

        outputs[segment] = filtered
        positive_counts = neighbor_counts[neighbor_counts > 0]
        diagnostics[segment] = {
            "n_centers": int(centers.size),
            "neighbor_min": int(np.min(positive_counts)) if positive_counts.size else 0,
            "neighbor_max": int(np.max(positive_counts)) if positive_counts.size else 0,
            "first_source_distance_km": first_source_km,
            "shoreward_extension_start_km": allowed_min_km,
        }

    return outputs, diagnostics


def trimmed_median_by_time(samples: np.ndarray, remove_fraction: float) -> np.ndarray:
    """Median of each time sample after dropping small-amplitude values."""
    result = np.full(samples.shape[1], np.nan, dtype=float)
    for time_index in range(samples.shape[1]):
        values = samples[:, time_index]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        remove_count = int(np.floor(values.size * remove_fraction))
        order = np.argsort(np.abs(values))
        result[time_index] = np.median(values[order[remove_count:]])
    return result
