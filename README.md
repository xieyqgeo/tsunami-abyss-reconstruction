# DAS Observation-Driven Tsunami Reconstruction

This package contains the Python/Jupyter workflow for the DAS recording data preprocessing, conversion from strain rate to water elevation rate, and the preparation of the input files for wavefield reconstruction using PCOMCOT.

The corresponding data and code archive is available from Zenodo at
[https://doi.org/10.5281/zenodo.22283980](https://doi.org/10.5281/zenodo.22283980).

## Contents and run order

1. `code/step1_preprocessing.ipynb` documents preprocessing of the CCN.N,
   SER.N, and SER.S 8-s DAS recordings and writes the six NPZ products used by
   Step 2. Raw DAS recordings are required only to rerun this step.
2. `code/step2_conversion.ipynb` calibrates DAS strain rate to
   water-elevation rate, applies cross-segment spatial median filtering,
   time integrates the station waveforms, and writes the reconstruction grid and
   `pcomcot_input/` package.
3. `code/step3_reconstruction.ipynb` checks the input package, plots the
   converted cable input, documents the external model run, and post-processes
   a completed external model run.

Create the documented environment with:

```bash
conda env create -f environment.yml
conda activate tsunami-abyss
```

## Step 1 raw data preprocessing

Raw DAS recordings are not included. To rerun Step 1, obtain the three
zero-phase-filtered, 8-s sampled source directories from the authors and set
`RAW_DAS_DIR` in `code/step1_preprocessing.ipynb` to their parent
directory. The expected subdirectory names are `CCN.N.fc20s_dt8s/`,
`SER.N.fc20s_dt8s/`, and `SER.S.fc20s_dt8s/`. Their original numeric file
names are read directly by the notebook. The selected source-workflow physical
sensitivity (`1.07e-7`) remains explicit in the segment configuration.

`data/step2_conversion/` contains the low-resolution processed inputs used by
Step 2:

- `plot_data_seg{1,2,3}.npz`: processed DAS strain-rate matrices and cable
  plotting coordinates;
- `synthetic_das_compare_seg{1,2,3}.npz`: matched synthetic
  water-elevation-rate and DAS strain-rate arrays;
- `map_tide_cable_plot2.npz`: cable longitude/latitude coordinates;
- `Stations_all0.ctl`: dense candidate reconstruction-station grid;
- `i_TimeReversal_template`: template for the final station weights;
- `synthetic_source/`: synthetic waveform and cable point coordinates.

The synthetic and DAS sampling intervals are 30 s and 8 s, respectively, and
are retained in the Step 1/Step 2 NPZ metadata.

## Step 2 conversion, integration and preparation for reconstruction

All processing parameters are defined together near the top of
`code/step2_conversion.ipynb`; they can be adjusted for sensitivity analyses.
After changing a Step 2 parameter, rerun Step 2 to regenerate the
reconstruction grid and `pcomcot_input/`.

The distributed configuration is:

- channel-wise calibration over 20:00--23:00 UTC on 2025-07-30;
- calibration from DAS strain rate to water-elevation rate before spatial
  processing, with no synthetic-dependent rescaling after the median;
- cross-segment geographic 2-D median enabled with an 8 km radius and 1 km
  cable-distance center spacing;
- all-zero channels and onshore channels excluded from the median candidates;
- onshore channel limits of 1.53 km for CCN.N, 4.63 km for SER.N, and 4.60 km
  for SER.S, measured from each segment's distance origin;
- shoreward extrapolation limited to 8 km from the first valid offshore
  sensor; `LAND_MASK_SHOREWARD_EXTRAPOLATION_KM` is a configurable notebook
  parameter;
- removal of the lowest-amplitude 40 percent of finite values at each time
  sample before the median; no whole-record SNR or RMS channel selection;
- 7200 s reconstruction input, station-wise constant-plus-linear detrending
  over 0 <= t < 7200 s, and a 0.01 m RMS station-weight threshold.

The 2-D median combines all three segments by their actual longitude and
latitude. In particular, SER.N and SER.S may contribute to each other near
their common cable landing. The land mask applies before finding geographic
neighbors: no onshore observation enters a median. The permitted shoreward
extension only fills the interval between the configured limit and the first
valid offshore sensor.

## Reconstruction handoff

Step 2 writes
`data/step3_reconstruction/obs_scaled_to_synthetic_reconstruction_grid.npz`.
Its primary arrays are `column_data` (station-wise demeaned and linearly
detrended water elevation, m), `column_data_rate` (m/s), `time_seconds`
(s after 2025-07-30 19:34:52 UTC), and station longitude/latitude.

`data/step3_reconstruction/pcomcot_input/` is the portable dynamic forcing
package:

- `Stations.ctl`: longitude, latitude, and source-station number for each
  reconstruction station;
- `i_TimeReversal`: final PCOMCOT control file, including RMS-derived 0/1
  station weights;
- `data_obs/Station####.dat`: one little-endian Fortran-unformatted float64
  water-elevation waveform per station;
- `station_coordinates.csv`, `station_rms_weights.csv`,
  `station_rms_weights.npz`, `observation_grid.npz`, and `metadata.json`:
  readable coordinates, weights, grid input, and provenance.

The waveform files are stored in reverse chronological order because the
external PCOMCOT F3.0 time-reversal branch reader reverses the water-height array internally; this
twice-reversed convention is retained as one coupled workflow. The terminal
7200 s sample is set to zero only in the solver waveform files. 

`data/step3_reconstruction/case_inputs/` contains the static files required
at the external PCOMCOT F3.0 time-reversal branch case root: `pcomcot.ctl`, `FaultParameters.ctl`,
`layer01.xyz`, `_bathymetry01.dat`, `_xcoordinate01.dat`, and
`_ycoordinate01.dat`. To run the model, copy `case_inputs/` to the
authorized external PCOMCOT F3.0 time-reversal branch case root and then copy the contents of
`pcomcot_input/` to that same root.

## PCOMCOT version and scope

The solver is a third-party PCOMCOT F3.0 time-reversal branch, supplied
privately by an author of An and Meng (2017). It is distinct from the public
PCOMCOT 2.1 repository and is not redistributed here without upstream
permission. Its required feature is simultaneous forcing at multiple spatial
locations with distinct time-dependent source waveforms. That capability is
the basis of this reconstruction and is described in An and Meng (2017) and
in the associated Methods.
