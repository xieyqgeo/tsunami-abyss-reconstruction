# Observation-Driven Tsunami Reconstruction

This repository contains the Python code for processing distributed acoustic
sensing observations and preparing inputs for observation-driven tsunami
reconstruction using PCOMCOT.

The corresponding processed data and PCOMCOT reconstruction input files are
archived at [Zenodo](https://doi.org/10.5281/zenodo.22082380).

## Workflow

1. `code/step1_preprocessing.ipynb`: DAS preprocessing for the CCN.N example.
2. `code/step2_conversion.ipynb`: DAS-to-water-elevation conversion and
   preparation of reconstruction inputs.
3. `code/step3_reconstruction.ipynb`: inspection of the cable input and
   post-processing of reconstruction results.

Create the Python environment with:

```bash
conda env create -f environment.yml
conda activate tsunami-abyss
```

After downloading the Zenodo data archives, extract them into the repository
root so that `code/` and `data/` are sibling directories.

The legacy third-party PCOMCOT F3.0 time-reversal branch used for the external
model calculation is not redistributed in this repository. The public
PCOMCOT 2.1 repository does not provide the required time-reversal branch.
