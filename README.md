# _2026_gusew_NMRex
# Modeling protein chemical exchange dynamics probed by NMR relaxation dispersion

This repository contains `cpmgld`, the Python package and the Jupyter notebooks that were used in the work **Modeling protein chemical exchange dynamics probed by NMR relaxation dispersion**. 

# cpmgld

`cpmgld` models NMR CPMG relaxation-dispersion profiles from a free-energy surface (FES) along a reaction coordinate and compares them with experiment.

The pipeline has five steps:

1. **Langevin dynamics (LD):** the dynamics on the (optionally perturbed) FES give a trajectory along the reaction coordinate.
2. **Chemical-shift trajectory:** each frame is mapped to a chemical shift with a lookup table of per-bin mean shifts for every residue.
3. **Autocorrelation functions (ACFs):** the chemical-shift fluctuations give an ACF for each residue and nucleus.
4. **ACF fit and R_ex:** the ACF is fitted with a sum of exponentials, and its amplitudes and correlation times give the theoretical R_ex as a function of the CPMG frequency.
5. **Scaling to experiment:** the theoretical curves are fitted to the experimental dispersion data with one global scaling factor α and an intercept β per residue and nucleus. Residues are selected with an F-test criterion, analyzing only residues with significant chemical exchange.

Optionally, the FES can be perturbed (e.g. with a linear slope γ) and the whole pipeline is run for every perturbation and replica. 

## Pipeline overview
<img width="1600" alt="Pipeline overview" src="https://github.com/user-attachments/assets/06f1ff2a-5da2-4d9d-bec4-5237116996f1" />

## Installation

Python 3.11+ is required. From the repository root:

```bash
conda env create -f env.yml
conda activate cpmgld
pip install .
```

Alternatively, use `pip install -e .` for an editable installation. The package depends on NumPy, SciPy, Matplotlib, joblib and Numba.

Use `python -m cpmgld --help` for the list of commands.


## Usage
Each run has one config file (see `scripts/example.py`).

```bash
python -m cpmgld fes       example.py   # plot the (perturbed) FES
python -m cpmgld run       example.py   # LD -> chemical shifts -> ACFs
python -m cpmgld check     example.py   # checks if each LD run converged to its FES
python -m cpmgld prescreen example.py   # how many residues pass the F-test at different cutoffs
python -m cpmgld fit       example.py   # F-test (at one cutoff, previously chosen), ACF fit, R_ex curves, global scaling (alpha, beta) with experiment
python -m cpmgld plot      example.py   # plots all figures from the saved fits
```
`./scripts/run.sh` runs all steps in order on scripts/example.py.

## Inputs (set in the config)
- FES and perturbed FES files 
- Per-bin mean chemical shifts per residue 
- Experimental CPMG data: R_ex, errors, fit, ν_CPMG

## Experimental data
The experimental CPMG relaxation-dispersion data of T4 lysozyme L99A used in the paper are from Bouvignies et al., Nature 477, 111–114 (2011), [doi:10.1038/nature10349](https://doi.org/10.1038/nature10349). They are included in `data/experimental/` in the format the code expects (the same format as the synthetic data in `tests/test_workflow.py`).

## Layout
- `cpmgld/sim/`: LD, chemical shifts, ACFs
- `cpmgld/theory/`: ACF fit, R_ex
- `cpmgld/compare/`: F-test, scaling, cross-validation
- `cpmgld/plot/`: figures
- `data`: experimental, fes, shifts and source data
- `notebooks`: jupyter notebooks to reproduce figures and SI
- `scripts/`: `run.sh` and `example.py`
- `tests/`: tests
