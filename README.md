# cpmgld

Langevin dynamics (LD) on a (perturbed) free-energy surface (FES) → chemical-shift ACFs → CPMG R_ex theory.

## Install
```bash
pip install .        # Python >= 3.11
```

## Usage
Each project has one config file (see `configs/example.py`).

```bash
python -m cpmgld fes       config.py   # plot the (perturbed) FES
python -m cpmgld run       config.py   # LD -> shifts -> ACFs (long step)
python -m cpmgld check     config.py   # checks if each LD run converged to its FES
python -m cpmgld prescreen config.py   # how many residues pass the F-test at different cutoffs (optional)
python -m cpmgld fit       config.py   # F-test, ACF fit, R_ex curves, global scaling (alpha, beta)
python -m cpmgld plot      config.py   # all figures from the saved fits
```
`./scripts/run.sh config.py` runs all steps in order. Existing trajectories and ACF files can be reused.

## Inputs (set in the config)
- FES and perturbed FES files 
- Per-bin mean chemical shifts per residue 
- Experimental CPMG data: R_ex, errors, fit, ν_CPMG 

## Output
`<out_dir>/<system>/<label>/`: `q_traj_<rep>.npy`, `ACF_<nucleus>_<rep>.npz`, `meta_<rep>.json`. 
`fit` saves the results and `plot` writes the figures.

## Layout
`sim/` LD, shifts, ACFs · `theory/` ACF fit, R_ex · `compare/` F-test, scaling, cross-validation · `plot/` figures


## Citation / License
<paper + DOI after release> · <license>
