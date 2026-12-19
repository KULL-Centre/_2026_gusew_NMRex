"""Load the experimental CPMG data in the form the scaling pipeline expects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np


@dataclass
class LoadedExperiment:
    residues: Any                      
    dataset_names: List[str]
    R_exp: List[Any]                    
    R_exp_err: List[Any]
    R_exp_fit: List[Any]
    v_cpmg: List[Any]
    nu_0: Dict[str, float]

    def r1rho_kwargs(self) -> Dict[str, dict]:
        return {name: {"nu_0": self.nu_0[name]} for name in self.dataset_names}


def load_experiment(exp_cfg) -> LoadedExperiment:
    """exp_cfg: the [experiment] section (config.Experiment)."""
    load = lambda path: np.load(path, allow_pickle=True)
    residues = load(exp_cfg.residues)
    names, R, E, F, V, nu = [], [], [], [], [], {}
    for d in exp_cfg.datasets:
        arrays = {"R_exp": load(d.R_exp), "R_exp_err": load(d.R_exp_err), "R_exp_fit": load(d.R_exp_fit), "v_cpmg": load(d.v_cpmg)}
        for key, arr in arrays.items():
            if len(arr) != len(residues):
                raise ValueError(f"dataset {d.name!r}: {key} has {len(arr)} entries but residues has {len(residues)}")
        names.append(d.name)
        R.append(arrays["R_exp"]); E.append(arrays["R_exp_err"]); F.append(arrays["R_exp_fit"]); V.append(arrays["v_cpmg"])
        nu[d.name] = float(d.nu_0)
    if len(set(names)) != len(names):
        raise ValueError(f"dataset names must be unique: {names}")
    return LoadedExperiment(residues, names, R, E, F, V, nu)
