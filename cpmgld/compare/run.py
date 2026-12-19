"""Fit stage (python -m cpmgld fit config.py): scale the theoretical CPMG curves onto the experiment.

For every perturbation (e.g. gamma) and every replica:
    1. select the residues with significant exchange (F-test, cutoff = experiment.beta_value_cutoff),
    2. fit each dataset's ACFs with the ACF fit,
    3. compute the theoretical R_ex curves from the fitted exponentials,
    4. fit one global scaling factor alpha and one R2,intr (beta) per residue and dataset.

Everything is saved in one pickle (fit.pkl), so plotting never needs to refit.

"""



from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List

from ..config import Config
from ..registry import resolve
from ..sim import pipeline
from ..sim.fes import perturbation_label, perturbation_x
from . import scaling as cs
from .experiment import LoadedExperiment, load_experiment
from .prescreen import FTestScanResult, scan_f_test_alpha


@dataclass
class FitResults:
    results: Dict[float, Dict[int, "cs.ScalingPipelineResult"]]      
    labels: Dict[float, str]                                           
    dataset_names: List[str]
    cutoff: float
    system: str


def _system(cfg: Config):
    name = cfg.fit.system or cfg.systems[0].name
    for s in cfg.systems:
        if s.name == name:
            return s
    raise KeyError(f"fit.system {name!r} not found; systems: {[s.name for s in cfg.systems]}")


def _need_experiment(cfg: Config) -> LoadedExperiment:
    if cfg.experiment is None:
        raise ValueError("the config has no [experiment] section")
    return load_experiment(cfg.experiment)


def _selection_fn(cfg: Config):
    """None = the F-test (scaling.run_f_test_all); "rex" = the dispersion-size criterion of selection.py."""
    sel = cfg.experiment.selection
    if sel == "f_test":
        return None
    if sel == "rex":
        from functools import partial
        from .selection import run_rex_test_all
        return partial(run_rex_test_all, sigma_factor=cfg.experiment.rex_sigma, rex_min=cfg.experiment.rex_min)
    raise ValueError(f"experiment.selection must be 'f_test' or 'rex', not {sel!r}")


def run_rex_prescreen(cfg: Config):
    """Rows of selection.rex_table for the experiment in the config (no ACF, no fit)."""
    from .selection import rex_table
    return rex_table(_need_experiment(cfg), cfg.experiment.rex_sigma, cfg.experiment.rex_min)


def run_prescreen(cfg: Config) -> FTestScanResult:
    exp = _need_experiment(cfg)
    return scan_f_test_alpha(exp.v_cpmg, exp.residues, exp.R_exp, exp.R_exp_err, exp.R_exp_fit,
                             alphas=cfg.experiment.cutoff_scan, dataset_names=exp.dataset_names)



def run_fit(cfg: Config, verbose: bool = True) -> FitResults:
    exp = _need_experiment(cfg)
    system = _system(cfg)
    replicas = list(cfg.fit.replicas) or list(range(cfg.run.replicas))
    nuclei = {n.name for n in system.nuclei}
    missing_nuclei = [n for n in exp.dataset_names if n not in nuclei]
    if missing_nuclei:
        raise ValueError(f"experimental dataset(s) {missing_nuclei} have no nucleus of that name in system {system.name!r} "
                         f"(nuclei: {sorted(nuclei)})")

    points = []                                                       # (x, label, spec)
    for pi, spec in enumerate(system.perturbations):
        points.append((perturbation_x(spec, pi), perturbation_label(spec)))
    if len({x for x, _ in points}) != len(points):
        raise ValueError("two perturbations have the same x value; give each a distinct label (a number) or x")

    def acf_file(label, name, rep):
        return pipeline.acf_file(cfg, system, label, name, rep)

    absent = [acf_file(l, n, r) for _, l in points for n in exp.dataset_names for r in replicas
              if not os.path.exists(acf_file(l, n, r))]
    if absent:
        raise FileNotFoundError(f"{len(absent)} ACF file(s) missing, e.g. {absent[:3]}")

  

    selection_fn = _selection_fn(cfg)
    acf_fit_fn = resolve(cfg.fit.acf_fit)
    r1rho_fn = resolve(cfg.fit.r1rho_cpmg)
    results: Dict[float, Dict[int, Any]] = {}
    labels: Dict[float, str] = {}
    for x, label in sorted(points):
        labels[x] = label
        results[x] = {}
        for rep in replicas:
            acf_paths = {n: acf_file(label, n, rep) for n in exp.dataset_names}
            results[x][rep] = cs.run_scaling_pipeline(
                exp.v_cpmg, exp.residues, exp.R_exp, exp.R_exp_err, exp.R_exp_fit, acf_paths,
                alpha=cfg.experiment.beta_value_cutoff, dataset_names=exp.dataset_names,
                acf_fit_fn=acf_fit_fn, r1rho_cpmg_fn=r1rho_fn, r1rho_order=cfg.fit.r1rho_order,
                r1rho_kwargs=exp.r1rho_kwargs())
            if verbose:
                r = results[x][rep]
                print(f"[fit] {system.name}/{label} rep {rep}: {len(r.accepted_residue_names)} residues, alpha = {r.alpha_global:.4g}")
    return FitResults(results, labels, list(exp.dataset_names), cfg.experiment.beta_value_cutoff, system.name)


def save_fit(fit: FitResults, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(fit, fh)


def load_fit(path: str) -> FitResults:
    with open(path, "rb") as fh:
        return pickle.load(fh)