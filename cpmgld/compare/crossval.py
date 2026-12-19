"""Cross-validating alpha between nuclei. Some helper functions for crossvalidation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import scaling as cs
from .metrics import extract_over_grid, mean_std_over_replicas


def fit_individual_datasets(
    result,
    datasets: Optional[Sequence[str]] = None,
    p0_slope: float = 1.0,
) -> Dict[str, "cs.GlobalFitResult"]:
    """
    Re-fit each dataset (nucleus) on its own alpha and its own per-residue betas.
    Uses the raw theory curves the pipeline already computed, so no ACF
    loading, F-test or ACF re-fit is repeated. The residues are exactly the
    ones the pipeline accepted (must pass the F-test in every dataset), so
    every nucleus is fit, and later compared, on the same residues.
    """
    names = list(datasets) if datasets is not None else list(result.dataset_names)
    return {
        name: cs.global_fit_alpha_beta(
            [result.R_cpmg_theo[name]],
            [result.r_exp_accepted[name]],
            [result.r_exp_err_accepted[name]],
            p0_slope=p0_slope,
            dataset_names=[name],
        )
        for name in names
    }


def fit_individual_over_grid(
    all_results: Dict[Any, Dict[Any, Any]],
    datasets: Optional[Sequence[str]] = None,
    p0_slope: float = 1.0,
) -> Dict[Any, Dict[Any, Dict[str, "cs.GlobalFitResult"]]]:

    return {
        g: {r: fit_individual_datasets(res, datasets, p0_slope) for r, res in reps.items()}
        for g, reps in all_results.items()
    }


@dataclass
class FixedAlphaFit:
    alpha: float                         
    beta: np.ndarray                     
    r_theo_scaled: List[np.ndarray]      
    chi2_sum: float                      
    n_points: int
    chi2_res: np.ndarray = field(default_factory=lambda: np.array([]))        
    n_points_res: np.ndarray = field(default_factory=lambda: np.array([]))    


def refit_betas_fixed_alpha(theo: Sequence[Any], exp: Sequence[Any], err: Sequence[Any], alpha: float) -> FixedAlphaFit:
    
    betas, scaled, chi2, n = [], [], 0.0, 0
    chi2_res, n_res = [], []
    for x, y, s in zip(theo, exp, err):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        s = np.asarray(s, dtype=float)
        if not (len(x) == len(y) == len(s)):
            raise ValueError("theory, experiment and error must have the same length for every residue.")
        if np.any(~np.isfinite(s)) or np.any(s <= 0):
            raise ValueError("errors must be finite and > 0.")
        w = 1.0 / s ** 2
        b = float(np.sum(w * (y - alpha * x)) / np.sum(w))
        curve = alpha * x + b
        ss = float(np.sum(((y - curve) / s) ** 2))
        chi2 += ss
        n += len(y)
        betas.append(b)
        scaled.append(curve)
        chi2_res.append(ss)
        n_res.append(len(y))
    return FixedAlphaFit(
        alpha=float(alpha), beta=np.array(betas), r_theo_scaled=scaled, chi2_sum=chi2, n_points=n,
        chi2_res=np.array(chi2_res), n_points_res=np.array(n_res),
    )


@dataclass
class AlphaCrossValidation:
    alphas: Dict[str, float]                        
    fits: Dict[str, Dict[str, FixedAlphaFit]]       
    chi2: Dict[str, Dict[str, float]]               
    n_points: Dict[str, int]
    n_residues: int
    accepted_residue_names: List[str] = field(default_factory=list)   # order of every per-residue array

    def delta_vs_own(self, target: str, source: str) -> float:
        
        return self.chi2[target][source] - self.chi2[target][target]

    def chi2_per_residue(self, target: str, source: str) -> np.ndarray:
        
        f = self.fits[target][source]
        return f.chi2_res / f.n_points_res

    def dof(self, target: str, source: str) -> int:
        
        return self.n_points[target] - self.n_residues - (1 if source == target else 0)

    def reduced(self, target: str, source: str) -> float:
        d = self.dof(target, source)
        if d <= 0:
            raise ValueError(f"Non-positive degrees of freedom for target={target!r}, source={source!r}.")
        return self.chi2[target][source] / d


def cross_validate_alpha(
    result,
    individual_fits: Dict[str, "cs.GlobalFitResult"],
    datasets: Optional[Sequence[str]] = None,
    include_joint: bool = False,
) -> AlphaCrossValidation:
 
    names = list(datasets) if datasets is not None else list(result.dataset_names)
    alphas = {name: individual_fits[name].alpha_global for name in names}
    if include_joint:
        alphas["global"] = result.alpha_global

    fits: Dict[str, Dict[str, FixedAlphaFit]] = {}
    for target in names:
        fits[target] = {
            source: refit_betas_fixed_alpha(
                result.R_cpmg_theo[target], result.r_exp_accepted[target],
                result.r_exp_err_accepted[target], a,
            )
            for source, a in alphas.items()
        }

    return AlphaCrossValidation(
        alphas=alphas,
        fits=fits,
        chi2={t: {s: f.chi2_sum for s, f in fits[t].items()} for t in names},
        n_points={t: next(iter(fits[t].values())).n_points for t in names},
        n_residues=len(result.accepted_residue_names),
        accepted_residue_names=list(result.accepted_residue_names),
    )


def cross_validate_alpha_over_grid(
    all_results: Dict[Any, Dict[Any, Any]],
    individual_fits: Dict[Any, Dict[Any, Dict[str, "cs.GlobalFitResult"]]],
    datasets: Optional[Sequence[str]] = None,
    include_joint: bool = False,
) -> Dict[Any, Dict[Any, AlphaCrossValidation]]:
    
    return {
        g: {r: cross_validate_alpha(res, individual_fits[g][r], datasets, include_joint) for r, res in reps.items()}
        for g, reps in all_results.items()
    }


def alpha_comparison(
    all_results: Dict[Any, Dict[Any, Any]],
    individual_fits: Dict[Any, Dict[Any, Dict[str, Any]]],
    datasets: Optional[Sequence[str]] = None,
    include_joint: bool = False,
) -> "Dict[str, tuple]":
    
    any_result = next(iter(next(iter(all_results.values())).values()))
    names = list(datasets) if datasets is not None else list(any_result.dataset_names)

    series: Dict[str, tuple] = {}
    if include_joint:
        series["global"] = mean_std_over_replicas(extract_over_grid(all_results, lambda r: r.alpha_global))
    for name in names:
        series[name] = mean_std_over_replicas(
            extract_over_grid(individual_fits, lambda fits, n=name: fits[n].alpha_global)
        )
    return series
