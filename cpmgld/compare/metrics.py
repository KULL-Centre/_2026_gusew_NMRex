from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


def _dataset_names_or_default(result, datasets: Optional[Sequence[str]]) -> List[str]:
    return list(datasets) if datasets is not None else list(result.dataset_names)


def total_chi2(result, datasets: Optional[Sequence[str]] = None, n_alpha: int = 1) -> float:
    names = _dataset_names_or_default(result, datasets)
    n_residues = len(result.accepted_residue_names)

    chi2_sum = 0.0
    N_total = 0
    for name in names:
        theo = result.r_theo_scaled[name]
        exp = result.r_exp_accepted[name]
        err = result.r_exp_err_accepted[name]
        for i in range(n_residues):
            x = np.asarray(theo[i], dtype=float)
            y = np.asarray(exp[i], dtype=float)
            if len(x) != len(y):
                raise ValueError(
                    f"Dataset '{name}', residue {result.accepted_residue_names[i]}: "
                    f"theory has {len(x)} points, experiment has {len(y)}."
                )
            sigma = np.asarray(err[i], dtype=float)
            chi2_sum += float(np.sum(((x - y) / sigma) ** 2))
            N_total += len(y)

    m = n_alpha + len(names) * n_residues
    dof = N_total - m
    if dof <= 0:
        raise ValueError(
            f"Non-positive degrees of freedom (N={N_total}, m={m}); too few data "
            "points for the number of fitted parameters."
        )
    return chi2_sum / dof


def chi2_per_residue(
    result,
    datasets: Optional[Sequence[str]] = None,
    combine_datasets: bool = True,
) -> "List[float] | Dict[str, List[float]]":

    names = _dataset_names_or_default(result, datasets)
    n_residues = len(result.accepted_residue_names)

    def _residue_chi2(i: int, names_subset: Sequence[str]) -> float:
        ss, npts = 0.0, 0
        for name in names_subset:
            x = np.asarray(result.r_theo_scaled[name][i], dtype=float)
            y = np.asarray(result.r_exp_accepted[name][i], dtype=float)
            sigma = np.asarray(result.r_exp_err_accepted[name][i], dtype=float)
            if len(x) != len(y):
                raise ValueError(
                    f"Dataset '{name}', residue {result.accepted_residue_names[i]}: "
                    f"theory has {len(x)} points, experiment has {len(y)}."
                )
            ss += float(np.sum(((x - y) / sigma) ** 2))
            npts += len(y)
        return ss / npts

    if combine_datasets:
        return [_residue_chi2(i, names) for i in range(n_residues)]
    return {name: [_residue_chi2(i, [name]) for i in range(n_residues)] for name in names}


def extract_over_grid(
    all_results: Dict[Any, Dict[Any, Any]],
    extractor: Callable[[Any], Any],
) -> Dict[Any, Dict[Any, Any]]:
  
    return {
        g: {r: extractor(result) for r, result in reps.items()}
        for g, reps in all_results.items()
    }


def common_accepted_residues(all_results: Dict[Any, Dict[Any, Any]]) -> List[str]:
  
    all_names: List[List[str]] = [
        result.accepted_residue_names
        for reps in all_results.values()
        for result in reps.values()
    ]
    if not all_names:
        return []

    sets = [set(names) for names in all_names]
    common = set.intersection(*sets)
    union = set.union(*sets)

    if common != union:
        missing = sorted(union - common)
        warnings.warn(
            f"{len(missing)} residue(s) were accepted in only some gamma/replica "
            f"combinations and will be excluded from cross-gamma residue "
            f"comparisons: {missing}"
        )

    seen = set()
    ordered_unique = []
    for names in all_names:
        for name in names:
            if name not in seen:
                seen.add(name)
                ordered_unique.append(name)

    return [name for name in ordered_unique if name in common]


def aligned_per_residue_over_grid(
    all_results: Dict[Any, Dict[Any, Any]],
    residue_order: Sequence[str],
    extractor: Callable[[Any], Sequence[float]],
) -> Dict[Any, Dict[Any, np.ndarray]]:
    
    out: Dict[Any, Dict[Any, np.ndarray]] = {}
    for g, reps in all_results.items():
        out[g] = {}
        for r, result in reps.items():
            values = np.asarray(extractor(result), dtype=float)
            name_to_value = dict(zip(result.accepted_residue_names, values))
            out[g][r] = np.array(
                [name_to_value.get(name, np.nan) for name in residue_order]
            )
    return out


def mean_std_over_replicas(
    values_by_gamma_replica: Dict[Any, Dict[Any, Any]],
) -> "tuple[Dict[Any, Any], Dict[Any, Any]]":
    mean_by_gamma: Dict[Any, Any] = {}
    std_by_gamma: Dict[Any, Any] = {}
    for g, per_replica in values_by_gamma_replica.items():
        stacked = np.array(list(per_replica.values()), dtype=float)
        mean_by_gamma[g] = np.nanmean(stacked, axis=0)
        std_by_gamma[g] = np.nanstd(stacked, axis=0)
    return mean_by_gamma, std_by_gamma
