"""
cpmg_scaling.py

Generalized pipeline for scaling theoretical CPMG/R1rho relaxation-dispersion
curves onto an arbitrary number of experimental datasets (nuclei), to
extract:

    - one global scaling slope ("alpha")   shared by all datasets/residues
    - one intercept ("beta", - R2 intrinsic) per residue and per dataset

Each dataset (nucleus) has its own theoretical ACF model (own tauaxis, own
ACF_all, own fitted ACF_fit parameters, and can use its own
nu_0/kwargs in R1_rho_cpmg) 

What ties datasets together is:

    - the residue-wise filtering / combined F-test (a residue is kept only
      if it has usable data, and shows significant exchange, in every
      dataset), and
    - the final global fit, which shares one alpha across every dataset and
      residue while letting beta vary per (nuclei, residue).


Pipeline stages
----------------
1. filter_datasets               residue-wise filtering: every dataset must
                                 have its own usable ACF and experimental
                                 data for a residue before it is kept.
2. run_f_test_all                per-residue F-test (exchange vs. no-exchange
                                 model), combined across all datasets, to
                                 keep only residues with significant exchange
                                 everywhere.
3. global_fit_alpha_beta         simultaneous fit of
                                 R_exp = alpha_global * R_theo + beta[dataset, residue].
                                 
4. run_scaling_pipeline          glues 1-3 together: loads a per-dataset ACF,
                                 fits a per-dataset ACF model, generates
                                 per-dataset theoretical CPMG curves (each
                                 dataset can have its own v_cpmg axis and its
                                 own nu_0), then runs the global fit.
5. run_scaling_pipeline_all_gammas
                                 function that repeats step 4 over
                                 a grid of (gamma, replica) values and
                                 returns a single nested dict of results
                                 instead of a dozen parallel dictionaries. (used for perturbations, convenience function )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import f as f_dist

from cpmgld.theory.acf_fit import ACF_fit
from cpmgld.theory.rex import R1_rho_cpmg


# ======================================================================
# Small shared helpers
# ======================================================================

def _default_dataset_names(n_datasets: int) -> List[str]:
    return [f"dataset_{d}" for d in range(n_datasets)]


def _check_same_length(name_lengths: Dict[str, int]) -> None:
    """Raise a clear error if not all lengths in the dict match."""
    lengths = set(name_lengths.values())
    if len(lengths) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in name_lengths.items())
        raise ValueError(f"Mismatched lengths: {detail}")


def _broadcast_per_dataset(value: Any, dataset_names: Sequence[str], param_name: str) -> Dict[str, Any]:
    """
    Normalize a parameter that may be given once (shared across every
    dataset), as a dict keyed by dataset name, or as a list in
    dataset_names order, into a dict keyed by dataset name.

    - None            -> {name: None for every name}
    - dict             -> must contain every name in dataset_names
    - list/tuple       -> must have exactly len(dataset_names) entries
    - anything else    -> broadcast the same value to every dataset
    """
    if value is None:
        return {name: None for name in dataset_names}
    if isinstance(value, dict):
        missing = [n for n in dataset_names if n not in value]
        if missing:
            raise ValueError(f"{param_name} is missing entries for datasets: {missing}")
        return {n: value[n] for n in dataset_names}
    if isinstance(value, (list, tuple)):
        if len(value) != len(dataset_names):
            raise ValueError(
                f"{param_name} list has {len(value)} entries but there are "
                f"{len(dataset_names)} datasets."
            )
        return dict(zip(dataset_names, value))
    
    return {name: value for name in dataset_names}


# ======================================================================
# 1. Residue-wise filtering across N datasets 
# ======================================================================

@dataclass
class FilteredDatasets:
    R_exp: List[List[Any]]
    R_exp_err: List[List[Any]]
    R_exp_fit: List[List[Any]]
    ACF_data: List[List[Any]]   
    v_cpmg: List[List[Any]]
    valid_indices: List[int]
    dataset_names: List[str]


def filter_datasets(
    R_exp_datasets: Sequence[Sequence[Any]],
    R_exp_err_datasets: Sequence[Sequence[Any]],
    R_exp_fit_datasets: Sequence[Sequence[Any]],
    ACF_data_datasets: Sequence[Sequence[Any]],
    v_cpmg_datasets: Sequence[Sequence[Any]],
    dataset_names: Optional[Sequence[str]] = None,
) -> FilteredDatasets:
    """
    Keep only residues that have usable, consistently-shaped data in EVERY
    dataset: a valid ACF entry AND matching-length experiment/error/fit/
    frequency arrays. Works for any number of datasets, each with its own
    ACF array.
    """
    n_datasets = len(R_exp_datasets)
    if n_datasets == 0:
        raise ValueError("No experimental datasets were provided.")

    dataset_names = list(dataset_names) if dataset_names else _default_dataset_names(n_datasets)
    if len(dataset_names) != n_datasets:
        raise ValueError("dataset_names must have one entry per dataset.")

    _check_same_length({
        "R_exp_err_datasets": len(R_exp_err_datasets),
        "R_exp_fit_datasets": len(R_exp_fit_datasets),
        "v_cpmg_datasets": len(v_cpmg_datasets),
        "ACF_data_datasets": len(ACF_data_datasets),
        "R_exp_datasets": n_datasets,
    })

    n_residues = len(ACF_data_datasets[0])

    per_dataset = {
        "R_exp": R_exp_datasets,
        "R_exp_err": R_exp_err_datasets,
        "R_exp_fit": R_exp_fit_datasets,
        "v_cpmg": v_cpmg_datasets,
        "ACF_data": ACF_data_datasets,
    }
    for field_name, data in per_dataset.items():
        for d, dataset in enumerate(data):
            if len(dataset) != n_residues:
                raise ValueError(
                    f"Dataset '{dataset_names[d]}': {field_name} has "
                    f"{len(dataset)} residues, expected {n_residues}."
                )

    valid_indices: List[int] = []

    for i in range(n_residues):
        valid = True
        for d in range(n_datasets):
            acf = ACF_data_datasets[d][i]
            exp = R_exp_datasets[d][i]
            err = R_exp_err_datasets[d][i]
            fit = R_exp_fit_datasets[d][i]
            nu = v_cpmg_datasets[d][i]

            if any(v is None for v in (acf, exp, err, fit, nu)):
                valid = False
                break

            exp_arr = np.asarray(exp).reshape(-1)
            fit_arr = np.asarray(fit).reshape(-1)
            nu_arr = np.asarray(nu).reshape(-1)
            err_arr = np.asarray(err)
            n_err = len(exp_arr) if err_arr.ndim == 0 else len(err_arr.reshape(-1))

            if not (len(exp_arr) == len(fit_arr) == len(nu_arr) == n_err):
                valid = False
                break

        if valid:
            valid_indices.append(i)

    def _gather(datasets: Sequence[Sequence[Any]]) -> List[List[Any]]:
        return [[datasets[d][i] for i in valid_indices] for d in range(n_datasets)]

    return FilteredDatasets(
        R_exp=_gather(R_exp_datasets),
        R_exp_err=_gather(R_exp_err_datasets),
        R_exp_fit=_gather(R_exp_fit_datasets),
        ACF_data=_gather(ACF_data_datasets),
        v_cpmg=_gather(v_cpmg_datasets),
        valid_indices=valid_indices,
        dataset_names=dataset_names,
    )


# ======================================================================
# 2. Per-residue F-test, combined across N datasets
# ======================================================================

@dataclass
class DatasetFTestResult:
    dataset_index: int
    dataset_name: str
    p_value: float
    F_value: float
    v_cpmg: np.ndarray
    R_exp: np.ndarray
    R_exp_err: np.ndarray
    R_theo_fit: np.ndarray
    ACF_data: np.ndarray  
    SSR_null: float
    SSR_ex: float
    N: int
    df_num: int
    df_den: int
    passes: bool


@dataclass
class ResidueFTestResult:
    index: int
    residue: Any
    datasets: List[DatasetFTestResult]
    p_values: List[float]
    F_values: List[float]
    passes_all: bool

    def acf_data_by_dataset(self) -> Dict[str, np.ndarray]:
        return {d.dataset_name: d.ACF_data for d in self.datasets}


def _weighted_constant_fit(y: np.ndarray, err: np.ndarray) -> float:
    """Closed-form weighted least squares fit of a constant (R2inf).
    Equivalent to curve_fit(lambda nu, R2inf: R2inf, ..., sigma=err)
    """
    w = 1.0 / err ** 2
    return float(np.sum(y * w) / np.sum(w))


def run_f_test_all(
    v_cpmg_datasets: Sequence[Sequence[Any]],
    R_exp_datasets: Sequence[Sequence[Any]],
    R_exp_err_datasets: Sequence[Sequence[Any]],
    R_exp_fit_datasets: Sequence[Sequence[Any]],
    ACF_data_datasets: Sequence[Sequence[Any]],
    residues: Sequence[Any],
    alpha: float,
    dataset_names: Optional[Sequence[str]] = None,
) -> "tuple[Dict[str, ResidueFTestResult], Dict[str, ResidueFTestResult]]":
    """
    Run an independent F-test (exchange model vs. constant/no-exchange
    model) for every residue in every dataset. A residue is accepted only
    if it passes in all datasets. Works for any number of datasets, each
    carrying its own theoretical ACF data. Th ACF is not part of the F-test statistic itself, it's only carried
    through so it can be used later to fit the dataset's own ACF model.
    """
    n_datasets = len(R_exp_datasets)
    if n_datasets == 0:
        raise ValueError("No experimental datasets were provided.")

    dataset_names = list(dataset_names) if dataset_names else _default_dataset_names(n_datasets)
    if len(dataset_names) != n_datasets:
        raise ValueError("dataset_names must have one entry per dataset.")

    _check_same_length({
        "v_cpmg_datasets": len(v_cpmg_datasets),
        "R_exp_err_datasets": len(R_exp_err_datasets),
        "R_exp_fit_datasets": len(R_exp_fit_datasets),
        "ACF_data_datasets": len(ACF_data_datasets),
        "R_exp_datasets": n_datasets,
    })

    n_residues = len(R_exp_datasets[0])
    for d in range(n_datasets):
        if len(ACF_data_datasets[d]) != n_residues:
            raise ValueError(f"Dataset '{dataset_names[d]}': ACF_data does not match the number of residues.")
    if len(residues) != n_residues:
        raise ValueError("residues does not match the number of residues.")

    accepted: Dict[str, ResidueFTestResult] = {}
    rejected: Dict[str, ResidueFTestResult] = {}

    p_ex = 3    # parameters in the exchange model
    p_null = 1  # parameters in the null (constant) model

    for i in range(n_residues):
        dataset_results: List[DatasetFTestResult] = []
        passes_all = True

        for d in range(n_datasets):
            nu = np.asarray(v_cpmg_datasets[d][i], dtype=float).reshape(-1)
            R_exp = np.asarray(R_exp_datasets[d][i], dtype=float).reshape(-1)
            R_fit = np.asarray(R_exp_fit_datasets[d][i], dtype=float).reshape(-1)

            R_err = np.asarray(R_exp_err_datasets[d][i], dtype=float)
            R_err = np.full(R_exp.shape, float(R_err)) if R_err.ndim == 0 else R_err.reshape(-1)

            if not (len(nu) == len(R_exp) == len(R_err) == len(R_fit)):
                raise ValueError(
                    f"Dataset '{dataset_names[d]}', residue {i}: frequency, "
                    "experiment, error, and fit arrays must have the same length."
                )
            if len(nu) == 0:
                raise ValueError(f"Dataset '{dataset_names[d]}', residue {i}: no CPMG points.")
            if np.any(~np.isfinite(R_err)) or np.any(R_err <= 0):
                raise ValueError(
                    f"Dataset '{dataset_names[d]}', residue {i}: errors must be finite and > 0."
                )

            R2inf_fit = _weighted_constant_fit(R_exp, R_err)
            SSR_null = float(np.sum(((R_exp - R2inf_fit) / R_err) ** 2))
            SSR_ex = float(np.sum(((R_exp - R_fit) / R_err) ** 2))

            N = len(R_exp)
            df_num = p_ex - p_null
            df_den = N - p_ex

            if df_num <= 0 or df_den <= 0 or SSR_ex <= 0:
                F_value, p_value, passes = np.nan, np.nan, False
            else:
                F_value = ((SSR_null - SSR_ex) / df_num) / (SSR_ex / df_den)
                p_value = f_dist.sf(F_value, df_num, df_den) if F_value > 0 else 1.0
                passes = p_value < alpha

            passes_all &= passes

            dataset_results.append(DatasetFTestResult(
                dataset_index=d,
                dataset_name=dataset_names[d],
                p_value=p_value,
                F_value=F_value,
                v_cpmg=nu,
                R_exp=R_exp,
                R_exp_err=R_err,
                R_theo_fit=R_fit,
                ACF_data=np.asarray(ACF_data_datasets[d][i], dtype=float),
                SSR_null=SSR_null,
                SSR_ex=SSR_ex,
                N=N,
                df_num=df_num,
                df_den=df_den,
                passes=passes,
            ))

        result = ResidueFTestResult(
            index=i,
            residue=residues[i],
            datasets=dataset_results,
            p_values=[r.p_value for r in dataset_results],
            F_values=[r.F_value for r in dataset_results],
            passes_all=passes_all,
        )

        (accepted if passes_all else rejected)[str(residues[i])] = result

    return accepted, rejected


# ======================================================================
# 3. Global fit: one alpha, N x n_residues betas
# ======================================================================

@dataclass
class GlobalFitResult:
    alpha_global: float
    beta: Dict[str, np.ndarray]                 
    r_theo_scaled: Dict[str, List[np.ndarray]]  
    valid_indices: List[int]
    pcov: np.ndarray
    dataset_names: List[str]


def global_fit_alpha_beta(
    r_theo_datasets: Sequence[Sequence[Any]],
    r_exp_datasets: Sequence[Sequence[Any]],
    r_exp_err_datasets: Optional[Sequence[Sequence[Any]]] = None,
    exclude_indices: Optional[Sequence[int]] = None,
    p0_slope: float = 1.0,
    dataset_names: Optional[Sequence[str]] = None,
) -> GlobalFitResult:
    """
    Global fit across an arbitrary number of datasets (nuclei):

        R_exp[d][i] = alpha_global * R_theo[d][i] + beta[d][i]

    - ONE alpha_global, shared by every dataset and every residue.
    - ONE beta per (dataset, residue) pair -- i.e. a residue-specific
      "R2 intrinsic" allowed to differ between datasets.

    Datasets, and residues within a dataset, may have different numbers of
    CPMG points (based on the exp data). r_theo_datasets[d][i] is that dataset's OWN theoretical
    curve for residue i (e.g. already computed with that nucleus's own ACF
    fit and its own nu_0) -- this function only does the linear scaling.
    Works the same with only one nuclei or multiple. 
    """
    exclude_indices = set(exclude_indices or [])
    n_datasets = len(r_exp_datasets)

    if n_datasets == 0:
        raise ValueError("At least one experimental dataset is required.")
    if len(r_theo_datasets) != n_datasets:
        raise ValueError("r_theo_datasets and r_exp_datasets must have the same number of datasets.")
    if r_exp_err_datasets is not None and len(r_exp_err_datasets) != n_datasets:
        raise ValueError("r_exp_err_datasets must have one entry per dataset.")

    dataset_names = list(dataset_names) if dataset_names else _default_dataset_names(n_datasets)
    if len(dataset_names) != n_datasets:
        raise ValueError("dataset_names must have one entry per dataset.")

    n_residues = len(r_exp_datasets[0])
    for d in range(n_datasets):
        if len(r_exp_datasets[d]) != n_residues:
            raise ValueError(f"Dataset '{dataset_names[d]}': experimental data has the wrong number of residues.")
        if len(r_theo_datasets[d]) != n_residues:
            raise ValueError(f"Dataset '{dataset_names[d]}': theoretical data has the wrong number of residues.")
        if r_exp_err_datasets is not None and len(r_exp_err_datasets[d]) != n_residues:
            raise ValueError(f"Dataset '{dataset_names[d]}': error data has the wrong number of residues.")

    valid_indices = [i for i in range(n_residues) if i not in exclude_indices]
    if not valid_indices:
        raise ValueError("No residues available for global fitting.")
    index_map = {old: new for new, old in enumerate(valid_indices)}
    n_valid = len(valid_indices)

    # --- collect all points into flat arrays, tagged by dataset/residue ---
    all_x, all_y, all_sigma = [], [], []
    dataset_ids, residue_ids = [], []

    for d in range(n_datasets):
        for i in valid_indices:
            x = np.asarray(r_theo_datasets[d][i], dtype=float)
            y = np.asarray(r_exp_datasets[d][i], dtype=float)
            if len(x) != len(y):
                raise ValueError(
                    f"Dataset '{dataset_names[d]}', residue {i}: theory has {len(x)} "
                    f"points but experiment has {len(y)}."
                )
            if len(x) == 0:
                raise ValueError(f"Dataset '{dataset_names[d]}', residue {i}: no data points.")

            all_x.append(x)
            all_y.append(y)
            dataset_ids.append(np.full(len(y), d, dtype=np.int64))
            residue_ids.append(np.full(len(y), index_map[i], dtype=np.int64))

            if r_exp_err_datasets is not None:
                sigma = np.asarray(r_exp_err_datasets[d][i], dtype=float)
                if len(sigma) != len(y):
                    raise ValueError(f"Dataset '{dataset_names[d]}', residue {i}: error length does not match.")
                if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
                    raise ValueError(f"Dataset '{dataset_names[d]}', residue {i}: errors must be finite and > 0.")
                all_sigma.append(sigma)

    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)
    dataset_ids = np.concatenate(dataset_ids)
    residue_ids = np.concatenate(residue_ids)
    all_sigma = np.concatenate(all_sigma) if r_exp_err_datasets is not None else None

    def fit_func(X, *params):
        x, d_ids, r_ids = X
        d_ids = np.asarray(d_ids, dtype=np.int64)
        r_ids = np.asarray(r_ids, dtype=np.int64)
        a_global = params[0]
        # params[1:] packs beta as (n_datasets, n_valid) row-major
        betas = np.asarray(params[1:], dtype=float).reshape(n_datasets, n_valid)
        beta = betas[d_ids, r_ids]
        return a_global * x + beta

    p0 = [p0_slope] + [0.0] * (n_datasets * n_valid)

    fit_kwargs = dict(p0=p0)
    if all_sigma is not None:
        fit_kwargs.update(sigma=all_sigma, absolute_sigma=True)

    popt, pcov = curve_fit(fit_func, (all_x, dataset_ids, residue_ids), all_y, **fit_kwargs)

    a_global = float(popt[0])
    betas = np.asarray(popt[1:], dtype=float).reshape(n_datasets, n_valid)

    beta_by_name = {dataset_names[d]: betas[d] for d in range(n_datasets)}

    r_theo_scaled: Dict[str, List[np.ndarray]] = {}
    for d in range(n_datasets):
        scaled = []
        for i in valid_indices:
            r_theo = np.asarray(r_theo_datasets[d][i], dtype=float)
            scaled.append(a_global * r_theo + betas[d, index_map[i]])
        r_theo_scaled[dataset_names[d]] = scaled

    return GlobalFitResult(
        alpha_global=a_global,
        beta=beta_by_name,
        r_theo_scaled=r_theo_scaled,
        valid_indices=valid_indices,
        pcov=pcov,
        dataset_names=dataset_names,
    )


# ======================================================================
# 4. Full pipeline for one (gamma, replica) -- N datasets, each with its
#    own ACF model
# ======================================================================

@dataclass
class ScalingPipelineResult:
    r_theo_scaled: Dict[str, List[np.ndarray]]
    r_exp_accepted: Dict[str, List[np.ndarray]]
    r_exp_err_accepted: Dict[str, List[np.ndarray]]
    r_exp_fit_accepted: Dict[str, List[np.ndarray]]
    accepted_residue_names: List[str]
    alpha_global: float
    beta_per_residue: Dict[str, np.ndarray]
    ACF_all_fit: Dict[str, np.ndarray]     # per dataset
    ACF_accepted: Dict[str, np.ndarray]    # per dataset
    R_cpmg_theo: Dict[str, List[np.ndarray]]
    pars_fit: Dict[str, np.ndarray]        # per dataset
    pcov: np.ndarray
    significant_accepted: Dict[str, ResidueFTestResult]
    significant_rejected: Dict[str, ResidueFTestResult]
    valid_residue_indices: List[int]
    dataset_names: List[str]


def run_scaling_pipeline(
    v_cpmg_datasets: Sequence[Sequence[Any]],
    residues: Sequence[Any],
    R_exp_datasets: Sequence[Sequence[Any]],
    R_exp_err_datasets: Sequence[Sequence[Any]],
    R_exp_fit_datasets: Sequence[Sequence[Any]],
    ACF_paths: Union[str, Sequence[str], Dict[str, str]],
    alpha: float,
    dataset_names: Optional[Sequence[str]] = None,
    acf_fit_fn=None,
    r1rho_cpmg_fn=None,
    r1rho_order: int = 4,
    r1rho_kwargs: Optional[Union[dict, Sequence[dict], Dict[str, dict]]] = None,
    selection_fn=None,
) -> ScalingPipelineResult:
    """
    Complete CPMG/R1rho scaling pipeline for an arbitrary number of
    experimental datasets (nuclei).

    Steps: load each dataset's own ACF -> residue-wise filter (needs usable
    data/ACF in every dataset) -> combined F-test -> fit each dataset's own
    shared ACF model on the accepted residues -> generate each dataset's own
    theoretical CPMG curves (its own v_cpmg axis, its own nu_0 if given via
    r1rho_kwargs) -> global fit of one alpha and (dataset x residue) betas, intrinsic R_2.

    Parameters
    ----------
    ACF_paths
        Either one path, a dict {dataset_name: path}, or a list of paths in
        dataset_names order. Each path is loaded independently and fit
        independently.
    r1rho_kwargs
        Extra keyword arguments passed to `r1rho_cpmg_fn` for each dataset
        (e.g. {"CA": {"nu_0": 150.9}, "Cp": {"nu_0": 150.9}, "N": {"nu_0": 60.8}} etc.).
        Same broadcasting rules as ACF_paths. None/omitted -> no extra kwargs
        (r1rho_cpmg_fn's own defaults apply).
    acf_fit_fn : callable(tauaxis, ACF_accepted) -> (ACF_all_fit, pars_fit)
        Defaults to `ACF_fit`.
    r1rho_cpmg_fn : callable(pars, order, taucpmg=..., **kwargs) -> array
        Defaults to `R1_rho_cpmg` if not given.
    """
    if acf_fit_fn is None:
        acf_fit_fn = ACF_fit
    if r1rho_cpmg_fn is None:
        r1rho_cpmg_fn = R1_rho_cpmg

    n_datasets = len(R_exp_datasets)
    dataset_names = list(dataset_names) if dataset_names else _default_dataset_names(n_datasets)

    # 1. Load each dataset's ACF ---------------------------------------
    acf_path_by_name = _broadcast_per_dataset(ACF_paths, dataset_names, "ACF_paths")
    r1rho_kwargs_by_name = _broadcast_per_dataset(r1rho_kwargs, dataset_names, "r1rho_kwargs")
    r1rho_kwargs_by_name = {name: (kw or {}) for name, kw in r1rho_kwargs_by_name.items()}

    tauaxis_by_name: Dict[str, np.ndarray] = {}
    ACF_all_by_name: Dict[str, np.ndarray] = {}
    for name in dataset_names:
        acf_file = np.load(acf_path_by_name[name])
        tauaxis_by_name[name] = acf_file["tauaxis"]
        ACF_all_by_name[name] = acf_file["ACF_all"]

    ACF_data_datasets = [ACF_all_by_name[name] for name in dataset_names]

    # 2. Residue-wise filter
    filtered = filter_datasets(
        R_exp_datasets, R_exp_err_datasets, R_exp_fit_datasets, ACF_data_datasets, v_cpmg_datasets,
        dataset_names=dataset_names,
    )
    residues_valid = [residues[i] for i in filtered.valid_indices]

    # 3. Combined F-test ------------------------------------------------------
    significant_accepted, significant_rejected = (selection_fn or run_f_test_all)(
        filtered.v_cpmg, filtered.R_exp, filtered.R_exp_err, filtered.R_exp_fit,
        filtered.ACF_data, residues_valid, alpha=alpha, dataset_names=dataset_names,
    )

    accepted_residue_names = list(significant_accepted.keys())
    if not accepted_residue_names:
        raise ValueError("No residues passed the F-test.")

    n_accepted = len(accepted_residue_names)

    # 4. Fit each dataset's own ACF model on the accepted residues ---------
    ACF_all_fit_by_name: Dict[str, np.ndarray] = {}
    pars_fit_by_name: Dict[str, np.ndarray] = {}
    ACF_accepted_by_name: Dict[str, np.ndarray] = {}

    for d, name in enumerate(dataset_names):
        ACF_accepted_d = np.vstack([
            significant_accepted[res_name].datasets[d].ACF_data
            for res_name in accepted_residue_names
        ])
        ACF_all_fit_d, pars_fit_d = acf_fit_fn(tauaxis_by_name[name], ACF_accepted_d)
        ACF_accepted_by_name[name] = ACF_accepted_d
        ACF_all_fit_by_name[name] = ACF_all_fit_d
        pars_fit_by_name[name] = pars_fit_d

    # 5. Generate theoretical CPMG curves
    R_cpmg_theo: Dict[str, List[np.ndarray]] = {name: [] for name in dataset_names}

    residue_to_filtered_index = {str(r): idx for idx, r in enumerate(residues_valid)}
    accepted_indices = [residue_to_filtered_index[name] for name in accepted_residue_names]

    for d, name in enumerate(dataset_names):
        pars_fit_d = pars_fit_by_name[name]
        kwargs_d = r1rho_kwargs_by_name[name]
        for j in range(n_accepted):
            residue_index = accepted_indices[j]
            v = np.asarray(filtered.v_cpmg[d][residue_index], dtype=float)
            if len(v) == 0:
                raise ValueError(f"Dataset '{name}', residue {accepted_residue_names[j]}: v_cpmg has zero points.")

            R_theo = np.asarray(
                r1rho_cpmg_fn(pars_fit_d[j:j + 1], r1rho_order, taucpmg=1.0 / (4*v), **kwargs_d),
                dtype=float,
            )

            if R_theo.ndim != 2 or R_theo.shape[0] != 1:
                raise ValueError(
                    f"Dataset '{name}', residue {accepted_residue_names[j]}: expected shape "
                    f"(1, n_points) from r1rho_cpmg_fn, got {R_theo.shape}."
                )
            R_theo = R_theo[0]

            if len(v) != len(R_theo):
                raise ValueError(
                    f"Dataset '{name}', residue {accepted_residue_names[j]}: v_cpmg has {len(v)} "
                    f"points but theoretical curve has {len(R_theo)}."
                )
            R_cpmg_theo[name].append(R_theo)

    # 6. Pull out the accepted experimental data, per dataset --------------
    r_exp_accepted: Dict[str, List[np.ndarray]] = {name: [] for name in dataset_names}
    r_exp_err_accepted: Dict[str, List[np.ndarray]] = {name: [] for name in dataset_names}
    r_exp_fit_accepted: Dict[str, List[np.ndarray]] = {name: [] for name in dataset_names}

    for d, name in enumerate(dataset_names):
        for res_name in accepted_residue_names:
            ds_result = significant_accepted[res_name].datasets[d]
            r_exp = ds_result.R_exp
            r_err = ds_result.R_exp_err
            r_fit = ds_result.R_theo_fit
            if not (len(r_exp) == len(r_err) == len(r_fit)):
                raise ValueError(f"Dataset '{name}', residue {res_name}: R_exp/R_exp_err/R_theo_fit length mismatch.")
            r_exp_accepted[name].append(r_exp)
            r_exp_err_accepted[name].append(r_err)
            r_exp_fit_accepted[name].append(r_fit)

    # sanity check theory vs. experiment lengths
    for name in dataset_names:
        for j in range(n_accepted):
            if len(R_cpmg_theo[name][j]) != len(r_exp_accepted[name][j]):
                raise ValueError(
                    f"Dataset '{name}', accepted residue {accepted_residue_names[j]}: "
                    "theoretical/experimental curve length mismatch."
                )

    # 7. Global fit: one alpha, (dataset x residue) betas ------------------
    fit_result = global_fit_alpha_beta(
        [R_cpmg_theo[name] for name in dataset_names],
        [r_exp_accepted[name] for name in dataset_names],
        [r_exp_err_accepted[name] for name in dataset_names],
        dataset_names=dataset_names,
    )

    return ScalingPipelineResult(
        r_theo_scaled=fit_result.r_theo_scaled,
        r_exp_accepted=r_exp_accepted,
        r_exp_err_accepted=r_exp_err_accepted,
        r_exp_fit_accepted=r_exp_fit_accepted,
        accepted_residue_names=accepted_residue_names,
        alpha_global=fit_result.alpha_global,
        beta_per_residue=fit_result.beta,
        ACF_all_fit=ACF_all_fit_by_name,
        ACF_accepted=ACF_accepted_by_name,
        R_cpmg_theo=R_cpmg_theo,
        pars_fit=pars_fit_by_name,
        pcov=fit_result.pcov,
        significant_accepted=significant_accepted,
        significant_rejected=significant_rejected,
        valid_residue_indices=filtered.valid_indices,
        dataset_names=dataset_names,
    )


# ======================================================================
# 5. Does the above for multiple pertubations, just a convenience function 
# ======================================================================

def run_scaling_pipeline_all_gammas(
    gammas: Sequence[Any],
    replicas: Sequence[Any],
    acf_path_template: Union[str, Dict[str, str]],
    dataset_names: Sequence[str],
    R_exp_datasets: Sequence[Sequence[Any]],
    R_exp_err_datasets: Sequence[Sequence[Any]],
    R_exp_fit_datasets: Sequence[Sequence[Any]],
    v_cpmg_datasets: Sequence[Sequence[Any]],
    residues: Sequence[Any],
    alpha: float,
    acf_fit_fn=None,
    r1rho_cpmg_fn=None,
    r1rho_kwargs: Optional[Union[dict, Sequence[dict], Dict[str, dict]]] = None,
) -> Dict[Any, Dict[Any, ScalingPipelineResult]]:
    """
    Run `run_scaling_pipeline` over every (gamma, replica) combination and
    return one nested dict: results[gamma][replica] -> ScalingPipelineResult.

    `acf_path_template` is formatted with `gamma=`, `replica=` and
    `dataset=` for each dataset name, e.g.:

        # one shared ACF file per (gamma, replica), same for every nucleus:
        acf_path_template = "/path/run_{gamma}_L/ACF_{replica}.npz"

        # a separate ACF file per nucleus:
        acf_path_template = {
            "CA": "/path/run_{gamma}_L/ACF_CA_{replica}.npz",
            "Cp": "/path/run_{gamma}_L/ACF_Cp_{replica}.npz",
        }
        # (or, equivalently, a single template using {dataset}:
        #  "/path/run_{gamma}_L/ACF_{dataset}_{replica}.npz")
        if only one nuclei is used.
    """
    template_by_name = _broadcast_per_dataset(acf_path_template, dataset_names, "acf_path_template")
    results: Dict[Any, Dict[Any, ScalingPipelineResult]] = {g: {} for g in gammas}

    for g in gammas:
        for r in replicas:
            acf_paths = {
                name: template_by_name[name].format(gamma=g, replica=r, dataset=name)
                for name in dataset_names
            }
            results[g][r] = run_scaling_pipeline(
                v_cpmg_datasets,
                residues,
                R_exp_datasets,
                R_exp_err_datasets,
                R_exp_fit_datasets,
                acf_paths,
                alpha=alpha,
                dataset_names=dataset_names,
                acf_fit_fn=acf_fit_fn,
                r1rho_cpmg_fn=r1rho_cpmg_fn,
                r1rho_kwargs=r1rho_kwargs,
            )

    return results