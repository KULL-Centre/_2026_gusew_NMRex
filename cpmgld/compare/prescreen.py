"""Beta-value cutoff scan: how many residues pass the F-test at each cutoff using the experimental data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from . import scaling as cs


@dataclass
class FTestScanResult:
    alphas: np.ndarray                     
    residues_all: List[str]                 
    residues_valid: List[str]               
    residues_missing: List[str]             
    accepted_by_alpha: List[List[str]]      
    rejected_by_alpha: List[List[str]]

    @property
    def n_accepted(self) -> np.ndarray:
        return np.array([len(a) for a in self.accepted_by_alpha])

    @property
    def n_rejected(self) -> np.ndarray:
        return np.array([len(r) for r in self.rejected_by_alpha])


def scan_f_test_alpha(
    v_cpmg_datasets: Sequence[Sequence],
    residues: Sequence,
    R_exp_datasets: Sequence[Sequence],
    R_exp_err_datasets: Sequence[Sequence],
    R_exp_fit_datasets: Sequence[Sequence],
    alphas: Sequence[float],
    dataset_names: Optional[Sequence[str]] = None,
    ensure_lenient_endpoint: bool = True,
    warn_permanent_rejections: bool = True,
) -> FTestScanResult:
    """
    Run the F-test at every
    significance (beta-value) threshold in `alphas`, using the
    experimental data. The F-test compares R_exp against R_exp_fit (two-state exchange model fit).

    Returns accepted/rejected residue names for every cutoff, ready for
    plot_residue_acceptance / plot_residue_acceptance_grid below.

    """
    n_datasets = len(R_exp_datasets)
    dataset_names = list(dataset_names) if dataset_names else [f"dataset_{d}" for d in range(n_datasets)]
    n_residues_raw = len(residues)

    # Placeholder ACF: filter_datasets/run_f_test_all require an ACF entry
    # per (dataset, residue) as part of their shared interface, but the
    # F-test statistic itself never reads these values -- they only need
    # to be non-None and correctly counted.
    dummy_acf_raw = [[np.array([1.0]) for _ in range(n_residues_raw)] for _ in range(n_datasets)]

    filtered = cs.filter_datasets(
        R_exp_datasets, R_exp_err_datasets, R_exp_fit_datasets, dummy_acf_raw, v_cpmg_datasets,
        dataset_names=dataset_names,
    )
    residues_all = [str(r) for r in residues]
    valid_index_set = set(filtered.valid_indices)
    residues_valid = [str(residues[i]) for i in filtered.valid_indices]
    residues_missing = [str(residues[i]) for i in range(n_residues_raw) if i not in valid_index_set]
    dummy_acf_valid = [[np.array([1.0]) for _ in residues_valid] for _ in range(n_datasets)]

    LENIENT = 1.0 - 1e-9  # p_value < LENIENT passes for essentially any finite p_value (when all are accepted)
    alphas_sorted = np.asarray(sorted(alphas), dtype=float)
    if ensure_lenient_endpoint and (len(alphas_sorted) == 0 or alphas_sorted[-1] < LENIENT):
        alphas_sorted = np.append(alphas_sorted, LENIENT)

    accepted_by_alpha, rejected_by_alpha = [], []
    for a in alphas_sorted:
        accepted, rejected = cs.run_f_test_all(
            filtered.v_cpmg, filtered.R_exp, filtered.R_exp_err, filtered.R_exp_fit,
            dummy_acf_valid, residues_valid, alpha=float(a), dataset_names=dataset_names,
        )
        accepted_by_alpha.append(list(accepted.keys()))
        rejected_by_alpha.append(list(rejected.keys()))

    if warn_permanent_rejections and len(rejected_by_alpha) and rejected:
        structural, no_signal = [], []
        for name, result in rejected.items():
            for ds in result.datasets:
                if ds.passes:
                    continue
                if ds.df_den <= 0:
                    structural.append((name, ds.dataset_name,
                                        f"only {ds.N} CPMG points, need > 3 for the exchange model (df_den={ds.df_den})"))
                elif ds.df_num <= 0:
                    structural.append((name, ds.dataset_name, "non-positive numerator degrees of freedom"))
                elif ds.SSR_ex <= 0:
                    structural.append((name, ds.dataset_name,
                                        f"exchange-model residual is zero/degenerate (SSR_ex={ds.SSR_ex:.4g})"))
                else:
                    no_signal.append(name)

        if structural:
            print(
                f"{len(structural)} (residue, dataset) pair(s) have a STRUCTURAL problem and can "
                f"never be accepted at any cutoff, however lenient (most lenient tested: "
                f"{alphas_sorted[-1]:.6g}) -- worth checking:"
            )
            for name, ds_name, reason in structural:
                print(f"    {name} ({ds_name}): {reason}")
        if no_signal:
            names_no_signal = sorted(set(no_signal))
            print(
                f"{len(names_no_signal)} residue(s) simply show no significant exchange at this "
                f"cutoff ({alphas_sorted[-1]:.6g}) -- expected/ordinary for a non-exchanging residue, "
                f"not a problem: {names_no_signal}"
            )

    return FTestScanResult(
        alphas=alphas_sorted,
        residues_all=residues_all,
        residues_valid=residues_valid,
        residues_missing=residues_missing,
        accepted_by_alpha=accepted_by_alpha,
        rejected_by_alpha=rejected_by_alpha,
    )
