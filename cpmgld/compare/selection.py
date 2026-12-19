"""
Optional (Experiment.selection = "rex"); not used for the results in the paper.
Residue selection by the size of the dispersion itself, as in the K-Ras paper (no fitted curve needed):

    Rex = R2eff(lowest v_cpmg) - R2eff(highest v_cpmg)
    a residue is kept if  Rex > sigma_factor * sigma_Rex   (1.65 = 95 % confidence of exchange)
                     and  Rex > rex_min                    (5 s^-1)
    and, with several datasets, it must pass in ALL of them (like the F-test).
    This only works in prescreen only for now. 
"""


from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import scaling as cs


def rex_of_profile(v, R, err):
    """(Rex, sigma_Rex) of one residue in one dataset."""
    v, R = np.asarray(v, float).reshape(-1), np.asarray(R, float).reshape(-1)
    err = np.asarray(err, float)
    err = np.full(R.shape, float(err)) if err.ndim == 0 else err.reshape(-1)
    lo, hi = v == v.min(), v == v.max()
    r_lo, r_hi = R[lo].mean(), R[hi].mean()
    s_lo, s_hi = np.sqrt(np.sum(err[lo] ** 2)) / lo.sum(), np.sqrt(np.sum(err[hi] ** 2)) / hi.sum()
    return float(r_lo - r_hi), float(np.hypot(s_lo, s_hi))


def passes_rex(rex, sigma, sigma_factor=1.65, rex_min=5.0) -> bool:
    return bool(np.isfinite(rex) and np.isfinite(sigma) and rex > sigma_factor * sigma and rex > rex_min)


def run_rex_test_all(v_cpmg_datasets, R_exp_datasets, R_exp_err_datasets, R_exp_fit_datasets, ACF_data_datasets,
                     residues, alpha=0.0, dataset_names=None, sigma_factor=1.65, rex_min=5.0):
    """Same arguments and result as scaling.run_f_test_all (alpha is not used)."""
    n_datasets = len(R_exp_datasets)
    names = list(dataset_names) if dataset_names else [f"dataset{d}" for d in range(n_datasets)]
    accepted, rejected = {}, {}
    for i, res in enumerate(residues):
        per, passes_all = [], True
        for d in range(n_datasets):
            v = np.asarray(v_cpmg_datasets[d][i], float).reshape(-1)
            R = np.asarray(R_exp_datasets[d][i], float).reshape(-1)
            e = np.asarray(R_exp_err_datasets[d][i], float)
            e = np.full(R.shape, float(e)) if e.ndim == 0 else e.reshape(-1)
            if not (len(v) == len(R) == len(e)) or len(v) == 0 or np.any(~np.isfinite(e)) or np.any(e <= 0):
                raise ValueError(f"Dataset '{names[d]}', residue {res}: frequency, rate and error arrays must have the same "
                                 f"length and the errors must be finite and > 0.")
            rex, sig = rex_of_profile(v, R, e)
            ok = passes_rex(rex, sig, sigma_factor, rex_min)
            passes_all &= ok
            per.append(cs.DatasetFTestResult(
                dataset_index=d, dataset_name=names[d], p_value=np.nan, F_value=rex / sig if sig > 0 else np.nan,  # F_value = Rex / sigma here
                v_cpmg=v, R_exp=R, R_exp_err=e, R_theo_fit=np.asarray(R_exp_fit_datasets[d][i], float).reshape(-1),
                ACF_data=np.asarray(ACF_data_datasets[d][i], float), SSR_null=np.nan, SSR_ex=np.nan,
                N=len(R), df_num=0, df_den=0, passes=ok))
        result = cs.ResidueFTestResult(index=i, residue=residues[i], datasets=per, p_values=[x.p_value for x in per],
                                       F_values=[x.F_value for x in per], passes_all=passes_all)
        (accepted if passes_all else rejected)[str(residues[i])] = result
    return accepted, rejected


def rex_table(exp, sigma_factor=1.65, rex_min=5.0):
    """For `prescreen`: (residue, [(Rex, sigma) per dataset], passes_all) for residues with data in every dataset."""
    rows = []
    for i, res in enumerate(exp.residues):
        vals, ok_all, usable = [], True, True
        for d in range(len(exp.dataset_names)):
            v, R, e = exp.v_cpmg[d][i], exp.R_exp[d][i], exp.R_exp_err[d][i]
            if v is None or R is None or e is None:
                usable = False; break
            rex, sig = rex_of_profile(v, R, e)
            vals.append((rex, sig)); ok_all &= passes_rex(rex, sig, sigma_factor, rex_min)
        if usable:
            rows.append((str(res), vals, ok_all))
    return rows