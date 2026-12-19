from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit


def ACF_fit(tauaxis, ACF_all):
    """Fit each residue's ACF to a sum of 3 exponentials (+ a smoothing 4th
    term with tau = 10*tau3)."""
    n_residues = ACF_all.shape[0]
    ACF_all_fit = np.zeros_like(ACF_all)
    pars_fit = np.zeros((n_residues, 8))  

    for i in range(n_residues):
        acf0 = ACF_all[i, 0]

        def fit_func(t, a1, a2, a3, tau1, tau2, tau3):
            a4 = acf0 - (a1 + a2 + a3)
            return (
                a1 * np.exp(-t / tau1)
                + a2 * np.exp(-t / tau2)
                + a3 * np.exp(-t / tau3)
                + a4 * np.exp(-t / (10 * tau3))  
            )

        initguess = [acf0 * 0.3, acf0 * 0.3, acf0 * 0.3, 10.0, 100.0, 1000.0]
        weights = np.exp(-tauaxis / tauaxis[-1])  #based on variance
        pars, _ = curve_fit(
            fit_func,
            tauaxis,
            ACF_all[i],
            p0=initguess,
            sigma=1 / weights,
            absolute_sigma=False,
            maxfev=50000,
            bounds=(
                [0, 0, 0, 1e-3, 1e-3, 1e-3],
                [acf0, acf0, acf0, np.inf, np.inf, np.inf],
            ),
        )

        a1, a2, a3, tau1, tau2, tau3 = pars
        a4 = acf0 - (a1 + a2 + a3)

        ACF_all_fit[i] = fit_func(tauaxis, *pars)
        pars_fit[i] = [a1, tau1, a2, tau2, a3, tau3, a4, 10 * tau3]

    return ACF_all_fit, pars_fit
