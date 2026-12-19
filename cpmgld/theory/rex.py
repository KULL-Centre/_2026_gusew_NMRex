"""R_ex from the fitted exponentials.

acfs_pars: (n_res, 2n) array of [coeff, tau] pairs from the ACF fit, taucpmg: CPMG periods, nu_0.
"""
import numpy as np

def R1_rho_cpmg(acfs_pars, n, taucpmg, nu_0):
    

    acfs_pars_reshaped = np.reshape(acfs_pars, (acfs_pars.shape[0], n, 2))
    
    # Extract coeffs and taus for each residue
    coeffs = acfs_pars_reshaped[:, :, 0]
    taus = acfs_pars_reshaped[:, :, 1]
    
    r1_cpmg = np.sum((coeffs[:, :, np.newaxis] * taus[:, :, np.newaxis])*(1-taus[:, :, np.newaxis]/taucpmg*np.tanh(taucpmg/taus[:, :, np.newaxis])),axis=1)

    return (2*np.pi*nu_0)**2*r1_cpmg
