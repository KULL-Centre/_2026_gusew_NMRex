"""Chemical-shift trajectories from an LD trajectory.

Converts q(t) from the Langevin dynamics into one chemical-shift trace per residue with a lookup table:

    shift_i(t) = table[i, bin(q(t))]

Inputs
    q_traj          (n_frames,)  LD trajectory along the reaction coordinate
    fes             (n_bins, 2)  FES grid: column 0 = rc, column 1 = F
    fes_dt          grid spacing of the FES
    all_w_mean_res  (n_res, n_bins)  mean chemical shift of each residue in each FES bin
                    (per-bin mean over the MD/BioEmu frames, not a weighted mean)
Output
    (n_res, n_frames)  chemical shifts, passed on to the ACF step
"""

import numpy as np
from numba import njit, prange

@njit(parallel=True, fastmath=True)
def fast_chem_shift_lookup(all_w_mean_res, bins, chem_shifts_out):
    n_residues = all_w_mean_res.shape[0]
    n_points = bins.shape[0]
    for i in prange(n_residues):
        row = all_w_mean_res[i]
        out_row = chem_shifts_out[i]
        for j in range(n_points):
            out_row[j] = row[bins[j]]

def calc_numba_fast(q_traj, fes, fes_dt, all_w_mean_res):
    bin_edges = np.append(fes[:, 0] - fes_dt, fes[-1, 0])
    bins = np.digitize(q_traj, bin_edges, right=False).astype(np.int32) - 1
    bins = np.clip(bins, 0, all_w_mean_res.shape[1] - 1)

    chem_shifts_all = np.empty((all_w_mean_res.shape[0], bins.shape[0]), dtype=all_w_mean_res.dtype)
    fast_chem_shift_lookup(all_w_mean_res, bins, chem_shifts_all)
    return chem_shifts_all
