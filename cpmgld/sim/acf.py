"""Autocorrelation of every residue's chemical-shift trace (FFT)"""
import numpy as np
import scipy.fft as sfft

def compute_all_acfs_fft(chem_shifts, corrdim, corrstride, dt, stride, block=4, workers=1,
                              max_lag_frac=0.2):
    """chem_shifts: (n_res, n_frames) saved every `stride` LD steps of size dt.
    Returns acf (n_res, corrdim) and tauaxis in LD time units: lag * dt * corrstride * stride.
    """
    f = chem_shifts[:, ::corrstride].astype(np.float64, copy=False)
    n_res, N = f.shape
    corrdim = min(corrdim, int(N * max_lag_frac))     
    nfft = sfft.next_fast_len(2 * N - 1)             
    norm = (N - np.arange(corrdim)).astype(np.float64)[None, :]
    acf = np.empty((n_res, corrdim), dtype=np.float64)
    for s in range(0, n_res, block):
        blk = f[s:s + block] - f[s:s + block].mean(axis=1, keepdims=True)
        F = sfft.rfft(blk, n=nfft, axis=1, workers=workers)
        F = (F * np.conj(F)).real
        acf[s:s + block] = sfft.irfft(F, n=nfft, axis=1, workers=workers)[:, :corrdim] / norm
    tauaxis = np.arange(corrdim) * dt * corrstride * stride
    return acf, tauaxis
