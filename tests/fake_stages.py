"""Stand-ins used by the tests (swap points: ACF, perturbation, shifts)."""
import numpy as np

CALLS = {"acf": 0, "shifts": 0}


def my_shifts(q_traj, fes, fes_dt, weights):
    CALLS["shifts"] += 1
    return np.zeros((weights.shape[0], len(q_traj)), np.float32)


def my_acf(chem_shifts, corrdim, corrstride, dt, stride):
    CALLS["acf"] += 1
    n = min(corrdim, chem_shifts.shape[1])
    return np.zeros((chem_shifts.shape[0], n), np.float32), np.arange(n) * dt * corrstride * stride


def flatten_middle(rc, F, *, beta, frac=0.5, **_):
    return F * frac
