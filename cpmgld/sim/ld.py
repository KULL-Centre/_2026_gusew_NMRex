"""Langevin dynamics on a 1D FES given as cubic-spline coefficients. Runs also without numba just slower. """
import numpy as np

try:
    from numba import njit
except ImportError:                                    
    def njit(fn=None, **_):
        return fn if fn is not None else (lambda f: f)


WALL = 1.0    # stiffness of the wall outside the FES grid  


@njit
def _force(q, spl_m, rc, rc_start, width):
    idx = int((q - rc_start) // width)
    if idx < 0:                                   
        return -WALL * (q - rc_start)             
    rc_end = rc[0] + (len(rc) - 1) * width
    if idx > len(rc) - 2:
        if q > rc_end:
            return -WALL * (q - rc_end)
        idx = len(rc) - 2                         # q == rc_end exactly
    d = q - rc[idx]
    return -((3 * spl_m[idx, 0] * d + 2 * spl_m[idx, 1]) * d + spl_m[idx, 2])


@njit
def seed(s):
    np.random.seed(s)


@njit
def run_sim(n_steps, friction, dt, stride, q_init, spl_m, rc, rc_start, alpha, noise_scale):
    width = (rc[-1] - rc[0]) / (len(rc) - 1)
    q = q_init
    v = np.random.normal(0.0, 1.0)
    q_traj = np.zeros(n_steps // stride, dtype=np.float32)
    f = _force(q, spl_m, rc, rc_start, width)
    for step in range(n_steps):
        v = v * alpha + f * (1 - alpha) / friction + noise_scale * np.random.normal(0.0, 1.0)
        q = q + v * dt
        f = _force(q, spl_m, rc, rc_start, width)
        if step % stride == 0 and step // stride < len(q_traj):
            q_traj[step // stride] = q
    return q_traj
