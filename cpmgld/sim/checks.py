"""
Used for python -m cpmgld config.py
Check if each LD run is converged to the given FES
"""
import numpy as np

CHUNK = 50_000_000                  


def histogram_on_grid(q_traj, rc, chunk=CHUNK):
    """Counts of the trajectory on the FES grid (bin k is centred on rc[k])."""
    edges = np.concatenate([rc - 0.5 * (rc[1] - rc[0]), [rc[-1] + 0.5 * (rc[1] - rc[0])]])
    counts = np.zeros(len(rc))
    for i in range(0, len(q_traj), chunk):
        counts += np.histogram(np.asarray(q_traj[i:i + chunk]), bins=edges)[0]
    return counts


def estimate_fes(counts, F, beta, min_prob=1e-4):
    """F_est = -kT ln p, shifted so that it matches F on average over the well-sampled bins (p > min_prob).
    Returns (F_est with NaN where nothing was sampled, well_sampled mask)."""
    p = counts / counts.sum()
    with np.errstate(divide="ignore"):
        f = -np.log(p) / beta
    ok = p > min_prob
    f = f - np.average((f - F)[ok], weights=p[ok])
    f[p == 0] = np.nan
    return f, ok


def fes_convergence(q_traj, rc, F, beta, min_prob=1e-4):
    """Whole trajectory and its two halves against the input FES.
    max_dF_kT is the largest |F_est - F| (in kT) over the well-sampled bins, a converged run has all three small
    and the two halves agreeing with each other."""
    n = len(q_traj)
    out = {}
    for name, sl in (("all", slice(0, n)), ("first_half", slice(0, n // 2)), ("second_half", slice(n // 2, n))):
        f, ok = estimate_fes(histogram_on_grid(q_traj[sl], rc), F, beta, min_prob)
        out[name] = f
        out[f"max_dF_kT_{name}"] = float(np.nanmax(np.abs(f - F)[ok]) * beta)
        out["well_sampled"] = ok
    return out


def count_transitions(q_traj, a, b, chunk=CHUNK):
    """How often the trajectory moves between state A (q < a) and state B (q > b).
    The gap between a and b is not a state: a transition is counted only when the trajectory goes all the way from one
    side to the other, so small wiggles around a single boundary are not counted."""
    if not a < b:
        raise ValueError(f"need a < b (got a={a}, b={b})")
    a_to_b = b_to_a = fa = fb = 0
    last = None                                      # the last state seen so far (0 = A, 1 = B)
    n = len(q_traj)
    for i in range(0, n, chunk):
        q = np.asarray(q_traj[i:i + chunk])
        in_a, in_b = q < a, q > b
        fa += int(in_a.sum()); fb += int(in_b.sum())
        s = np.where(in_a, 0, 1)[in_a | in_b]        # only frames that are clearly in A or in B
        if s.size == 0:
            continue
        if last is not None:
            s = np.concatenate([[last], s])
        change = np.diff(s)
        a_to_b += int((change == 1).sum()); b_to_a += int((change == -1).sum())
        last = int(s[-1])
    return {"A_to_B": a_to_b, "B_to_A": b_to_a, "n_frames": n, "frames_A": fa, "frames_B": fb,
            "frames_between": n - fa - fb}
