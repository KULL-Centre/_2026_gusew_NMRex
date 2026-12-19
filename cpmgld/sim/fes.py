"""Free-energy surfaces and perturbations of them.
An FES is two columns (rc, F). A perturbation is a function  f(rc, F, *, beta, **params) -> F_new .
Add your own anywhere and name it in the config as "my_module:my_function".
Energy units are those of beta: kT = 1/beta.
"""
import numpy as np

from ..registry import resolve


def load_fes(path):
    fes = np.load(path)
    if fes.ndim != 2 or fes.shape[1] != 2:
        raise ValueError(f"{path}: expected two columns (rc, F), got shape {fes.shape}")
    return fes[:, 0].astype(float), fes[:, 1].astype(float)


def none(rc, F, *, beta, **_):
    """Unperturbed."""
    return F


def gaussian_barrier(rc, F, *, beta, A_kT, x0, sigma, **_):
    """Add A_kT * kT * Gaussian(x0, sigma). A_kT > 0 raises the barrier at x0, < 0 lowers it."""
    return F + A_kT / beta * np.exp(-0.5 * ((rc - x0) / sigma) ** 2)


def linear_slope(rc, F, *, beta, slope_kT, pivot=None, **_):
    """Add a linear tilt, slope_kT kT per unit rc, about `pivot` (default: middle of the grid)."""
    pivot = 0.5 * (rc[0] + rc[-1]) if pivot is None else pivot
    return F + slope_kT / beta * (rc - pivot)


def file(rc, F, *, beta, path, **_):
    """Load the FES from any file. Note: The grid must match."""
    rc2, F2 = load_fes(path)
    if len(rc2) != len(rc) or not np.allclose(rc2, rc):
        raise ValueError(f"{path}: grid differs from the system's FES")
    return F2


PERTURBATIONS = {"none": none, "gaussian_barrier": gaussian_barrier, "linear_slope": linear_slope, "file": file}


def make_label(kind, params):
    """Folder name for one perturbation, e.g. gaussian_barrier_A_kT2_sigma2.5_x012."""
    kind_s = kind.split(":")[-1]
    parts = [f"{k}{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}{v}"
             for k, v in sorted(params.items()) if k != "path"]
    return "_".join([kind_s] + parts)


def perturbation_label(spec):
    """Folder name of one perturbation: its 'label' if given, else built from kind + parameters."""
    spec = dict(spec)
    kind = spec.pop("kind", "none")
    label = spec.pop("label", None)
    spec.pop("x", None)
    return label or make_label(kind, spec)


def perturbation_x(spec, index):
    """Number used on the x-axis of plots ("gamma"): the spec's 'x' if given, else its label as a number
    if that parses (label = "0.3"), else its position in the list."""
    if "x" in spec:
        return float(spec["x"])
    try:
        return float(perturbation_label(spec))
    except ValueError:
        return float(index)


def apply_perturbation(rc, F, spec, beta):
    """spec: dict with 'kind' (+ optional 'label', 'x' and the function's parameters). Returns (F_new, label)."""
    label = perturbation_label(spec)
    spec = dict(spec)
    kind = spec.pop("kind", "none")
    spec.pop("label", None)
    spec.pop("x", None)
    fn = resolve(kind, PERTURBATIONS)
    F_new = np.asarray(fn(rc, F, beta=beta, **spec), dtype=float)
    if F_new.shape != F.shape:
        raise ValueError(f"perturbation {kind!r} changed the FES shape")
    return F_new, label
