"""
cpmg_acf_diagnostics.py

Look directly at what the ACF fit actually produced -- raw ACF vs. the fitted
curve (and its three exponential components), for one residue, and a way to
overlay several gammas' fits on top of each other to check whether they
actually differ.

Uses only what ScalingPipelineResult already stores (result.ACF_accepted,
result.ACF_all_fit, result.pars_fit) plus the tauaxis, which isn't stored on
the result -- pass it in (it's the same tauaxis you loaded/fixed for that
dataset).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from .style import x_name


def _component_curves(pars_row: np.ndarray, tauaxis: np.ndarray):
    """pars_row = [a1, tau1, a2, tau2, a3, tau3] -> the 3 individual exponential
    terms (not including the 4th "smoothing" term baked into the fit)."""
    a1, t1, a2, t2, a3, t3 = pars_row[:6]
    return [
        ("fast", a1 * np.exp(-tauaxis / t1), t1),
        ("mid", a2 * np.exp(-tauaxis / t2), t2),
        ("slow", a3 * np.exp(-tauaxis / t3), t3),
    ]


def plot_acf_fit(
    result,
    dataset_name: str,
    residue_name: str,
    tauaxis: np.ndarray,
    show_components: bool = True,
    xscale: str = "log",
    ax=None,
):
    """
    Raw ACF (grey dots) vs the fitted curve (black) for one residue, with the
    three exponential components drawn separately (dashed) if
    show_components=True, so you can see which timescale actually carries the
    fit and whether any component has collapsed (near-zero amplitude, or two
    components sitting on top of each other).
    """
    idx = result.accepted_residue_names.index(residue_name)
    acf_data = np.asarray(result.ACF_accepted[dataset_name][idx], dtype=float)
    acf_fit = np.asarray(result.ACF_all_fit[dataset_name][idx], dtype=float)
    pars_row = result.pars_fit[dataset_name][idx]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    else:
        fig = ax.figure

    plot_x = tauaxis[1:] if xscale == "log" and tauaxis[0] == 0 else tauaxis
    plot_data = acf_data[1:] if xscale == "log" and tauaxis[0] == 0 else acf_data
    plot_fit = acf_fit[1:] if xscale == "log" and tauaxis[0] == 0 else acf_fit

    ax.plot(plot_x, plot_data, '.', ms=2.5, color='0.6', alpha=0.6, label='ACF (data)', zorder=1)
    ax.plot(plot_x, plot_fit, '-', color='k', linewidth=1.8, label='fit (total)', zorder=3)

    if show_components:
        colors = {"fast": "#2a6fbb", "mid": "#3a9d5d", "slow": "#c0392b"}
        for label, curve, tau in _component_curves(pars_row, tauaxis):
            c = curve[1:] if xscale == "log" and tauaxis[0] == 0 else curve
            ax.plot(plot_x, c, '--', color=colors[label], linewidth=1.3,
                    label=f"{label} (tau={tau:.3g})", zorder=2)

    if xscale == "log":
        ax.set_xscale("log")
    ax.set_xlabel("tau")
    ax.set_ylabel("ACF")
    ax.set_title(f"{residue_name} ({dataset_name})", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.15)
    return fig, ax


def plot_acf_fit_grid(
    result,
    dataset_name: str,
    tauaxis: np.ndarray,
    residue_names: Optional[Sequence[str]] = None,
    ncols: int = 4,
    show_components: bool = True,
    xscale: str = "log",
):
    """plot_acf_fit for every accepted residue (or residue_names, if given), in a grid."""
    names = list(residue_names) if residue_names is not None else list(result.accepted_residue_names)
    n = len(names)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), dpi=110, squeeze=False)
    axes = axes.flatten()
    for i, name in enumerate(names):
        plot_acf_fit(result, dataset_name, name, tauaxis, show_components=show_components, xscale=xscale, ax=axes[i])
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    return fig, axes


def compare_acf_fits_across_gamma(
    results_by_gamma: Dict[Any, Any],
    dataset_name: str,
    residue_name: str,
    tauaxis: np.ndarray,
    xscale: str = "log",
    cmap_name: str = "coolwarm",
):
    """
    Overlay the FITTED curve (not the raw data, to keep it readable) for one
    residue across several gammas, colour-coded by gamma -- the direct way to
    see whether the fit actually changes with gamma, rather than inferring it
    from a downstream number like alpha or chi2.

    results_by_gamma: {gamma: ScalingPipelineResult} -- e.g. one replica's
    slice of your results_CA dict: {g: results_CA[g][0] for g in gammas}.
    """
    from matplotlib.colors import Normalize
    from matplotlib import cm

    gammas = sorted(results_by_gamma.keys())
    norm = Normalize(vmin=min(gammas), vmax=max(gammas))
    cmap = plt.get_cmap(cmap_name)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    plot_x = tauaxis[1:] if xscale == "log" and tauaxis[0] == 0 else tauaxis

    pars_by_gamma = {}
    for g in gammas:
        res = results_by_gamma[g]
        if residue_name not in res.accepted_residue_names:
            continue
        idx = res.accepted_residue_names.index(residue_name)
        acf_fit = np.asarray(res.ACF_all_fit[dataset_name][idx], dtype=float)
        curve = acf_fit[1:] if xscale == "log" and tauaxis[0] == 0 else acf_fit
        ax.plot(plot_x, curve, '-', color=cmap(norm(g)), linewidth=1.5, alpha=0.85)
        pars_by_gamma[g] = res.pars_fit[dataset_name][idx]

    if xscale == "log":
        ax.set_xscale("log")
    ax.set_xlabel("tau")
    ax.set_ylabel("ACF (fit)")
    ax.set_title(f"{residue_name} ({dataset_name}) -- fitted ACF across the perturbation", fontsize=11)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("gamma")
    ax.grid(alpha=0.15)

    print(f"fitted [a1,tau1,a2,tau2,a3,tau3] by gamma, for {residue_name} ({dataset_name}):")
    for g, p in pars_by_gamma.items():
        print(f"  gamma={g:>6}: " + ", ".join(f"{v:.4g}" for v in p))

    return fig, ax
