"""Figures for the CA <-> C' alpha cross-validation (the numbers come from cpmgld.compare.crossval). Just a helper function. """
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..compare.crossval import AlphaCrossValidation
from ..compare.metrics import aligned_per_residue_over_grid, common_accepted_residues, extract_over_grid, mean_std_over_replicas
from .style import FIGSIZE_2, apply_style, create_fig_42, savefig, x_label, x_name


_DATASET_COLORS = ["#F5A31A", "#7A1180", "#2A9D8F", "#C0392B", "#7F8C8D"]


_JOINT_COLOR = "#1F4E9C"


def _color_map(dataset_names: Sequence[str]) -> Dict[str, str]:
    colors = {name: _DATASET_COLORS[i % len(_DATASET_COLORS)] for i, name in enumerate(dataset_names)}
    colors["global"] = _JOINT_COLOR
    return colors


def _x_offsets(n_series: int, gammas: np.ndarray) -> np.ndarray:
    """Tiny horizontal nudges so overlapping series (which is what agreement
    looks like) stay visible."""
    spacing = np.min(np.diff(np.sort(gammas))) if len(gammas) > 1 else 1.0
    return (np.arange(n_series) - (n_series - 1) / 2.0) * 0.12 * spacing


def plot_alpha_comparison(series, save_fig: bool = False, save_path: str = "alpha_comparison.pdf", colors=None):
    """
    Each nucleus's own alpha vs gamma on one axis: if alpha_CA and alpha_Cp
    overlap, the nuclei agree on the amplitude scale. Points are mean +/- std
    over replicas.

    series: from alpha_comparison(...).
    """
    fig, ax = create_fig_42()

    names = list(series.keys())
    color_map = _color_map([n for n in names if n != "global"])
    colors = colors or {n: color_map[n] for n in names}

    gamma_keys = sorted(next(iter(series.values()))[0].keys())
    gammas = np.array(gamma_keys, dtype=float)
    offsets = _x_offsets(len(names), gammas)

    for name, dx in zip(names, offsets):
        mean_by_gamma, std_by_gamma = series[name]
        y = np.array([mean_by_gamma[g] for g in gamma_keys], dtype=float)
        yerr = np.array([std_by_gamma[g] for g in gamma_keys], dtype=float)
        ax.errorbar(
            gammas + dx, y, yerr=yerr, fmt='o', markersize=5.5, color=colors[name],
            markeredgecolor="0.15", markeredgewidth=0.7, ecolor=colors[name],
            elinewidth=1.2, capsize=2, zorder=3, label=name,
        )

    apply_style(ax, xlabel=x_label(), ylabel=r"$\mathregular{\alpha}$")
    ax.tick_params(axis='x', pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.margins(y=0.15)
    ax.grid(alpha=0.15)
    ax.legend(
        frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        ncol=len(names), handletextpad=0.3, columnspacing=1.2,
    )

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_alpha_cross_validation(
    cv_grid,
    quantity: str = "reduced",
    datasets: Optional[Sequence[str]] = None,
    logy=False,
    save_fig: bool = False,
    save_path: str = "alpha_cross_validation.pdf",
):
    """
    One panel per nucleus (the data being fit), vs gamma. Colour marks where
    the alpha came from; filled markers are the nucleus's OWN alpha, hollow
    markers a BORROWED one (betas refit each time). Points are mean +/- std
    over replicas.

    quantity="reduced" (default): reduced chi-squared. Own vs borrowed on the
        same axis, so you can see whether swapping alphas changes which gamma
        fits best (the minimum staying put means the conclusion does not
        depend on which nucleus's alpha you use).
    quantity="delta": only the EXTRA chi-squared paid for the borrowed alpha
        (0 = as good as its own).

    cv_grid: from cross_validate_alpha_over_grid.
    logy: log y-axis, for when one point is orders of magnitude above the rest.
        True = every panel; or a list of nuclei, e.g. logy=["CA"], to use it only
        on those panels.
    """
    if quantity not in ("reduced", "delta"):
        raise ValueError("quantity must be 'reduced' or 'delta'.")

    any_cv = next(iter(next(iter(cv_grid.values())).values()))
    all_sources = list(any_cv.alphas.keys())
    dataset_names = [k for k in all_sources if k != "global"]
    targets = list(datasets) if datasets is not None else dataset_names
    color_map = _color_map(dataset_names)

    fig, axes = plt.subplots(
        1, len(targets), figsize=(FIGSIZE_2[0] * len(targets), FIGSIZE_2[1] + 0.3),
        dpi=300, sharex=True, squeeze=False,
    )
    axes = axes[0]

    gamma_keys = sorted(cv_grid.keys())
    gammas = np.array(gamma_keys, dtype=float)

    for ax, target in zip(axes, targets):
        use_log = bool(logy) if isinstance(logy, bool) else (target in logy)
        borrowed = [s for s in all_sources if s != target]
        sources = ([target] + borrowed) if quantity == "reduced" else borrowed
        offsets = _x_offsets(len(sources), gammas)

        for source, dx in zip(sources, offsets):
            if quantity == "reduced":
                fn = lambda cv, t=target, s=source: cv.reduced(t, s)
            else:
                fn = lambda cv, t=target, s=source: cv.delta_vs_own(t, s)
            mean_by_gamma, std_by_gamma = mean_std_over_replicas(extract_over_grid(cv_grid, fn))
            y = np.array([mean_by_gamma[g] for g in gamma_keys], dtype=float)
            yerr = np.array([std_by_gamma[g] for g in gamma_keys], dtype=float)
            if use_log:
                y = np.maximum(y, 1e-12)

            color = color_map[source]
            own = source == target
            ax.errorbar(
                gammas + dx, y, yerr=yerr, fmt='o', markersize=5, color=color,
                markerfacecolor=color if own else "white",
                markeredgecolor="0.15" if own else color,
                markeredgewidth=0.7 if own else 1.4,
                ecolor=color, elinewidth=1.1, capsize=2, zorder=3,
                label=f"{source} " + r"$\alpha$" + (" (own)" if own else ""),
            )

        if use_log:
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.margins(y=0.15)
        apply_style(ax, xlabel=x_label(), ylabel=None)
        ax.set_title(f"{target} data", fontsize=8, pad=25)
        ax.grid(alpha=0.15)
        ax.legend(
            frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0),
            ncol=len(sources), handletextpad=0.3, columnspacing=1.2,
        )

    axes[0].set_ylabel(
        r"$\chi^{2}_{\mathregular{red}}$" if quantity == "reduced" else r"$\Delta\chi^2$ vs own $\alpha$",
        fontsize=9, labelpad=6,
    )

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return fig, axes


def _series_sources(any_cv: AlphaCrossValidation, target: str, sources: Optional[Sequence[str]]) -> List[str]:
    """[target's own alpha] + the borrowed alphas to compare it with."""
    if target not in any_cv.alphas:
        raise ValueError(f"target {target!r} not found; available: {list(any_cv.alphas)}")
    borrowed = [s for s in (sources if sources is not None else any_cv.alphas) if s != target]
    return [target] + borrowed


def _alpha_label(source: str, target: str) -> str:
    return f"{source} " + r"$\alpha$" + (" (own)" if source == target else "")


def plot_alpha_cross_validation_residues(
    cv_grid,
    target: str,
    sources: Optional[Sequence[str]] = None,
    residue_order: Optional[Sequence[str]] = None,
    ncols: int = 6,
    save_fig: bool = False,
    save_path: Optional[str] = None,
):
    """
    Per-residue chi-squared (chi2 / n_points, the same per-residue number as
    cpmg_analysis.chi2_per_residue) vs gamma for ONE nucleus's data: its own
    alpha (filled) against borrowed alpha(s) (hollow), one panel per residue,
    mean +/- std over replicas. Shows whether a higher overall chi-squared
    comes from a few residues or from all of them, and which residues react
    when the alpha is swapped.

    cv_grid: from cross_validate_alpha_over_grid.
    residue_order: defaults to cpmg_analysis.common_accepted_residues(cv_grid),
        so residues are lined up BY NAME across gammas.
    """
    any_cv = next(iter(next(iter(cv_grid.values())).values()))
    series_sources = _series_sources(any_cv, target, sources)
    color_map = _color_map([k for k in any_cv.alphas if k != "global"])

    residue_order = list(residue_order) if residue_order is not None else common_accepted_residues(cv_grid)
    n_res = len(residue_order)
    gamma_keys = sorted(cv_grid.keys())
    gammas = np.array(gamma_keys, dtype=float)
    offsets = _x_offsets(len(series_sources), gammas)

    stats = {}
    for source in series_sources:
        by_gr = aligned_per_residue_over_grid(
            cv_grid, residue_order, lambda cv, t=target, s=source: cv.chi2_per_residue(t, s)
        )
        mean_by_gamma, std_by_gamma = mean_std_over_replicas(by_gr)
        stats[source] = (
            np.array([mean_by_gamma[g] for g in gamma_keys]),      # (n_gammas, n_residues)
            np.array([std_by_gamma[g] for g in gamma_keys]),
        )

    nrows = int(np.ceil(n_res / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2 * nrows), dpi=300, sharex=True, squeeze=False)
    axes = axes.flatten()

    for i in range(n_res):
        ax = axes[i]
        row, col = divmod(i, ncols)
        bounds = []
        for source, dx in zip(series_sources, offsets):
            m, sd = stats[source][0][:, i], stats[source][1][:, i]
            own = source == target
            color = color_map[source]
            ax.errorbar(
                gammas + dx, m, yerr=sd, fmt='o', markersize=4.5, color=color,
                markerfacecolor=color if own else "white",
                markeredgecolor="0.15" if own else color,
                markeredgewidth=0.6 if own else 1.2,
                ecolor=color, elinewidth=1.0, capsize=1.5, zorder=3,
            )
            bounds += [m - sd, m + sd]
        vals = np.concatenate(bounds)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            pad = 0.1 * (vals.max() - vals.min()) if vals.max() > vals.min() else 0.5
            ax.set_ylim(vals.min() - pad, vals.max() + pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis='both', which='major', labelsize=7)

        # label only the outer edge. A panel counts as "bottom" if nothing is drawn below it
        # (the last row is usually only partly filled).
        is_bottom = (i + ncols) >= n_res
        apply_style(
            ax,
            xlabel=x_label() if is_bottom else None,
            ylabel=r'$\chi^{2}_{res}$' if col == 0 else None,
        )
        ax.xaxis.set_tick_params(labelbottom=is_bottom)
        ax.set_title(residue_order[i], fontsize=8, pad=3)
        ax.grid(alpha=0.15)

    for j in range(n_res, len(axes)):
        fig.delaxes(axes[j])

    handles = [
        Line2D([0], [0], marker='o', linestyle='none', markersize=6, color=color_map[s],
               markerfacecolor=color_map[s] if s == target else "white",
               markeredgecolor="0.15" if s == target else color_map[s],
               markeredgewidth=0.6 if s == target else 1.2, label=_alpha_label(s, target))
        for s in series_sources
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
               frameon=False, fontsize=9, title=f"{target} data", title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / (2 * nrows)))     # reserve ~0.75 in at the top for the legend

    if save_fig:
        savefig(fig, save_path or f"alpha_cross_validation_residues_{target}.pdf")
    plt.show()
    return fig, axes


def plot_residue_overlays_cv(
    all_results,
    cv_grid,
    gamma,
    target: str,
    sources: Optional[Sequence[str]] = None,
    residue_order: Optional[Sequence[str]] = None,
    ncols: int = 10,
    xticks: Sequence[float] = (0, 250, 500, 750, 1000),
    save_fig: bool = False,
    save_path: Optional[str] = None,
):
    """
    The rescaled theory curves on top of the data, for one gamma and one
    nucleus: experiment (points with error bars), your two-state exchange
    fit (black), the theory scaled with the nucleus's OWN alpha (solid) and
    with a BORROWED alpha (dashed). The betas are refit for every alpha, so
    each curve is the best that alpha can do for that residue. Curves are
    the mean over replicas, with a band for the spread. The numbers in each
    panel are that residue's chi2_res for each curve (mean over replicas).

    all_results: from run_scaling_pipeline_all_gammas (supplies the data).
    cv_grid: from cross_validate_alpha_over_grid.
    """
    replicas = list(cv_grid[gamma].keys())
    ref_result = all_results[gamma][replicas[0]]
    if target not in ref_result.dataset_names:
        raise ValueError(f"target {target!r} not in {ref_result.dataset_names}")
    d_index = ref_result.dataset_names.index(target)

    any_cv = cv_grid[gamma][replicas[0]]
    series_sources = _series_sources(any_cv, target, sources)
    color_map = _color_map([k for k in any_cv.alphas if k != "global"])

    residue_order = list(residue_order) if residue_order is not None \
        else common_accepted_residues({gamma: cv_grid[gamma]})
    n_res = len(residue_order)

    curves = {s: {n: [] for n in residue_order} for s in series_sources}
    chi2s = {s: {n: [] for n in residue_order} for s in series_sources}
    for r in replicas:
        cv = cv_grid[gamma][r]
        idx_of = {n: i for i, n in enumerate(cv.accepted_residue_names)}
        for source in series_sources:
            fit = cv.fits[target][source]
            per_res = cv.chi2_per_residue(target, source)
            for name in residue_order:
                i = idx_of[name]
                curves[source][name].append(np.asarray(fit.r_theo_scaled[i], dtype=float))
                chi2s[source][name].append(per_res[i])

    nrows = int(np.ceil(n_res / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(2 * ncols, 1.8 * nrows), dpi=300, squeeze=False)
    axs = axs.flatten()

    for idx, name in enumerate(residue_order):
        ax = axs[idx]
        ds = ref_result.significant_accepted[name].datasets[d_index]
        v = ds.v_cpmg

        ax.errorbar(v, ds.R_exp, yerr=ds.R_exp_err, fmt='o', markersize=3, markerfacecolor='white',
                    markeredgewidth=1, markeredgecolor='black', ecolor='gray', elinewidth=1,
                    capsize=2, alpha=0.9, zorder=2)
        ax.plot(v, ds.R_theo_fit, color='k', linewidth=1.5, zorder=3)

        for k, source in enumerate(series_sources):
            stack = np.stack(curves[source][name])
            mean, sd = stack.mean(axis=0), stack.std(axis=0)
            own = source == target
            color = color_map[source]
            ax.fill_between(v, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0, zorder=1)
            ax.plot(v, mean, color=color, linewidth=2, linestyle='-' if own else '--', zorder=4)
            ax.text(0.97, 0.95 - 0.13 * k, rf'$\chi^2_{{res}}$ {np.mean(chi2s[source][name]):.2f}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=7, color=color)

        ax.set_title(name, fontsize=8, pad=2)
        ax.set_xticks(list(xticks))
        ax.tick_params(axis='both', labelsize=7)

    for k in range(n_res, len(axs)):
        fig.delaxes(axs[k])

    handles = [
        Line2D([0], [0], marker='o', linestyle='none', markersize=5, markerfacecolor='white',
               markeredgecolor='black', label='Experiment'),
        Line2D([0], [0], color='k', linewidth=1.5, label='Fit (two-state)'),
    ] + [
        Line2D([0], [0], color=color_map[s], linewidth=2, linestyle='-' if s == target else '--',
               label=_alpha_label(s, target))
        for s in series_sources
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
               frameon=False, fontsize=8, title=f"{target} data, {x_name()} = {gamma}", title_fontsize=8)
    fig.tight_layout(rect=(0.02, 0.02, 1, 1 - 0.7 / (1.8 * nrows)))   # reserve ~0.7 in at the top for the legend
    fig.supxlabel(r"$\mathregular{\nu}_{\mathregular{CPMG}}\;(\mathregular{Hz})$", fontsize=9, y=0.0)
    fig.supylabel(r"R$^{\mathregular{ex}}_{\mathregular{CPMG}}\;(\mathregular{s}^{-1})$", fontsize=9, x=0.0)

    if save_fig:
        savefig(fig, save_path or f"residue_overlays_cv_{target}_gamma{gamma}.pdf")
    plt.show()
    return fig, axs