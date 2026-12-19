"""Figures for the scaling results: residue overlays, chi2, alpha vs gamma, beta (R2-intrinsic) vs residue, chi2 per residue."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.colors import Normalize
from matplotlib import cm

from ..compare.metrics import common_accepted_residues
from .style import ORANGE, PURPLE, CMAP_DIV, panel_label, FIGSIZE, FIGSIZE_2, create_fig, create_fig_42, apply_style, apply_legend, outlined_line, savefig, x_label


def plot_residue_overlays(
    all_results: Dict[Any, Dict[Any, Any]],
    gamma: Any,
    dataset_name: str,
    chi2_res_mean: Optional[Dict[Any, np.ndarray]] = None,
    residue_order: Optional[Sequence[str]] = None,
    n_rows: int = 10,
    n_cols: int = 10,
    theo_shift: float = 0.0,
    figsize=(20, 18),
    save_fig: bool = False,
    save_path: Optional[str] = None,
):
    """
    Grid of per-residue panels for one gamma and one dataset (nucleus):
    experimental CPMG points (with error bars), the experimental 2-state
    exchange fit, and the scaled theoretical curve (mean +/- std across
    replicas).

    chi2_res_mean: optional {gamma: array-per-residue}, e.g. from
        chi2_by_gr = aligned_per_residue_over_grid(
            all_results, residue_order, lambda r: chi2_per_residue(r, datasets=[dataset_name])
        )
        chi2_res_mean, _ = mean_std_over_replicas(chi2_by_gr)
    residue_order: which residues/order to plot; defaults to
        common_accepted_residues(all_results) restricted to this gamma's
        replicas.

    Note: unlike the original version of this plot, v_cpmg / R_exp /
    R_exp_err / R_theo_fit are pulled directly from
    result.significant_accepted[name].datasets[d] -- there's no need to
    look residues back up by index in a separate, un-filtered residues
    array; that information is already carried on the result.
    """
    replicas = list(all_results[gamma].keys())
    ref_result = all_results[gamma][replicas[0]]

    if residue_order is None:
        residue_order = common_accepted_residues({gamma: all_results[gamma]})

    if len(residue_order) > n_rows * n_cols:
        raise ValueError(
            f"{len(residue_order)} residues but the grid only has "
            f"{n_rows * n_cols} panels -- increase n_rows/n_cols."
        )

    d_index = ref_result.dataset_names.index(dataset_name)

    # scaled theoretical curves for every replica, aligned by residue name:
    # curves_by_residue[name] -> list of 1D arrays, one per replica
    curves_by_residue: Dict[str, List[np.ndarray]] = {name: [] for name in residue_order}
    for r in replicas:
        res_r = all_results[gamma][r]
        name_to_curve = dict(zip(res_r.accepted_residue_names, res_r.r_theo_scaled[dataset_name]))
        for name in residue_order:
            curves_by_residue[name].append(np.asarray(name_to_curve[name], dtype=float))

    fig, axs = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=300)
    axs = axs.flatten()
    int_formatter = FuncFormatter(lambda x, pos: f"{int(x):d}")

    plot_idx = 0
    for idx, name in enumerate(residue_order):
        ds_result = ref_result.significant_accepted[name].datasets[d_index]
        v = ds_result.v_cpmg
        exp = ds_result.R_exp
        exp_err = ds_result.R_exp_err
        fit = ds_result.R_theo_fit

        curves = np.stack(curves_by_residue[name])  # (n_replicas, n_points)
        tmean = curves.mean(axis=0) + theo_shift
        tstd = curves.std(axis=0)

        if not (len(v) == len(exp) == len(exp_err) == len(tmean) == len(tstd) == len(fit)):
            raise ValueError(
                f"{name}: length mismatch (v={len(v)}, exp={len(exp)}, "
                f"err={len(exp_err)}, theo={len(tmean)}, fit={len(fit)})"
            )

        ax = axs[plot_idx]

        ax.errorbar(
            v, exp, yerr=exp_err, fmt='o', markersize=3, markerfacecolor='white',
            markeredgewidth=1, markeredgecolor='black', ecolor='gray', elinewidth=1,
            capsize=2, alpha=0.9, label='Experiment',
        )
        ax.fill_between(v, tmean - tstd, tmean + tstd, color=ORANGE, alpha=0.2, linewidth=0)
        ax.plot(
            v, tmean, color=ORANGE, linewidth=2, label='LD',
            path_effects=[pe.Stroke(linewidth=3, foreground='0.2'), pe.Normal()],
        )
        ax.plot(v, fit, color='k', linewidth=2, label='Fit')

        ax.set_title(name, fontsize=12)
        ax.set_xticks([250, 500, 750, 1000])
        ax.tick_params(axis='x', labelsize=8)
        ax.tick_params(axis='y', labelsize=8)
        ax.yaxis.set_major_formatter(int_formatter)

        if chi2_res_mean is not None:
            chi2res = chi2_res_mean[gamma][idx]
            tx, ty = (0.08, 0.10) if plot_idx == 0 else (0.55, 0.85)
            ax.text(tx, ty, rf'$\chi^2_{{res}} = {chi2res:.2f}$', transform=ax.transAxes, fontsize=8)

        plot_idx += 1

    for k in range(plot_idx, len(axs)):
        fig.delaxes(axs[k])

    # axis labels centred on the whole figure, so they work for any grid shape (they used to sit at fixed
    # positions chosen for a 10 x 10 grid)
    fig.supxlabel(r"$\mathregular{\nu}_{\mathregular{CPMG}}\;(\mathregular{Hz})$", fontsize=15, y=0.0)
    fig.supylabel(r"R$^{\mathregular{ex}}_{\mathregular{CPMG}}\;(\mathregular{s}^{-1})$", fontsize=15, x=0.0)

    legend_ax = axs[0]
    handles, labels = legend_ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    legend_ax.legend(by_label.values(), by_label.keys(), fontsize=7.5, frameon=False, loc="upper right")

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path or f"residue_overlay_{dataset_name}_gamma{gamma}.pdf")
    plt.show()
    return fig, axs


def plot_chi2(chi2_mean, chi2_std, chi2_raw, save_fig=False, save_path="chi2_total.pdf"):
    """
    chi2_mean, chi2_std: {gamma: float}, e.g. from
        chi2_by_gr = extract_over_grid(all_results, lambda r: total_chi2(r, datasets=datasets))
        chi2_mean, chi2_std = mean_std_over_replicas(chi2_by_gr)
    chi2_raw: {gamma: {replica: float}} -- the un-averaged per-replica values
        (chi2_by_gr above), plotted as a grey background scatter.
    """
    fig, ax = create_fig_42()

    keys = sorted(chi2_mean.keys())
    x = np.array(keys)
    y = np.array([chi2_mean[a] for a in keys])

    ax.scatter(x, y, s=80, color=PURPLE, edgecolor="0.15", linewidth=0.9, zorder=2)

    for a in keys:
        vals = np.array(list(chi2_raw[a].values()))
        ax.scatter(
            np.full(len(vals), a), vals, s=40, alpha=0.7, color='gray',
            edgecolor='black', linewidth=0.5, zorder=1,
        )

    apply_style(ax, xlabel=x_label(), ylabel=r'$\mathregular{\chi^{2}}$')
    ax.grid(alpha=0.15)
    apply_legend(ax, show=False)

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_global_gamma_trend(a_global_mean, a_global_std, save_fig=False, save_path="global_gamma_trend.pdf"):
    """
    a_global_mean, a_global_std: {gamma: float}, e.g. from
        alpha_by_gr = extract_over_grid(all_results, lambda r: r.alpha_global)
        a_global_mean, a_global_std = mean_std_over_replicas(alpha_by_gr)
    """
    fig, ax = create_fig()

    x = np.array(sorted(a_global_mean.keys()))
    y = np.array([a_global_mean[k] for k in x])
    y_err = np.array([a_global_std[k] for k in x])

    ax.scatter(x, y, s=50, color=PURPLE, edgecolor="0.15", linewidth=0.8, zorder=3)
    ax.errorbar(x, y, yerr=y_err, fmt='o', ecolor='0.3', elinewidth=1, capsize=2, zorder=2)

    apply_style(ax, xlabel=x_label(), ylabel=r"$\mathregular{\alpha}$")
    ax.tick_params(axis='x', pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.margins(y=0.1)
    ax.grid(alpha=0.15)
    apply_legend(ax, show=False)

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_residue_gamma_overlay(
    residue_order, beta_mean, beta_std, gammas, dataset_name="",
    save_fig=False, save_path="residue_gamma_overlay.pdf",
):
    """
    residue_order: from common_accepted_residues(all_results) -- NOT a
        residue list taken from a single gamma, since accepted sets can
        differ across gammas (see module docstring).
    beta_mean, beta_std: {gamma: array aligned to residue_order}, e.g.
        beta_by_gr = aligned_per_residue_over_grid(
            all_results, residue_order, lambda r: r.beta_per_residue[dataset_name]
        )
        beta_mean, beta_std = mean_std_over_replicas(beta_by_gr)
    """
    fig, ax = create_fig_42()

    x = np.arange(len(residue_order))
    gammas = np.array(sorted(gammas))
    norm = Normalize(vmin=gammas.min(), vmax=gammas.max())
    cmap = plt.get_cmap(CMAP_DIV)

    for g in gammas:
        color = cmap(norm(g))
        y = np.asarray(beta_mean[g])
        yerr = np.asarray(beta_std[g])

        outlined_line(ax, x, y, color=color, alpha=0.85)
        ax.scatter(x, y, s=20, color=color, edgecolor="0.15", linewidth=0.6, zorder=3)
        ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor='0.8', elinewidth=1, capsize=2, alpha=0.9, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(residue_order)
    ax.tick_params(axis='x', rotation=45)

    ylabel = r"$\mathregular{R}_{2,\mathregular{intrinsic}}$" + (f" ({dataset_name})" if dataset_name else "")
    apply_style(ax, ylabel=ylabel)
    ax.grid(alpha=0.15)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(x_label(), fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_ticks(np.arange(gammas.min(), gammas.max() + 0.5, 0.5))

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_chi2_residues(
    chi2_res_mean, chi2_res_std, chi2_res_raw, residue_order,
    save_fig=False, save_path="chi2_residues.pdf", ncols=6,
):
    """
    residue_order: from common_accepted_residues(all_results).
    chi2_res_mean, chi2_res_std: {gamma: array aligned to residue_order}.
    chi2_res_raw: {gamma: {replica: array aligned to residue_order}} -- the
        un-averaged values, from aligned_per_residue_over_grid directly
        (before calling mean_std_over_replicas), plotted as grey background
        scatter.
    ncols: panels per row (never more columns than residues, so a handful of
        residues doesn't leave the figure mostly empty).

    Every panel has its OWN y scale, so every panel keeps its y tick numbers.
    Only the gamma axis is decluttered: gamma tick numbers and the gamma label
    appear on the bottom-most panel of each column (which, when the last row is
    only partly filled, includes panels in the row above it).
    """
    keys = sorted(chi2_res_mean.keys())
    n_residues = len(residue_order)

    ncols = max(1, min(ncols, n_residues))
    nrows = int(np.ceil(n_residues / ncols))
    panel_figsize = (4, 2)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_figsize[0] * ncols, panel_figsize[1] * nrows), dpi=300,
        squeeze=False,
    )
    axes = axes.flatten()

    for i in range(n_residues):
        ax = axes[i]
        row, col = divmod(i, ncols)
        x = np.array(keys)
        y = np.array([chi2_res_mean[a][i] for a in keys])
        n_replicas_by_gamma = {a: len(chi2_res_raw[a]) for a in keys}
        yerr = np.array([
            chi2_res_std[a][i] / np.sqrt(max(n_replicas_by_gamma[a], 1)) for a in keys
        ])

        for a in keys:
            vals = np.array([v[i] for v in chi2_res_raw[a].values()])
            ax.scatter(
                np.full(len(vals), a), vals, s=25, alpha=0.5, color='gray',
                edgecolor='black', linewidth=0.4, zorder=1,
            )

        ax.scatter(x, y, s=45, color=PURPLE, edgecolor="0.15", linewidth=0.8, zorder=3)
        ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor='0.3', elinewidth=1, capsize=2, zorder=2)

        # ylim must cover the raw per-replica scatter too, not just the mean
        # points -- otherwise replica spread gets clipped off at the panel edges
        raw_vals = np.concatenate([np.array([v[i] for v in chi2_res_raw[a].values()]) for a in keys])
        all_panel_vals = np.concatenate([y, raw_vals])
        finite_y = all_panel_vals[np.isfinite(all_panel_vals)]
        if len(finite_y):
            pad = max(0.15 * (finite_y.max() - finite_y.min()), 0.5)
            ax.set_ylim(finite_y.min() - pad, finite_y.max() + pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

        # a panel is "bottom" if no panel is drawn below it (the last row is
        # usually only partly filled)
        is_bottom = (i + ncols) >= n_residues
        apply_style(
            ax,
            xlabel=x_label() if is_bottom else None,
            ylabel=r'$\chi^{2}_{res}$' if col == 0 else None,
        )
        # set AFTER apply_style (which resets tick label size). y numbers stay on for
        # EVERY panel because each panel has its own y scale.
        ax.tick_params(axis='both', which='major', labelsize=9)
        ax.tick_params(axis='y', labelleft=True)
        ax.tick_params(axis='x', labelbottom=is_bottom)

        ax.set_title(residue_order[i], fontsize=10, pad=3)
        ax.grid(alpha=0.15)

    for j in range(n_residues, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return fig, axes