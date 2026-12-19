"""Figures for the beta-value cutoff scan (the numbers come from cpmgld.compare.prescreen)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..compare.prescreen import FTestScanResult
from .style import create_fig, apply_style, apply_legend, outlined_line, savefig


def plot_residue_acceptance(scan: FTestScanResult, save_fig: bool = False, save_path: str = "residue_acceptance.pdf"):
    """
    Number of accepted/rejected residues as a function of the F-test
    significance cutoff (alpha), on a log-x scale.
    """
    fig, ax = create_fig()

    order = np.argsort(scan.alphas)  # outlined_line/plot connects points in array order -- must be sorted
    x = scan.alphas[order]
    y_accept = scan.n_accepted[order]
    y_reject = scan.n_rejected[order]

    outlined_line(ax, x, y_accept, color="#7A1180")
    ax.scatter(x, y_accept, s=50, color="#7A1180", edgecolor="0.15", linewidth=0.8, zorder=3, label="Accepted")

    outlined_line(ax, x, y_reject, color="gray")
    ax.scatter(x, y_reject, s=50, color="gray", edgecolor="black", linewidth=0.8, zorder=3, label="Rejected")

    ax.set_xscale('log')
    apply_style(ax, xlabel=r"$\mathregular{\beta}$-value cutoff", ylabel="#Residues")
    ax.grid(alpha=0.15)
    apply_legend(ax, show=True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 7, 10]))

    plt.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_residue_acceptance_grid(
    scan: FTestScanResult,
    selected_alpha: float = 1e-6,
    save_fig: bool = False,
    save_path: str = "residues_alpha_grid.pdf",
):
    """
    Per-residue accepted/rejected status at every alpha cutoff scanned --
    ALL residues you passed in are shown on the x-axis (not just the ones
    with usable data), alpha cutoff on the (log, inverted) y-axis, so
    stricter cutoffs are toward the top. A horizontal dashed line marks
    `selected_alpha`, whichever value you settle on for the real run.

    Residues excluded during filtering (missing/inconsistent data in at
    least one dataset -- scan.residues_missing) never appear in
    accepted_by_alpha/rejected_by_alpha for any alpha, so without this they
    would just be silently absent from the plot with no indication they
    exist at all. They're now shown as a shaded "No data" column spanning
    the full alpha range, with their x-axis label colored to match, so a
    residue with no data reads differently from one that was tested and
    simply never passed.

    (Renamed from your original plot_residue_vs_gamma -- this plots against
    the F-test's alpha significance cutoff, not the gamma perturbation used
    elsewhere in the pipeline; keeping the old name risked confusing the two.)
    """
    residue_order = scan.residues_all
    residue_to_x = {residue: i for i, residue in enumerate(residue_order)}
    missing_set = set(scan.residues_missing)

    fig, ax = plt.subplots(figsize=(36, 8), dpi=300)

    # "no data" column, drawn first so accepted/rejected points sit on top
    for name in scan.residues_missing:
        x = residue_to_x[name]
        ax.axvspan(x - 0.5, x + 0.5, color="#c0392b", alpha=0.08, zorder=0, linewidth=0)

    for a, accepted, rejected in zip(scan.alphas, scan.accepted_by_alpha, scan.rejected_by_alpha):
        accepted_x = [residue_to_x[r] for r in accepted if r in residue_to_x]
        rejected_x = [residue_to_x[r] for r in rejected if r in residue_to_x]

        ax.scatter(accepted_x, [a] * len(accepted_x), s=35, color="#7A1180",
                   edgecolor="0.15", linewidth=0.5, zorder=3)
        ax.scatter(rejected_x, [a] * len(rejected_x), s=35, color="0.6",
                   edgecolor="0.15", linewidth=0.5, zorder=2)

    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlim(-1, len(residue_order))
    ax.set_xticks(np.arange(len(residue_order)))
    ax.set_xticklabels(residue_order, rotation=90, ha="center", va="top", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=16, pad=7)
    for i, label in enumerate(ax.get_xticklabels()):
        if residue_order[i] in missing_set:
            label.set_color("#c0392b")
    ax.set_xlabel("Residue", fontsize=16, labelpad=18)
    ax.set_ylabel(r"$\mathregular{\beta}$-value cutoff", fontsize=16, labelpad=6)
    ax.grid(alpha=0.15, axis="y")
    ax.axhline(selected_alpha, color="0.3", linestyle="--", linewidth=1.2)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7A1180",
               markeredgecolor="0.15", markersize=7, label="Accepted"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.6",
               markeredgecolor="0.15", markersize=7, label="Rejected"),
        Line2D([0], [0], color="0.3", linestyle="--", linewidth=1.2, label="Selected cutoff"),
    ]
    if scan.residues_missing:
        from matplotlib.patches import Patch
        legend_handles.append(Patch(facecolor="#c0392b", alpha=0.25, label="No data"))
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.16),
              ncol=len(legend_handles), frameon=False, fontsize=14)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.38, top=0.80)

    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return ax


def plot_rex_selection(rows, dataset_names, sigma_factor=1.65, rex_min=5.0, save_fig=False, save_path="rex_selection.pdf"):
    """Rex = R2eff(lowest v) - R2eff(highest v) of every residue with data, per dataset, with its error; the accepted
    residues (Rex > sigma_factor * error and Rex > rex_min in every dataset) are filled, the others open."""
    x = np.array([float(r[0]) if str(r[0]).lstrip("-").isdigit() else i for i, r in enumerate(rows)])
    fig, axs = plt.subplots(len(dataset_names), 1, figsize=(9, 2.6 * len(dataset_names) + 0.6), squeeze=False, sharex=True)
    for d, (ax, name) in enumerate(zip(axs[:, 0], dataset_names)):
        rex = np.array([r[1][d][0] for r in rows]); sig = np.array([r[1][d][1] for r in rows])
        ok = np.array([r[2] for r in rows])
        for sel, fill in ((ok, True), (~ok, False)):
            ax.errorbar(x[sel], rex[sel], sig[sel], fmt="o", ms=4, mfc=None if fill else "white", color="C0" if fill else "C1",
                        label="accepted" if fill else "rejected", lw=0.8)
        ax.axhline(rex_min, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(f"{name}: Rex (1/s)")
    axs[0, 0].legend(frameon=False, fontsize=7, title=f"Rex > {sigma_factor:g} sigma and > {rex_min:g}", title_fontsize=7)
    axs[-1, 0].set_xlabel("residue")
    fig.tight_layout()
    if save_fig:
        savefig(fig, save_path)
    plt.show()
    return fig