"""Plot style helpers (your own create_fig / apply_style / ... unchanged) and savefig."""
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


# ---- look of Nature Communications 2026, s41467-026-73067-3 (Streit et al.) ----------------
# small sans-serif text, thin full box with inward ticks, light dashed grid, bold lowercase
# panel letters, orange/purple data colours, frameless legends, blue-green sequential map.
ORANGE = "#F5A31A"
PURPLE = "#7A1180"
BLUE = "#2A6FBB"
GREY = "0.6"
CMAP_SEQ = "GnBu_r"      # free energy: dark blue = low, light green/white = high
CMAP_DIV = "RdBu_r"      # differences / perturbation strength

FIGSIZE = (3.5, 2.3)     # ~ one journal column (89 mm); use FIGSIZE_2 for a slightly wider panel
FIGSIZE_2 = (3.9, 2.3)


def use_paper_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 8,
        "axes.linewidth": 0.6,
        "axes.labelpad": 2,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "axes.grid": True,
        "grid.color": "0.8", "grid.linestyle": "--", "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "errorbar.capsize": 2,
        "legend.frameon": False, "legend.fontsize": 7,
        "legend.handlelength": 1.5, "legend.labelspacing": 0.3,
        "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,     # editable text in Illustrator/Inkscape
        "mathtext.default": "regular",
    })


use_paper_style()


def create_fig():
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=300)
    return fig, ax


def create_fig_42():
    fig, ax = plt.subplots(figsize=FIGSIZE_2, dpi=300)
    return fig, ax


def apply_style(ax, title=None, xlabel=None, ylabel=None):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.minorticks_on()
    ax.grid(True, which="major")
    ax.grid(False, which="minor")


def panel_label(ax, letter, dx=-0.22, dy=1.04):
    """Bold lowercase panel letter above the top-left corner, like the paper: panel_label(ax, 'a')."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left")


def apply_legend(ax, show=False, **kwargs):
    if show:
        ax.legend(frameon=False, **kwargs)
    else:
        ax.legend([], [], frameon=False)


def outlined_line(ax, x, y, **kwargs):
    """Plain line now (the dark outline is not used in the paper style)."""
    kwargs.setdefault("linewidth", 1.4)
    ax.plot(x, y, **kwargs)


def savefig(fig_or_ax, path, dpi=300, transparent=False, bbox_inches="tight"):
    """
    Save any figure/axes returned by the functions below (or any matplotlib
    figure/axes), with consistent settings. Accepts either a Figure or an
    Axes -- these plotting functions return one or the other depending on
    the function (plot_chi2/plot_global_gamma_trend/plot_residue_gamma_overlay
    return an Axes; plot_residue_overlays/plot_chi2_residues return
    (fig, axes)) -- so you don't need to remember which and dig out
    .figure yourself:

        ax = ca.plot_chi2(chi2_mean, chi2_std, chi2_by_gr)
        ca.savefig(ax, "chi2_total.pdf")

        fig, axes = ca.plot_chi2_residues(chi2res_mean, chi2res_std, chi2res_by_gr, residue_order)
        ca.savefig(fig, "chi2_residues.pdf")

    This also means you can look at a plot first and only save the ones you
    actually want, rather than deciding save_fig=True/False before you've
    seen it.
    """
    fig = fig_or_ax.figure if hasattr(fig_or_ax, "figure") else fig_or_ax
    fig.savefig(path, dpi=dpi, transparent=transparent, bbox_inches=bbox_inches)


def formats_of(fmt):
    """Plot.format is one format or a list of them -> list (the first is the main one)."""
    return [fmt] if isinstance(fmt, str) else list(fmt)


def figure_path(figures_dir, folder, name, fmt):
    """<figures_dir>/<folder>/<name>.<first format>; the folder is created."""
    import os
    d = os.path.join(figures_dir, folder)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{name}.{formats_of(fmt)[0]}")


def save_other_formats(fig_or_ax, path, fmt):
    """Also save the figure in the remaining formats of Plot.format (same name, other extension)."""
    import os
    base = os.path.splitext(path)[0]
    for f in formats_of(fmt)[1:]:
        savefig(fig_or_ax, f"{base}.{f}")


# What the perturbation axis ("gamma" by default) is called on plots; set from Plot.x_name / Plot.x_label.
_X = {"name": "gamma", "label": r"$\mathregular{\gamma}$"}


def set_x_axis(name="gamma", label=None):
    _X["name"] = name
    _X["label"] = label or (r"$\mathregular{\gamma}$" if name == "gamma" else name)


def x_name():
    return _X["name"]


def x_label():
    return _X["label"]