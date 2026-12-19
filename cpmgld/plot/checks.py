"""Intermediate check, drawn from simulation output only (no experimental data):
  fes_check  - is each LD run converged to the FES it was given?  (F_est = -kT ln p vs F, whole run and its two halves)"""
import os

import numpy as np
import matplotlib.pyplot as plt

from ..sim import pipeline
from ..sim.checks import fes_convergence
from .style import savefig, figure_path, save_other_formats


def _groups(cfg):
    """{(system index, perturbation index): [jobs]} for the jobs that have output."""
    g = {}
    for j in pipeline.list_jobs(cfg):
        g.setdefault((j.system, j.perturbation), []).append(j)
    return g


def _out(cfg, name):
    return figure_path(cfg.plot.figures_dir, "check", name, cfg.plot.format)


def plot_fes_convergence(trajectories, rc, F, beta, title=None):
    """Is a trajectory sampling the FES it was run on?  trajectories: {name: 1D array of the reaction coordinate}
    (e.g. {"rep 0": q0, "rep 1": q1}, or just {"old run": q}); rc, F: the FES grid and values; beta: 1/kT.
    Top: the input FES (black) and the FES estimated from each trajectory. Bottom: estimate minus input, in kT, for the
    first and second half of each trajectory. Prints and returns (fig, {name: numbers from fes_convergence})."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(rc, F, "k", lw=2.5, label="input FES", zorder=5)
    results = {}
    for name, q in trajectories.items():
        r = results[name] = fes_convergence(q, rc, F, beta)
        ax.plot(rc, r["all"], lw=1.2, label=f"{name}: max |dF| = {r['max_dF_kT_all']:.2f} kT")
        for half, ls in (("first_half", ":"), ("second_half", "--")):
            ax2.plot(rc, (r[half] - F) * beta, ls, lw=1, label=f"{name} {half.replace('_', ' ')}")
        print(f"{title or ''} {name}: max |F_est - F| = {r['max_dF_kT_all']:.2f} kT "
              f"(halves: {r['max_dF_kT_first_half']:.2f}, {r['max_dF_kT_second_half']:.2f})".strip())
    ax.set_ylabel("F"); ax.legend(frameon=False, fontsize=7)
    if title:
        ax.set_title(title)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel(r"$F_{est}-F$  (kT)"); ax2.set_xlabel("reaction coordinate"); ax2.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    return fig, results


def fes_check(cfg):
    paths = []
    for (si, pi), jobs in _groups(cfg).items():
        have = [j for j in jobs if os.path.exists(pipeline.traj_path(cfg, j))]
        if not have:
            continue
        rc, F, label = pipeline.build_fes(cfg, have[0])
        trajs = {f"rep {j.replica}": np.load(pipeline.traj_path(cfg, j), mmap_mode="r")
                 for j in have}
        name = cfg.systems[si].name
        fig, _ = plot_fes_convergence(trajs, rc, F, cfg.ld.beta, title=f"{name} / {label}")
        paths.append(_out(cfg, f"check_fes_{name}_{label}"))
        savefig(fig, paths[-1]); save_other_formats(fig, paths[-1], cfg.plot.format); plt.close(fig)
    return paths
