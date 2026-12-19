"""All standard figures from the config: `python -m cpmgld prescreen` and `python -m cpmgld plot`."""
from __future__ import annotations

import os
import warnings
from typing import List

import numpy as np
import matplotlib.pyplot as plt

from ..compare import crossval as cx
from ..sim import pipeline
from ..compare.metrics import (aligned_per_residue_over_grid, chi2_per_residue, common_accepted_residues,
                               extract_over_grid, mean_std_over_replicas, total_chi2)
from . import crossval as cxp
from . import fits, prescreen as psp
from .acf_diagnostics import plot_acf_fit_grid
from .style import figure_path, save_other_formats, savefig, set_x_axis, x_name


_FOLDERS = (("residue_acceptance", "prescreen"), ("crossval_", "crossval"), ("overlay_", "overlays"), ("acf_fit_", "overlays"))


def _path(cfg, name: str) -> str:
    """figures/prescreen, figures/fit (chi2, alpha, intrinsic R2), figures/overlays (residue grids, ACF fits), figures/crossval."""
    folder = next((f for prefix, f in _FOLDERS if name.startswith(prefix)), "fit")
    return figure_path(cfg.plot.figures_dir, folder, name, cfg.plot.format)


def _save_all_open(cfg, path):
    """The plotting functions save the main format themselves; also save the others, then close."""
    for num in plt.get_fignums():
        save_other_formats(plt.figure(num), path, cfg.plot.format)
    plt.close("all")


def _nearest(keys, value):
    keys = list(keys)
    k = min(keys, key=lambda g: abs(g - value))
    if abs(k - value) > 1e-9:
        raise KeyError(f"{x_name()} {value} not in the results; available: {sorted(keys)}")
    return k


def make_prescreen_figures(cfg, scan) -> List[str]:
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = _path(cfg, "residue_acceptance"); psp.plot_residue_acceptance(scan, save_fig=True, save_path=p); out.append(p)
        _save_all_open(cfg, p)
        p = _path(cfg, "residue_acceptance_grid")
        psp.plot_residue_acceptance_grid(scan, selected_alpha=cfg.experiment.beta_value_cutoff, save_fig=True, save_path=p)
        out.append(p); _save_all_open(cfg, p)
    return out


def make_rex_figures(cfg, rows) -> List[str]:
    p = _path(cfg, "residue_acceptance_rex")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        psp.plot_rex_selection(rows, [d.name for d in cfg.experiment.datasets], cfg.experiment.rex_sigma, cfg.experiment.rex_min,
                               save_fig=True, save_path=p)
        _save_all_open(cfg, p)
    return [p]


def make_fit_figures(cfg, fit) -> List[str]:
    set_x_axis(cfg.plot.x_name, cfg.plot.x_label)
    xn = x_name()
    res, names = fit.results, fit.dataset_names
    gammas = sorted(res)
    order = common_accepted_residues(res)
    out: List[str] = []

    def done(p):
        out.append(p); _save_all_open(cfg, p)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        chi2_by = extract_over_grid(res, lambda r: total_chi2(r))
        m, s = mean_std_over_replicas(chi2_by)
        fits.plot_chi2(m, s, chi2_by, save_fig=True, save_path=_path(cfg, "chi2_total")); done(_path(cfg, "chi2_total"))

        alpha_by = extract_over_grid(res, lambda r: r.alpha_global)
        m, s = mean_std_over_replicas(alpha_by)
        fits.plot_global_gamma_trend(m, s, save_fig=True, save_path=_path(cfg, f"alpha_vs_{xn}")); done(_path(cfg, f"alpha_vs_{xn}"))

        chi2res_by = aligned_per_residue_over_grid(res, order, lambda r: chi2_per_residue(r))
        m, s = mean_std_over_replicas(chi2res_by)
        fits.plot_chi2_residues(m, s, chi2res_by, order, save_fig=True, save_path=_path(cfg, "chi2_residues")); done(_path(cfg, "chi2_residues"))

        for name in names:
            beta_by = aligned_per_residue_over_grid(res, order, lambda r, n=name: r.beta_per_residue[n])
            m, s = mean_std_over_replicas(beta_by)
            p = _path(cfg, f"r2_intrinsic_{name}")
            fits.plot_residue_gamma_overlay(order, m, s, gammas, dataset_name=name, save_fig=True, save_path=p); done(p)

        overlay_gammas = [_nearest(res, g) for g in (cfg.plot.overlay_x or cfg.plot.overlay_gammas)] or [gammas[0]]
        ncols = cfg.plot.overlay_ncols
        nrows = int(np.ceil(len(order) / ncols))
        for g in overlay_gammas:
            for name in names:
                c_by = aligned_per_residue_over_grid(res, order, lambda r, n=name: chi2_per_residue(r, datasets=[n]))
                c_mean, _ = mean_std_over_replicas(c_by)
                p = _path(cfg, f"overlay_{name}_{xn}{g:g}")
                fits.plot_residue_overlays(res, g, name, chi2_res_mean=c_mean, residue_order=order,
                                           n_rows=nrows, n_cols=ncols,
                                           figsize=(cfg.plot.overlay_panel_size[0] * ncols, cfg.plot.overlay_panel_size[1] * nrows),
                                           save_fig=True, save_path=p); done(p)

        system = next(sy for sy in cfg.systems if sy.name == fit.system)
        for g in overlay_gammas:
            for rep in sorted(res[g]):                      # one figure per replica
                for name in names:
                    tauaxis = pipeline.load_tauaxis(cfg, system, fit.labels[g], name, rep)
                    fig, _ = plot_acf_fit_grid(res[g][rep], name, tauaxis, ncols=5)
                    p = _path(cfg, f"acf_fit_{name}_{xn}{g:g}_rep{rep}"); savefig(fig, p); done(p)

        if len(names) >= 2:
            ind = cx.fit_individual_over_grid(res)
            cv = cx.cross_validate_alpha_over_grid(res, ind)
            p = _path(cfg, "crossval_alpha"); cxp.plot_alpha_comparison(cx.alpha_comparison(res, ind), save_fig=True, save_path=p); done(p)
            p = _path(cfg, "crossval_chi2_reduced"); cxp.plot_alpha_cross_validation(cv, save_fig=True, save_path=p); done(p)
            p = _path(cfg, "crossval_chi2_delta"); cxp.plot_alpha_cross_validation(cv, quantity="delta", save_fig=True, save_path=p); done(p)
            for name in names:
                p = _path(cfg, f"crossval_residues_{name}")
                cxp.plot_alpha_cross_validation_residues(cv, name, save_fig=True, save_path=p); done(p)
                for g in overlay_gammas:
                    p = _path(cfg, f"crossval_overlay_{name}_{xn}{g:g}")
                    cxp.plot_residue_overlays_cv(res, cv, g, name, ncols=ncols, save_fig=True, save_path=p); done(p)
    return out