"""Simulation side (no experimental data):
    python -m cpmgld jobs      config.py        list every job (system x perturbation x replica)
    python -m cpmgld fes       config.py        plot every system's perturbed FES (check this before running long runs)
    python -m cpmgld run       config.py        run all jobs (run.n_jobs in parallel; --n-jobs N overrides it)
    python -m cpmgld run       config.py --task K   run only job K (e.g. K=$SLURM_ARRAY_TASK_ID)
    python -m cpmgld check     config.py        check if each LD run is converged to the given FES -> figures

    Comparison with experiment ([experiment] section of the config):
    python -m cpmgld prescreen config.py       beta-value cutoff scan -> figures
    python -m cpmgld fit       config.py       F-test, ACF fit, global alpha/betas for every perturbation and replica -> fit.out
    python -m cpmgld plot      config.py       all figures from the saved fit (incl. ACF fits of the accepted residues)"""
import argparse
import os

import numpy as np

from .config import load_config
from .sim.pipeline import build_fes, job_dir, list_jobs, run_job


def _cmd_jobs(cfg):
    for j in list_jobs(cfg):
        print(j.index, cfg.systems[j.system].name, os.path.relpath(job_dir(cfg, j), cfg.run.out_dir), "rep", j.replica)


def _cmd_fes(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(cfg.run.out_dir, exist_ok=True)
    jobs = [j for j in list_jobs(cfg) if j.replica == 0]
    for si, s in enumerate(cfg.systems):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
        from .sim.fes import load_fes
        rc, F = load_fes(s.fes)
        ax.plot(rc, F, "k", lw=2, label="unperturbed")
        for j in [j for j in jobs if j.system == si]:
            rc2, F2, label = build_fes(cfg, j)
            ax.plot(rc2, F2, lw=1.2, label=label)
        ax.set_xlabel("reaction coordinate"); ax.set_ylabel("F"); ax.legend(frameon=False, fontsize=7)
        from .plot.style import formats_of
        fig.tight_layout()
        for ext in formats_of(cfg.plot.format):
            path = os.path.join(cfg.run.out_dir, f"fes_{s.name}.{ext}")
            fig.savefig(path); print("saved", path)
        plt.close(fig)


def _cmd_run(cfg, task):
    jobs = list_jobs(cfg)
    if task is not None:
        run_job(cfg, jobs[task])
        return
    if cfg.run.n_jobs == 1:
        for j in jobs:
            run_job(cfg, j)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=cfg.run.n_jobs, verbose=5)(delayed(run_job)(cfg, j) for j in jobs)


def _cmd_check(cfg):
    from .plot import checks
    for p in checks.fes_check(cfg):
        print("saved", p)

# TODO: still in development
def _cmd_prescreen_rex(cfg):
    from .compare.run import run_rex_prescreen
    from .plot.report import make_rex_figures
    rows = run_rex_prescreen(cfg)
    names = [d.name for d in cfg.experiment.datasets]
    e = cfg.experiment
    print(f"selection by dispersion: Rex > {e.rex_sigma:g} * error and Rex > {e.rex_min:g}"
          f"({len(rows)} residues have data in all of {names})")
    print("residue  " + "  ".join(f"{n}: Rex +/- error" for n in names) + "  accepted")
    for res, vals, ok in rows:
        print(f"{res:>7}  " + "  ".join(f"{r:8.1f} +/- {s:5.1f}" for r, s in vals) + f"  {'yes' if ok else 'no'}")
    print(f"{sum(ok for _, _, ok in rows)} residues accepted")
    for p in make_rex_figures(cfg, rows):
        print("saved", p)


def _cmd_prescreen(cfg):
    from .compare.run import run_prescreen
    from .plot.report import make_prescreen_figures
    if cfg.experiment.selection == "rex":
        return _cmd_prescreen_rex(cfg)
    scan = run_prescreen(cfg)
    for n_a, a, acc in zip(scan.n_accepted, scan.alphas, scan.accepted_by_alpha):
        print(f"cutoff {a:.3g}: {n_a} residues accepted")
    for p in make_prescreen_figures(cfg, scan):
        print("saved", p)


def _cmd_fit(cfg):
    from .compare.run import run_fit, save_fit
    fit = run_fit(cfg)
    save_fit(fit, cfg.fit.out)
    print("saved", cfg.fit.out)


def _cmd_plot(cfg):
    from .compare.run import load_fit
    from .plot.report import make_fit_figures
    for p in make_fit_figures(cfg, load_fit(cfg.fit.out)):
        print("saved", p)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cpmgld")
    p.add_argument("command", choices=["jobs", "fes", "run", "check", "prescreen", "fit", "plot"])
    p.add_argument("config")
    p.add_argument("--task", type=int, default=None, help="run only this job index")
    p.add_argument("--n-jobs", type=int, default=None, help="jobs in parallel for `run` (overrides run.n_jobs)")
    a = p.parse_args(argv)
    if a.command in ("fes", "check", "prescreen", "plot"):
        import matplotlib
        matplotlib.use("Agg")                      # figures go to files
    cfg = load_config(a.config)
    if a.n_jobs is not None:
        cfg.run.n_jobs = a.n_jobs
    {"jobs": lambda: _cmd_jobs(cfg), "fes": lambda: _cmd_fes(cfg), "run": lambda: _cmd_run(cfg, a.task),
     "check": lambda: _cmd_check(cfg), "prescreen": lambda: _cmd_prescreen(cfg), "fit": lambda: _cmd_fit(cfg), "plot": lambda: _cmd_plot(cfg)}[a.command]()


if __name__ == "__main__":
    main()
