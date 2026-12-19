"""Simulation pipeline. Run LD -> Map Chemical shift -> Compute ACFs"""
from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import asdict
from typing import List, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline

from . import fes as fes_mod
from . import ld as ld_mod
from ..config import Config
from ..registry import resolve


class Job(NamedTuple):
    index: int
    system: int
    perturbation: int
    replica: int


def list_jobs(cfg: Config) -> List[Job]:
    jobs = []
    for si, s in enumerate(cfg.systems):
        for pi in range(len(s.perturbations)):
            for r in range(cfg.run.replicas):
                jobs.append(Job(len(jobs), si, pi, r))
    return jobs


def job_dir(cfg: Config, job: Job) -> str:
    s = cfg.systems[job.system]
    return os.path.join(cfg.run.out_dir, s.name, fes_mod.perturbation_label(s.perturbations[job.perturbation]))


def _fill(template, system, label, **kw):
    return template.format(label=label, system=system.name, **kw)


def acf_file(cfg: Config, system, label: str, nucleus: str, replica: int) -> str:
    """Where the ACF file of (system, perturbation label, nucleus, replica) is: the nucleus' `acf_file` template if it has
    one (e.g. your existing files)."""
    n = next(n for n in system.nuclei if n.name == nucleus)
    if n.acf_file:
        return _fill(n.acf_file, system, label, replica=replica, nucleus=nucleus)
    return os.path.join(cfg.run.out_dir, system.name, label, f"ACF_{nucleus}_{replica}.npz")


def traj_file(cfg: Config, system, label: str, replica: int) -> str:
    """Where the LD trajectory is: the system's `traj_file` template if it has one, else .../q_traj_<replica>.npy."""
    if system.traj_file:
        return _fill(system.traj_file, system, label, replica=replica)
    return os.path.join(cfg.run.out_dir, system.name, label, f"q_traj_{replica}.npy")


def _label(cfg: Config, job: Job) -> str:
    return fes_mod.perturbation_label(cfg.systems[job.system].perturbations[job.perturbation])


def acf_path(cfg: Config, job: Job, nucleus: str) -> str:
    return acf_file(cfg, cfg.systems[job.system], _label(cfg, job), nucleus, job.replica)


def traj_path(cfg: Config, job: Job) -> str:
    return traj_file(cfg, cfg.systems[job.system], _label(cfg, job), job.replica)


def _ld_constants(ld):
    if ld.friction != 1.0 or ld.masses != 1.0:
        warnings.warn("The LD update assumes friction = masses = 1")
    alpha = float(np.exp(-ld.friction * ld.dt))
    noise_scale = float(np.sqrt((1 - alpha * alpha) / (ld.masses * ld.beta)))
    return alpha, noise_scale


def build_fes(cfg: Config, job: Job):
    s = cfg.systems[job.system]
    rc, F = fes_mod.load_fes(s.fes)
    F_new, label = fes_mod.apply_perturbation(rc, F, s.perturbations[job.perturbation], cfg.ld.beta)
    return rc, F_new, label


def run_job(cfg: Config, job: Job, verbose: bool = True) -> None:
    s = cfg.systems[job.system]
    out = job_dir(cfg, job)
    todo = [n for n in s.nuclei if not os.path.exists(acf_path(cfg, job, n.name))]
    if not todo:
        if verbose:
            print(f"[job {job.index}] {out} rep {job.replica}: all ACFs exist, skipped")
        return

    os.makedirs(out, exist_ok=True)
    rc, F, label = build_fes(cfg, job)
    fes = np.column_stack([rc, F])
    fes_dt = rc[1] - rc[0]
    seed_value = cfg.run.seed + 100_000 * job.system + 1_000 * job.perturbation + job.replica

    # ---- LD (shared by all nuclei) ----
    q_path = traj_path(cfg, job)
    t0 = time.time()
    if os.path.exists(q_path):
        q_traj = np.load(q_path)
    else:
        ld = cfg.ld
        alpha, noise_scale = _ld_constants(ld)
        run_sim = resolve(ld.function)
        ld_mod.seed(seed_value)
        q_traj = run_sim(ld.n_steps, ld.friction, ld.dt, ld.stride, ld.q_init,
                         CubicSpline(rc, F).c.T, rc, rc[0], alpha, noise_scale)
        os.makedirs(os.path.dirname(q_path) or ".", exist_ok=True)
        np.save(q_path, q_traj)
    if verbose:
        print(f"[job {job.index}] {s.name}/{label} rep {job.replica}: LD {time.time() - t0:.0f} s")

    # ---- per nucleus: shifts -> ACF ----
    for n in todo:
        t0 = time.time()
        weights = np.load(n.weights, mmap_mode="r")
        if weights.ndim != 2 or weights.shape[1] != len(rc):
            raise ValueError(f"{n.weights}: expected a table (n_res, n_bins) with n_bins = {len(rc)} (the FES grid of "
                             f"system {s.name!r}), got shape {weights.shape}")
        shifts_fn, acf_fn = resolve(n.shifts), resolve(n.acf)
        kwargs = {"workers": cfg.run.fft_workers} if n.acf.endswith("compute_all_acfs_fft") else {}
        blocks = []
        step = cfg.run.block_residues or weights.shape[0]         
        for b0 in range(0, weights.shape[0], step):
            chem_shifts = shifts_fn(q_traj, fes, fes_dt, np.asarray(weights[b0:b0 + step]))
            acf_blk, tauaxis = acf_fn(chem_shifts, n.corrdim, n.corrstride, cfg.ld.dt, cfg.ld.stride, **kwargs)
            blocks.append(acf_blk)
            del chem_shifts
        os.makedirs(os.path.dirname(acf_path(cfg, job, n.name)) or ".", exist_ok=True)
        np.savez(acf_path(cfg, job, n.name), ACF_all=np.vstack(blocks), tauaxis=tauaxis)
        del blocks
        if verbose:
            print(f"[job {job.index}] {s.name}/{label} rep {job.replica}: {n.name} ACF {time.time() - t0:.0f} s")

    meta = {"seed": seed_value, "ld": asdict(cfg.ld), "system": s.name, "fes": s.fes, "label": label,
            "perturbation": s.perturbations[job.perturbation], "nuclei": [asdict(n) for n in s.nuclei]}
    with open(os.path.join(out, f"meta_{job.replica}.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)

def load_tauaxis(cfg, system, label, nucleus, replica):
    n = next(n for n in system.nuclei if n.name == nucleus)
    return np.load(acf_file(cfg, system, label, nucleus, replica))["tauaxis"]