from __future__ import annotations

import runpy
import tomllib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class LD:
    function: str = "cpmgld.sim.ld:run_sim"
    n_steps: int = 50_000_00
    stride: int = 1
    dt: float = 0.03
    friction: float = 1.0
    masses: float = 1.0
    beta: float = 0.41
    q_init: float = 16.0


@dataclass
class Nucleus:
    name: str                                   # e.g. "CA", "Cp"; used in file names
    weights: str                                # .npy lookup table (n_res, n_bins): mean shift of each residue in each FES bin
    shifts: str = "cpmgld.sim.shifts:calc_numba_fast"   # f(q_traj, fes(2 cols), fes_dt, weights_block) -> (n_block, n_frames)
    corrstride: int = 1                         # use every corrstride-th frame for the ACF (lag spacing = dt*stride*corrstride)
    corrdim: int = 2**18                        # number of lags kept
    acf: str = "cpmgld.sim.acf:compute_all_acfs_fft"   # f(chem_shifts, corrdim, corrstride, dt, stride) -> (acf, tauaxis)
    acf_file: Optional[str] = None              # where this nucleus' ACF files are. 
                                
            


@dataclass
class System:
    name: str                                   # e.g. "t4l"
    fes: str                                    # .npy, two columns: rc, F
    nuclei: List[Nucleus]
    perturbations: List[Dict[str, Any]] = field(default_factory=lambda: [{"kind": "none"}])
    traj_file: Optional[str] = None             # where the LD trajectories are.
                                                # Template with {label} {replica} {system}; an existing file is used instead of running LD


@dataclass
class Run:
    out_dir: str = "runs"
    replicas: int = 3
    n_jobs: int = 1
    seed: int = 1
    fft_workers: int = 1
    block_residues: Optional[int] = None        # None = all residues at once or one at a time, each needing n_frames * 4 bytes, to save memory
                                                


@dataclass
class ExperimentDataset:
    name: str                                   # must equal a nucleus name of the system (e.g. "CA", "Cp")
    R_exp: str                                  # experimental curves
    R_exp_err: str                              # experimental errors curves
    R_exp_fit: str                              # fits to the experimental curves    
    v_cpmg: str                                 # frequency 
    nu_0: float                                 # Larmor frequency of this nucleus in MHz (goes to R1_rho_cpmg)


@dataclass
class Experiment:
    residues: str                                
    datasets: List[ExperimentDataset]
    beta_value_cutoff: float = 1e-6             # F-test cutoff (the `alpha` argument of the scaling pipeline)
    cutoff_scan: List[float] = field(default_factory=lambda: [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    selection: str = "f_test"     # "f_test" (beta-value cutoff) or "rex"
    rex_sigma: float = 1.65       # "rex": Rex must be > rex_sigma * its error
    rex_min: float = 5.0          # "rex": and > rex_min (s^-1)


@dataclass
class Fit:
    system: str = ""                            # e.g. tfl systems ACFs
    replicas: List[int] = field(default_factory=list)   
    acf_fit: str = "cpmgld.theory.acf_fit:ACF_fit"
    r1rho_cpmg: str = "cpmgld.theory.rex:R1_rho_cpmg"
    r1rho_order: int = 3
    out: str = "results/fit.pkl"


@dataclass
class Plot:
    figures_dir: str = "figures"
    format: Union[str, List[str]] = "pdf"
    x_name: str = "gamma"                       # what the perturbation is called: used in figure names and axis labels ("barrier", "slope", ...)
    x_label: Optional[str] = None               # axis label text if different from x_name 
    overlay_x: List[float] = field(default_factory=list)        # perturbation values that get the per-residue overlay and ACF-fit figures (default: the first one)
    overlay_gammas: List[float] = field(default_factory=list)   # same as overlay_x (older name, still accepted)
    overlay_ncols: int = 10
    overlay_panel_size: tuple = (2.0, 2.2)      # (width, height) in inches of one panel


@dataclass
class Config:
    run: Run
    ld: LD
    systems: List[System]
    experiment: Optional[Experiment] = None
    fit: Fit = field(default_factory=Fit)
    plot: Plot = field(default_factory=Plot)


def load_config(path) -> Config:
    """`config.py` (defines `cfg = Config(...)`) or `config.toml`; both give the same Config."""
    path = str(path)
    if path.endswith(".py"):
        cfg = runpy.run_path(path).get("cfg")
        if not isinstance(cfg, Config):
            raise ValueError(f"{path} must define a variable `cfg` that is a cpmgld.config.Config")
        return _check(cfg)
    return _check(_from_toml(path))


def _check(cfg: Config) -> Config:
    cfg.ld.n_steps = int(cfg.ld.n_steps)
    cfg.ld.stride = int(cfg.ld.stride)
    names = [s.name for s in cfg.systems]
    if len(set(names)) != len(names):
        raise ValueError(f"system names must be unique: {names}")
    return cfg


def _from_toml(path) -> Config:
    with open(path, "rb") as fh:
        d = tomllib.load(fh)
    ld = LD(**d.get("ld", {}))
    systems = []
    for s in d["systems"]:
        s = dict(s)
        nuclei = [Nucleus(**n) for n in s.pop("nuclei")]
        systems.append(System(nuclei=nuclei, **s))
    experiment = None
    if "experiment" in d:
        e = dict(d["experiment"])
        experiment = Experiment(datasets=[ExperimentDataset(**x) for x in e.pop("datasets")], **e)
    return Config(run=Run(**d.get("run", {})), ld=ld, systems=systems, experiment=experiment,
                  fit=Fit(**d.get("fit", {})), plot=Plot(**d.get("plot", {})))
