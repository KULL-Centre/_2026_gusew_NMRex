"""Example config. Copy it, change the paths, then:
    python -m cpmgld jobs      config.py     list the jobs
    python -m cpmgld fes       config.py     look at the tilted FES first
    ./scripts/run.sh           config.py 3   LD -> shifts -> ACFs (inside tmux; 3 jobs in parallel)
    python -m cpmgld check     config.py     is each LD run converged to its FES?
    python -m cpmgld prescreen config.py     how many residues pass at each beta-value cutoff
    python -m cpmgld fit       config.py     F-test, ACF fit, scaling
    python -m cpmgld plot      config.py     all figures
Any stage can be swapped by a "module:function" string (see the fields below)."""
from cpmgld.config import (Config, Experiment, ExperimentDataset, Fit, LD, Nucleus, Plot, Run, System)

data = "/path/to/data"                 # your input files (FES, shift tables, experiment)
project = "/path/to/t4l_cpmg"          # where everything is SAVED: runs/, results/, figures/ (full paths, so it does not
                                       # matter which folder you start the commands from)

# ---- the tilts: one baseline, the unperturbed FES, plus a sweep of barrier strengths -------------------------
# built-in kinds: none, gaussian_barrier, linear_slope, file; or "module:function"
perturbations = (
    [{"kind": "none", "label": "0.0"}]
    + [{"kind": "gaussian_barrier", "A_kT": a, "x0": 12.0, "sigma": 2.5, "label": f"barrier{a:+g}"}
       for a in (-2, -1, 1, 2)]
    + [{"kind": "file", "path": f"{data}/t4l_fes_0.3.npy", "label": "0.3"}]      # e.g. your existing gamma FES files
)

cfg = Config(
    run=Run(
        out_dir=f"{project}/runs",
        replicas=3,
        n_jobs=3,              # jobs in parallel on this machine (run.sh / --n-jobs override it)
        fft_workers=1,         # threads per ACF; keep n_jobs * fft_workers <= cores
        block_residues=None,   # None = all residues at once, as in your original code. A number (e.g. 8) = that many at a time,
                               # each needing n_frames * 4 bytes: use it if `run` runs out of memory
        seed=1,
    ),
    ld=LD(
        function="cpmgld.sim.ld:run_sim",     # swap: "my_module:my_run_sim" (same signature as the original run_sim)
        n_steps=50_000_000_000,
        stride=100,
        dt=0.03,
        friction=1.0,
        masses=1.0,
        beta=0.41,
        q_init=16.0,
    ),
    systems=[
        System(
            name="t4l",
            fes=f"{data}/t4l_fes_0.0.npy",    # two columns: rc, F
            perturbations=perturbations,
            # Trajectories you already have: a template with {label} {replica} {system}. An existing file is used and no LD
            # is run for it. Leave out (None) to use <out_dir>/<system>/<label>/q_traj_<replica>.npy.
            # traj_file="/old/runs/q_traj_{label}_{replica}.npy",
            nuclei=[                          # all nuclei share the same LD trajectory
                # weights: table (n_res, n_bins), n_bins = len(FES grid). name = the experimental dataset name.
                # shifts / acf default to your calc_numba_fast and the FFT ACF; swap with "module:function".
                # acf_file: ACFs you already have, a template with {label} {replica} {nucleus} {system}. `run` skips what exists,
                # `fit` reads them where they are. Leave out (None) to use <out_dir>/<system>/<label>/ACF_<nucleus>_<replica>.npz.
                # e.g. acf_file="/old/run_{label}_L/ACF_{replica}.npz"   (label "0.1" -> /old/run_0.1_L/ACF_0.npz)
                Nucleus(name="CA", weights=f"{data}/all_w_mean_res_CA.npy", corrstride=1),
                Nucleus(name="Cp", weights=f"{data}/all_w_mean_res_C.npy", corrstride=1),
            ],
        ),
        # a second protein / FES: add another System(...) here
    ],
    experiment=Experiment(
        residues=f"{data}/residues_164.npy",
        beta_value_cutoff=1e-6,               # F-test cutoff used by `fit`; look at `prescreen` first
        cutoff_scan=[1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],     # cutoffs shown by `prescreen`
        datasets=[
            ExperimentDataset(name="CA", nu_0=150.58,          # nu_0: Larmor frequency of the nucleus in MHz
                              R_exp=f"{data}/R_ex_exp13CA_N_cpmg.pkl", R_exp_err=f"{data}/R_ex_exp13CA_N_cpmg_err.pkl",
                              R_exp_fit=f"{data}/R_ex_fit13CA_N_cpmg.pkl", v_cpmg=f"{data}/v_cpmg_N.pkl"),
            ExperimentDataset(name="Cp", nu_0=150.58,
                              R_exp=f"{data}/R_ex_exp13CO_N_cpmg.pkl", R_exp_err=f"{data}/R_ex_exp13CO_N_cpmg_err.pkl",
                              R_exp_fit=f"{data}/R_ex_fit13CO_N_cpmg.pkl", v_cpmg=f"{data}/v_cpmg_N.pkl"),
        ],
    ),
    fit=Fit(
        system="t4l",                          # whose ACFs to fit (default: the first system)
        acf_fit="cpmgld.theory.acf_fit:ACF_fit",       # or ...:ACF_fit_3_coordim_robust
        r1rho_cpmg="cpmgld.theory.rex:R1_rho_cpmg",
        out=f"{project}/results/t4l_fit.pkl",             # `fit` saves here, `plot` reads it
    ),
    plot=Plot(
        figures_dir=f"{project}/figures",
        format="pdf",
        x_name="gamma",                  # what the perturbation is called in figure names / axis labels (e.g. "barrier")
        overlay_x=[0.0],                 # which values get the per-residue overlay and ACF-fit figures (one ACF-fit figure per replica)
    ),
)
