"""Example config. Copy it, change the paths, then:
    python -m cpmgld fes       example.py     look at the (optionally tilted) FES first
    python -m cpmgld run       example.py     LD -> shifts -> ACFs 
    python -m cpmgld check     example.py     check if LD is converged
    python -m cpmgld prescreen example.py     how many residues pass the F-test at each p-value cutoff
    python -m cpmgld fit       example.py     F-test, ACF fit, scaling
    python -m cpmgld plot      example.py     plot all figures (chi2, chi2 per residue, etc.)
"""

from cpmgld.config import (Config, Experiment, ExperimentDataset, Fit, LD, Nucleus, Plot, Run, System)

data = "data/"                         # your input files (FES, shift tables, experiment)
project = "/path/to/t4l_cpmg"          # where everything is SAVED: runs/, results/, figures/ (full paths, so it does not matter which folder you start the commands from)
                                       

# ---- the tilts: one baseline, the unperturbed FES, and  a sweep of linear slopes -------------------------
# built-in kinds: none, gaussian_barrier, linear_slope, file; or "module:function" (you can add your own)
perturbations = (
    [{"kind": "none", "label": "0.0"}]
        + [{"kind": "linear_slope", "slope_kT": g, "label": f"{g:g}"}   
       for g in (-0.4, -0.2, 0.2, 0.4)] # linear slope
    + [{"kind": "file", "path": f"{data}/fes/t4l_fes_0.3.npy", "label": "0.3"}]      # e.g. your existing gamma FES files
)

cfg = Config(
    run=Run(
        out_dir=f"{project}/runs",
        replicas=3,
        n_jobs=3,              # jobs in parallel on this machine (run.sh / --n-jobs override it)
        fft_workers=1,         # threads per ACF; keep n_jobs * fft_workers <= cores
        seed=1,
    ),
    ld=LD(
        function="cpmgld.sim.ld:run_sim",     
        n_steps=50_000_000_000,
        stride=100,
        dt=0.03,
        friction=1.0,
        masses=1.0,
        beta=0.41,    # in units of your FES
        q_init=16.0,  #starting point on FES of LD
    ),
    systems=[
        System(
            name="t4l",
            fes=f"{data}/fes/t4l_fes_0.0.npy",    # two columns: rc, F
            perturbations=perturbations,
            # Trajectories you already have: a template with {label} {replica} {system}. An existing file is used and no LD
            # is run for it.
            # traj_file="/old/runs/q_traj_{label}_{replica}.npy",
            nuclei=[                          # all nuclei share the same LD trajectory
                # weights: table (n_res, n_bins), n_bins = len(FES grid). -> These are the binned chemical shifts.
                # acf_file="/old/runs/ACF.npz" -> ACFs you already have, a template with {label} {replica} {nucleus} {system}. `run` skips what exists.
                # `fit` reads them where they are. 
                Nucleus(name="CA", weights=f"{data}/shifts/shift_table_CA.npy", corrstride=1),
                Nucleus(name="Cp", weights=f"{data}/shifts/shift_table_C.npy", corrstride=1),
            ],
        ),
        # a second protein / FES: add another System(...) here (optionally)
    ],
    experiment=Experiment(
        residues=f"{data}/experimental/residues_164.npy",  #Residues of the system 
        beta_value_cutoff=1e-6,               # F-test p-value cutoff used by `fit`; look at `prescreen` first
        cutoff_scan=[1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],     # cutoffs scanned by `prescreen`
        datasets=[
            ExperimentDataset(name="CA", nu_0=150.9,          # nu_0: Larmor frequency of the nucleus 
                              R_exp=f"{data}/experimental/CA/Rex_exp.pkl", R_exp_err=f"{data}/experimental/CA/Rex_exp_err.pkl",
                              R_exp_fit=f"{data}/experimental/CA/Rex_exp_fit.pkl", v_cpmg=f"{data}/experimental/CA/v_cpmg.pkl"),
            ExperimentDataset(name="Cp", nu_0=150.9,
                              R_exp=f"{data}/experimental/C/Rex_exp.pkl", R_exp_err=f"{data}/experimental/C/Rex_exp_err.pkl",
                              R_exp_fit=f"{data}/experimental/C/Rex_exp_fit.pkl", v_cpmg=f"{data}/experimental/C/v_cpmg.pkl"),
        ],
    ),
    fit=Fit(
        system="t4l",                          # whose ACFs to fit (default: the first system)
        acf_fit="cpmgld.theory.acf_fit:ACF_fit",       
        r1rho_cpmg="cpmgld.theory.rex:R1_rho_cpmg",
        out=f"{project}/results/t4l_fit.pkl",             # `fit` saves here, `plot` reads it
    ),
    plot=Plot(
        figures_dir=f"{project}/figures",
        format="pdf",
        x_name="gamma",                  # what the perturbation is called in figure names / axis labels (e.g. "gamma")
        overlay_x=[0.0],                 # which values get the per-residue overlay and ACF-fit figures and what gets plotted in the end (one ACF-fit figure per replica)
    ),
)
