"""prescreen -> fit -> plot through the command line, on synthetic data in the layout the package expects.
Run:  python tests/test_workflow.py"""
import contextlib, io, os, pickle, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cpmgld import cli, config
from cpmgld.compare import run

N_RES, NAMES = 12, ["CA", "Cp"]
EXCHANGE = list(range(8))                       # residues 0..7 show exchange; 8..11 are flat
LABELS = ["0.0", "0.1"]


def find_fig(tmp, name):
    """Path of figure `name`.png anywhere under tmp/figures (figures may be in subfolders), or None."""
    for root, _, files in os.walk(f"{tmp}/figures"):
        if f"{name}.png" in files:
            return os.path.join(root, f"{name}.png")
    return None


def write_experiment(tmp):
    rng = np.random.default_rng(0)
    nu = np.linspace(40, 900, 12)
    for d, name in enumerate(NAMES):
        R, E, F, V = [], [], [], []
        for i in range(N_RES):
            if name == "CA" and i == 11:                                  # a residue with no CA data at all
                R.append(None); E.append(None); F.append(None); V.append(None); continue
            profile = (10.0 * np.exp(-nu / (250 + 30 * i)) + 2.0 + d) if i in EXCHANGE else np.full(12, 3.0 + d)
            R.append(profile + rng.normal(0, 0.05, 12)); E.append(np.full(12, 0.05)); F.append(profile.copy()); V.append(nu.copy())
        for key, obj in (("R_exp", R), ("R_exp_err", E), ("R_exp_fit", F), ("v_cpmg", V)):
            with open(f"{tmp}/{name}_{key}.pkl", "wb") as fh:
                pickle.dump(obj, fh)
    np.save(f"{tmp}/residues.npy", np.array([f"R{i}" for i in range(N_RES)], dtype=object), allow_pickle=True)


def write_acfs(tmp):
    rng = np.random.default_rng(1)
    t = np.arange(400) * 1.0
    for label in LABELS:
        os.makedirs(f"{tmp}/runs/toy/{label}", exist_ok=True)
        for name in NAMES:
            for rep in (0, 1):
                scale = 1.0 + 0.1 * float(label) + 0.02 * rep
                acf = np.array([(0.5 * np.exp(-t / (10 * scale)) + 0.3 * np.exp(-t / (100 * scale)) + 0.2 * np.exp(-t / (300 * scale)))
                                * (1 + 0.05 * i) + rng.normal(0, 1e-4, t.size) for i in range(N_RES)])
                np.savez(f"{tmp}/runs/toy/{label}/ACF_{name}_{rep}.npz", ACF_all=acf.astype(np.float32), tauaxis=t)


def write_config(tmp, nucleus_extra="", ld="[ld]\ndt = 1.0\nstride = 1\n"):
    """ld: the toy ACFs have a lag step of 1.0, so the toy config says dt * stride = 1.0 (else `fit` warns)."""
    np.save(f"{tmp}/fes.npy", np.column_stack([np.linspace(0, 10, 50), np.zeros(50)]))
    nuc = "\n".join(f'''  [[systems.nuclei]]
  name = "{n}"
  weights = "{tmp}/unused.npy"{nucleus_extra}''' for n in NAMES)
    ds = "\n".join(f'''  [[experiment.datasets]]
  name = "{n}"
  R_exp = "{tmp}/{n}_R_exp.pkl"
  R_exp_err = "{tmp}/{n}_R_exp_err.pkl"
  R_exp_fit = "{tmp}/{n}_R_exp_fit.pkl"
  v_cpmg = "{tmp}/{n}_v_cpmg.pkl"
  nu_0 = 150.58''' for n in NAMES)
    text = f'''
[run]
out_dir = "{tmp}/runs"
replicas = 2

{ld}
[[systems]]
name = "toy"
fes = "{tmp}/fes.npy"
  [[systems.perturbations]]
  kind = "none"
  label = "0.0"
  [[systems.perturbations]]
  kind = "gaussian_barrier"
  A_kT = 1.0
  x0 = 5.0
  sigma = 1.0
  label = "0.1"
{nuc}

[experiment]
residues = "{tmp}/residues.npy"
beta_value_cutoff = 1e-6
{ds}

[fit]
out = "{tmp}/results/fit.pkl"

[plot]
figures_dir = "{tmp}/figures"
format = "png"
overlay_x = [0.0]
'''
    path = f"{tmp}/c.toml"
    with open(path, "w") as fh:
        fh.write(text)
    return path


def test_prescreen_fit_plot_workflow():
    with tempfile.TemporaryDirectory() as tmp:
        write_experiment(tmp); write_acfs(tmp); path = write_config(tmp)
        quiet = contextlib.redirect_stdout(io.StringIO())

        with quiet:
            cli.main(["prescreen", path])
        for f in ("residue_acceptance", "residue_acceptance_grid"):
            assert find_fig(tmp, f), f

        scan = run.run_prescreen(config.load_config(path))
        assert scan.n_accepted[scan.alphas <= 1e-6][-1] == len(EXCHANGE), scan.n_accepted      # flat residues are rejected
        assert "R11" in scan.residues_missing                                                    # the residue with no CA data

        with quiet:
            cli.main(["fit", path])
        fit = run.load_fit(f"{tmp}/results/fit.pkl")
        assert sorted(fit.results) == [0.0, 0.1] and sorted(fit.results[0.0]) == [0, 1]
        r = fit.results[0.0][0]
        assert r.accepted_residue_names == [f"R{i}" for i in EXCHANGE], r.accepted_residue_names
        assert np.isfinite(r.alpha_global) and set(r.beta_per_residue) == set(NAMES)

        with quiet:
            cli.main(["plot", path])
        expected = ["chi2_total", "alpha_vs_gamma", "chi2_residues", "r2_intrinsic_CA", "r2_intrinsic_Cp",
                    "overlay_CA_gamma0", "overlay_Cp_gamma0", "acf_fit_CA_gamma0_rep0", "acf_fit_Cp_gamma0_rep0",
                    "crossval_alpha", "crossval_chi2_reduced", "crossval_chi2_delta",
                    "crossval_residues_CA", "crossval_residues_Cp",
                    "crossval_overlay_CA_gamma0", "crossval_overlay_Cp_gamma0"]
        print(sorted(os.path.relpath(os.path.join(r, f), tmp) for r, _, fs in os.walk(f"{tmp}/figures") for f in fs))
        missing = [f for f in expected if not find_fig(tmp, f)]
        assert not missing, missing
        assert all(os.path.getsize(find_fig(tmp, f)) > 5000 for f in expected)


def test_fit_stops_clearly_on_problems():
    with tempfile.TemporaryDirectory() as tmp:
        write_experiment(tmp); write_acfs(tmp); path = write_config(tmp)
        os.remove(f"{tmp}/runs/toy/0.1/ACF_Cp_1.npz")
        try:
            run.run_fit(config.load_config(path)); raise SystemExit("should fail")
        except FileNotFoundError as e:
            assert "1 ACF file(s) missing" in str(e)
        with open(path) as fh:
            text = fh.read().replace('name = "Cp"\n  weights', 'name = "Cx"\n  weights', 1)       # nucleus name != dataset name
        with open(path, "w") as fh:
            fh.write(text)
        try:
            run.run_fit(config.load_config(path)); raise SystemExit("should fail")
        except ValueError as e:
            assert "no nucleus of that name" in str(e)


def test_existing_acf_files_in_other_places():
    """ACFs you already have, named your own way, are used where they are: `run` skips them, `fit` and `plot` read them,
    and a time axis that does not match the config is flagged."""
    import warnings
    with tempfile.TemporaryDirectory() as tmp:
        write_experiment(tmp); write_acfs(tmp)
        for label in LABELS:                                     # move them to an "old scripts" layout and naming
            os.makedirs(f"{tmp}/old/run_{label}_L")
            for name in NAMES:
                for rep in (0, 1):
                    os.rename(f"{tmp}/runs/toy/{label}/ACF_{name}_{rep}.npz", f"{tmp}/old/run_{label}_L/ACF_{rep}_{name}.npz")
        os.rmdir(f"{tmp}/runs/toy/0.0"); os.rmdir(f"{tmp}/runs/toy/0.1"); os.rmdir(f"{tmp}/runs/toy"); os.rmdir(f"{tmp}/runs")
        path = write_config(tmp, nucleus_extra=f'\n  acf_file = "{tmp}/old/run_{{label}}_L/ACF_{{replica}}_{{nucleus}}.npz"')
        quiet = contextlib.redirect_stdout(io.StringIO())
        with quiet:
            cli.main(["run", path])                              # everything exists: nothing is simulated (needs no numba)
        assert not os.path.exists(f"{tmp}/runs"), "run created folders although all ACFs already exist"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with quiet:
                cli.main(["fit", path]); cli.main(["plot", path])
        assert not [x for x in w if "time axis" in str(x.message)], [str(x.message) for x in w]
        fit = run.load_fit(f"{tmp}/results/fit.pkl")
        assert sorted(fit.results) == [0.0, 0.1] and len(fit.results[0.0][0].accepted_residue_names) == len(EXCHANGE)
        assert find_fig(tmp, "acf_fit_CA_gamma0_rep0")
        # the same files with a config whose dt * stride is not the files' lag step (here 1.0): flagged, not silent
        wrong = write_config(tmp, nucleus_extra=f'\n  acf_file = "{tmp}/old/run_{{label}}_L/ACF_{{replica}}_{{nucleus}}.npz"',
                             ld="[ld]\ndt = 0.03\nstride = 100\n")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with quiet:
                cli.main(["fit", wrong])
        msgs = [str(x.message) for x in w if "time axis" in str(x.message)]
        assert msgs and "ratio" in msgs[0], msgs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)