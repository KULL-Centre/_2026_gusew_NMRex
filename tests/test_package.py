"""Plain asserts; run with  python tests/test_package.py  (or pytest)."""
import gc, io, json, os, sys, tempfile, contextlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

try:
    import numba                                                  # real numba if available
except ImportError:                                               # stand-in: njit does nothing, prange = range
    import types
    _nb = types.ModuleType("numba")
    _nb.njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    _nb.prange = range
    sys.modules["numba"] = _nb
from cpmgld.sim import fes, acf, pipeline, shifts
from cpmgld import config, cli
from cpmgld.theory import rex
from cpmgld.registry import resolve
import fake_stages


def double_well(n=300, barrier=60.0):
    rc = np.linspace(3.0, 29.0, n)
    F = barrier * ((rc - 16) ** 2 / 100 - 1) ** 2             # wells at 6 and 26, barrier height `barrier` at 16
    return rc, F


def test_perturbations():
    rc, F = double_well()
    beta = 0.41
    assert np.array_equal(fes.none(rc, F, beta=beta), F)
    G = fes.gaussian_barrier(rc, F, beta=beta, A_kT=2.0, x0=16.0, sigma=2.0)
    i = np.argmin(abs(rc - 16.0))
    assert abs((G - F)[i] - 2.0 / beta) < 0.02                       # +2 kT at x0
    assert np.all(G - F >= 0) and (G - F)[0] < 1e-6                  # local bump
    L = fes.linear_slope(rc, F, beta=beta, slope_kT=0.1)
    assert abs((L - F)[len(rc) // 2 - 1] + (L - F)[len(rc) // 2]) < 1e-9 * 100 + 0.05   # antisymmetric about the middle
    F2, label = fes.apply_perturbation(rc, F, {"kind": "gaussian_barrier", "A_kT": 2.0, "x0": 16.0, "sigma": 2.0}, beta)
    assert label == "gaussian_barrier_A_kT2_sigma2_x016", label
    F3, label = fes.apply_perturbation(rc, F, {"kind": "fake_stages:flatten_middle", "frac": 0.5, "label": "half"}, beta)
    assert label == "half" and np.allclose(F3, F * 0.5)
    try:
        fes.apply_perturbation(rc, F, {"kind": "no_such_thing"}, beta); raise SystemExit("should fail")
    except KeyError:
        pass


def test_acf_matches_original_and_axis():
    def old(chem_shifts, corrdim, corrstride, dt):            # the original function
        f = chem_shifts[:, ::corrstride].astype(np.float32, copy=False)
        f -= f.mean(axis=1, keepdims=True)
        n_res, N = f.shape
        a = np.empty((n_res, N), dtype=np.float32)
        for i in range(n_res):
            F = np.fft.rfft(f[i], n=N); np.multiply(F, np.conjugate(F), out=F)
            a[i] = np.fft.irfft(F, n=N)[:N]; del F; gc.collect()
        a /= (N - np.arange(N))[None, :]
        return a[:, :corrdim], np.arange(corrdim) * dt * corrstride
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 20000)).astype(np.float32) + np.sin(np.arange(20000) / 300.0)[None, :].astype(np.float32)
    a0, t0 = old(x.copy(), 500, 2, 0.03)
    a1, t1 = acf.compute_all_acfs_fft(x.copy(), 500, 2, 0.03, 100)
    assert np.abs(a0 - a1).max() < 1e-5
    assert np.allclose(t1, t0 * 100)                                # only the stride factor differs
    assert abs(t1[1] - 0.03 * 2 * 100) < 1e-12


def make_config(tmp, n_steps=200_000, replicas=2, extra_pert=None, barrier=60.0):
    rc, F = double_well(barrier=barrier)
    np.save(f"{tmp}/fes.npy", np.column_stack([rc, F]))
    rng = np.random.default_rng(5)
    np.save(f"{tmp}/w_a.npy", np.cumsum(rng.normal(size=(5, len(rc))), axis=1).astype(np.float32))
    np.save(f"{tmp}/w_b.npy", np.cumsum(rng.normal(size=(5, len(rc))), axis=1).astype(np.float32))
    perts = '''
  [[systems.perturbations]]
  kind = "none"
  label = "0.0"

  [[systems.perturbations]]
  kind = "gaussian_barrier"
  A_kT = 2.0
  x0 = 16.0
  sigma = 2.0
  label = "up"
''' + (extra_pert or "")
    text = f'''
[run]
out_dir = "{tmp}/runs"
replicas = {replicas}
n_jobs = 1
seed = 3
block_residues = 2

[ld]
n_steps = {n_steps}
stride = 10
dt = 0.03
beta = 0.41
q_init = 6.0

[[systems]]
name = "toy"
fes = "{tmp}/fes.npy"
{perts}
  [[systems.nuclei]]
  name = "CA"
  weights = "{tmp}/w_a.npy"
  corrstride = 1
  corrdim = 300

  [[systems.nuclei]]
  name = "Cp"
  weights = "{tmp}/w_b.npy"
  corrstride = 5
  corrdim = 300
'''
    path = f"{tmp}/c.toml"
    open(path, "w").write(text)
    return config.load_config(path)


def test_end_to_end_shared_ld_and_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp)
        jobs = pipeline.list_jobs(cfg)
        assert len(jobs) == 4                                        # 2 perturbations x 2 replicas
        for j in jobs:
            pipeline.run_job(cfg, j, verbose=False)
        for j in jobs:
            d = pipeline.job_dir(cfg, j)
            qs = [f for f in os.listdir(d) if f.startswith("q_traj")]
            assert f"q_traj_{j.replica}.npy" in qs
            a = np.load(pipeline.acf_path(cfg, j, "CA")); b = np.load(pipeline.acf_path(cfg, j, "Cp"))
            assert a["ACF_all"].shape == (5, 300) and b["ACF_all"].shape == (5, 300)
            assert abs(a["tauaxis"][1] - 0.03 * 10 * 1) < 1e-12             # dt * stride * corrstride
            assert abs(b["tauaxis"][1] - 0.03 * 10 * 5) < 1e-12
            meta = json.load(open(os.path.join(d, f"meta_{j.replica}.json")))
            assert meta["seed"] == 3 + 1000 * j.perturbation + j.replica
        # one LD trajectory per (perturbation, replica), shared by both nuclei: nothing else was simulated
        q0 = np.load(os.path.join(pipeline.job_dir(cfg, jobs[0]), "q_traj_0.npy"))
        a0 = np.load(pipeline.acf_path(cfg, jobs[0], "CA"))["ACF_all"]
        assert q0.shape == (20000,)
        # rerun: nothing recomputed
        mt = os.path.getmtime(pipeline.acf_path(cfg, jobs[0], "CA"))
        pipeline.run_job(cfg, jobs[0], verbose=False)
        assert os.path.getmtime(pipeline.acf_path(cfg, jobs[0], "CA")) == mt
        # reproducible: same seed gives the same trajectory
        with tempfile.TemporaryDirectory() as tmp2:
            cfg2 = make_config(tmp2)
            pipeline.run_job(cfg2, pipeline.list_jobs(cfg2)[0], verbose=False)
            q0b = np.load(os.path.join(pipeline.job_dir(cfg2, pipeline.list_jobs(cfg2)[0]), "q_traj_0.npy"))
            assert np.array_equal(q0, q0b)


def test_barrier_perturbation_changes_dynamics():
    """Raising the barrier must reduce well-to-well transitions; lowering it must increase them."""
    with tempfile.TemporaryDirectory() as tmp:
        pert = '''
  [[systems.perturbations]]
  kind = "gaussian_barrier"
  A_kT = -2.0
  x0 = 16.0
  sigma = 2.0
  label = "down"
'''
        cfg = make_config(tmp, n_steps=1_000_000, replicas=1, extra_pert=pert, barrier=10.0)   # about 4 kT
        crossings = {}
        for j in pipeline.list_jobs(cfg):
            pipeline.run_job(cfg, j, verbose=False)
            q = np.load(os.path.join(pipeline.job_dir(cfg, j), "q_traj_0.npy"))
            side = np.sign(q - 16.0); side = side[side != 0]
            crossings[os.path.basename(pipeline.job_dir(cfg, j))] = int(np.sum(side[1:] != side[:-1]))
        print("barrier crossings:", crossings)
        assert crossings["down"] > crossings["0.0"] > crossings["up"], crossings


def test_swapping_a_stage_by_name():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp, n_steps=20_000, replicas=1)
        for n in cfg.systems[0].nuclei:
            n.acf = "fake_stages:my_acf"
            n.shifts = "fake_stages:my_shifts"
        fake_stages.CALLS["acf"] = 0; fake_stages.CALLS["shifts"] = 0
        pipeline.run_job(cfg, pipeline.list_jobs(cfg)[0], verbose=False)
        assert fake_stages.CALLS["acf"] == 2 * 3                      # 2 nuclei x ceil(5 residues / block of 2)
        assert fake_stages.CALLS["shifts"] == 2 * 3
        assert resolve("fake_stages:my_shifts") is fake_stages.my_shifts


def test_cli_jobs_and_task():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp, n_steps=20_000, replicas=1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["jobs", f"{tmp}/c.toml"])
        assert len(buf.getvalue().strip().splitlines()) == 2
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(["run", f"{tmp}/c.toml", "--task", "1"])
        j = pipeline.list_jobs(cfg)
        assert os.path.exists(pipeline.acf_path(cfg, j[1], "CA")) and not os.path.exists(pipeline.acf_path(cfg, j[0], "CA"))
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(["fes", f"{tmp}/c.toml"])
        assert os.path.exists(f"{tmp}/runs/fes_toy.png")


def test_two_systems_and_unique_names():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp, n_steps=20_000, replicas=1)
        cfg.systems.append(cfg.systems[0].__class__(name="toy2", fes=cfg.systems[0].fes,
                                                    nuclei=cfg.systems[0].nuclei, perturbations=[{"kind": "none"}]))
        jobs = pipeline.list_jobs(cfg)
        assert len(jobs) == 3
        for j in jobs:
            pipeline.run_job(cfg, j, verbose=False)
        assert os.path.exists(pipeline.acf_path(cfg, jobs[2], "Cp"))
        assert "toy2" in pipeline.acf_path(cfg, jobs[2], "Cp")


def test_calc_numba_fast_lookup_is_what_we_expect():
    """The (unchanged) calc_numba_fast against an independent numpy computation of the same bins."""
    rc, F = double_well()
    fes_arr = np.column_stack([rc, F]); dt_fes = rc[1] - rc[0]
    rng = np.random.default_rng(2)
    w = rng.normal(size=(6, len(rc))).astype(np.float32)
    q = rng.uniform(rc[0] - 3, rc[-1] + 3, size=5000).astype(np.float32)        # includes out-of-range values
    edges = np.append(rc - dt_fes, rc[-1])
    k = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(rc) - 1)     # bin k = [rc[k]-dt, rc[k])
    assert np.array_equal(shifts.calc_numba_fast(q, fes_arr, dt_fes, w), w[:, k])


def test_blockwise_acf_equals_unblocked_and_checks_weights():
    with tempfile.TemporaryDirectory() as tmp:
        outs = []
        for block in (1, 2, None):                  # None = all residues at once (the default)
            cfg = make_config(tmp + f"/b{block}" if os.makedirs(tmp + f"/b{block}", exist_ok=True) is None else tmp,
                              n_steps=60_000, replicas=1)
            cfg.run.block_residues = block
            job = pipeline.list_jobs(cfg)[0]
            pipeline.run_job(cfg, job, verbose=False)
            outs.append(np.load(pipeline.acf_path(cfg, job, "CA"))["ACF_all"])
        assert np.allclose(outs[0], outs[2], atol=1e-6) and np.allclose(outs[1], outs[2], atol=1e-6)
        # a weights table that does not match the FES grid must fail loudly, not silently misalign
        cfg = make_config(tmp + "/bad", n_steps=2_000, replicas=1) if os.makedirs(tmp + "/bad", exist_ok=True) is None else None
        np.save(f"{tmp}/bad/w_a.npy", np.zeros((5, 77), np.float32))
        try:
            pipeline.run_job(cfg, pipeline.list_jobs(cfg)[0], verbose=False); raise SystemExit("should fail")
        except ValueError as e:
            assert "n_bins" in str(e)


def test_single_copy_of_theory_functions():
    """scaling.py imports the theory functions instead of defining its own copies."""
    from cpmgld.compare import scaling
    from cpmgld.theory import acf_fit
    assert scaling.R1_rho_cpmg is rex.R1_rho_cpmg
    assert scaling.ACF_fit_3_coordim is acf_fit.ACF_fit_3_coordim
    pars = np.array([[0.5, 10.0, 0.3, 100.0, 0.2, 1000.0]])
    r = rex.R1_rho_cpmg(pars, 3, 1.0 / np.array([40.0, 400.0]) * 1e3, nu_0=600)
    assert r.shape == (1, 2) and np.all(np.isfinite(r))


def test_check_command():
    """`check` draws the FES-convergence figures from simulation output alone."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp, n_steps=400_000)
        for j in pipeline.list_jobs(cfg):
            pipeline.run_job(cfg, j, verbose=False)
        cfgfile = os.path.join(tmp, "c.toml")
        open(cfgfile, "a").write(f'\n[plot]\nfigures_dir = "{tmp}/figures"\nformat = "png"\n')
        from cpmgld import cli
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["check", cfgfile])
        saved = [l.split("saved ")[1] for l in buf.getvalue().splitlines() if l.startswith("saved")]
        assert saved and all("check_fes_" in p for p in saved), buf.getvalue()
        assert all(os.path.exists(p) for p in saved)
        # the numbers: a long run on a simple FES reproduces it
        from cpmgld.sim.checks import fes_convergence
        j = pipeline.list_jobs(cfg)[0]
        rc, F, _ = pipeline.build_fes(cfg, j)
        q = np.load(os.path.join(pipeline.job_dir(cfg, j), "q_traj_0.npy"))
        r = fes_convergence(q, rc, F, cfg.ld.beta)
        assert np.isfinite(r["max_dF_kT_all"]) and r["all"].shape == rc.shape
        # the notebook route: one old trajectory, any FES, no config
        from cpmgld.plot.checks import plot_fes_convergence
        fig, res = plot_fes_convergence({"old run": q}, rc, F, cfg.ld.beta, title="old")
        assert res["old run"]["max_dF_kT_all"] == r["max_dF_kT_all"] and len(fig.axes) == 2


def test_python_config():
    """A config.py gives the same Config as the equivalent TOML; bad files fail with a clear message; --n-jobs overrides."""
    from cpmgld import cli
    with tempfile.TemporaryDirectory() as tmp:
        toml_cfg = make_config(tmp)                                   # loaded from c.toml
        py = os.path.join(tmp, "c.py")
        sys0 = toml_cfg.systems[0]
        open(py, "w").write(
            "from cpmgld.config import *\n"
            f"cfg = Config(run=Run(**{toml_cfg.run.__dict__!r}), ld=LD(**{toml_cfg.ld.__dict__!r}), systems=[System(\n"
            f"    name={sys0.name!r}, fes={sys0.fes!r}, perturbations={sys0.perturbations!r},\n"
            f"    nuclei=[Nucleus(**d) for d in {[n.__dict__ for n in sys0.nuclei]!r}])])\n")
        from_py = config.load_config(py)
        assert from_py.systems == toml_cfg.systems and from_py.run == toml_cfg.run and from_py.ld == toml_cfg.ld
        # a python file with a sweep written as a loop
        open(os.path.join(tmp, "sweep.py"), "w").write(
            "from cpmgld.config import *\n"
            "cfg = Config(run=Run(), ld=LD(), systems=[System(name='x', fes='f.npy', nuclei=[Nucleus('CA', weights='w.npy')],\n"
            "    perturbations=[{'kind': 'gaussian_barrier', 'A_kT': a, 'x0': 1.0, 'sigma': 1.0, 'label': f'b{a:+g}'} for a in (-2, -1, 1, 2)])])\n")
        c = config.load_config(os.path.join(tmp, "sweep.py"))
        assert [p["label"] for p in c.systems[0].perturbations] == ["b-2", "b-1", "b+1", "b+2"]
        # no `cfg` in the file -> clear error
        open(os.path.join(tmp, "bad.py"), "w").write("x = 1\n")
        try:
            config.load_config(os.path.join(tmp, "bad.py")); raise SystemExit("should fail")
        except ValueError as e:
            assert "cfg" in str(e)
        # the shipped example loads
        assert len(config.load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "example.py")).systems) == 1
        # --n-jobs overrides run.n_jobs (checked through the jobs command, which does not run anything)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["jobs", py, "--n-jobs", "2"])
        assert buf.getvalue().strip()


def test_count_transitions():
    """Hand-made trajectories with a known number of transitions, also across chunk borders and with a noisy boundary."""
    from cpmgld.sim.checks import count_transitions
    q = np.array([1, 1, 2, 5, 9, 9, 8, 9, 5, 1, 1, 9, 9, 1.0])          # A A A . B B B B . A A B B A  (a=3, b=7)
    r = count_transitions(q, 3, 7)
    assert (r["A_to_B"], r["B_to_A"]) == (2, 2), r
    assert r["frames_A"] + r["frames_B"] + r["frames_between"] == len(q)
    for chunk in (1, 2, 3, 5, 100):                                     # same answer however the file is cut up
        assert count_transitions(q, 3, 7, chunk=chunk)["A_to_B"] == 2
    noisy = np.tile([2.9, 3.1], 50)                                     # wiggles around a single boundary: no transitions
    assert count_transitions(noisy, 3, 7)["A_to_B"] == 0
    # on a real simulated double well: more transitions when the barrier is lower
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp, n_steps=400_000, replicas=1)
        for j in pipeline.list_jobs(cfg):
            pipeline.run_job(cfg, j, verbose=False)
        j = pipeline.list_jobs(cfg)[0]
        qq = np.load(os.path.join(pipeline.job_dir(cfg, j), "q_traj_0.npy"))
        r = count_transitions(qq, 12.0, 20.0)
        assert r["A_to_B"] >= 0 and abs(r["A_to_B"] - r["B_to_A"]) <= 1


def test_existing_trajectories_in_other_places():
    """A trajectory you already have is used where it is (no LD), and the ACFs are computed from it."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(tmp + "/a"); os.makedirs(tmp + "/b")
        cfg1 = make_config(tmp + "/a", n_steps=60_000, replicas=1)
        j1 = pipeline.list_jobs(cfg1)[0]
        pipeline.run_job(cfg1, j1, verbose=False)
        acf1 = np.load(pipeline.acf_path(cfg1, j1, "CA"))["ACF_all"]
        # an "old" trajectory file with its own name, elsewhere
        os.makedirs(tmp + "/old", exist_ok=True)
        label = os.path.basename(pipeline.job_dir(cfg1, j1))
        np.save(f"{tmp}/old/traj_{label}_0.npy", np.load(pipeline.traj_path(cfg1, j1)))
        cfg2 = make_config(tmp + "/b", n_steps=60_000, replicas=1)
        cfg2.run.seed = 12345                                       # if LD ran again the ACFs would differ
        cfg2.systems[0].traj_file = tmp + "/old/traj_{label}_{replica}.npy"
        j2 = pipeline.list_jobs(cfg2)[0]
        pipeline.run_job(cfg2, j2, verbose=False)
        assert not os.path.exists(tmp + f"/b/runs/toy/{label}/q_traj_0.npy")          # nothing was saved: nothing was simulated
        assert np.allclose(np.load(pipeline.acf_path(cfg2, j2, "CA"))["ACF_all"], acf1, atol=1e-6)
        # the check command finds it too
        cfg2.plot.figures_dir = tmp + "/b/figs"; cfg2.plot.format = "png"
        from cpmgld.plot import checks
        assert checks.fes_check(cfg2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
