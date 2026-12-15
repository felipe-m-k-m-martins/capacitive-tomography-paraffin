"""Unit tests of the Python scripts in analysis/.

The tests check the building blocks of each script (finite element solver,
sensitivity matrices, reconstruction methods, Tikhonov filter, noise model,
thickness estimates and settling time) on small cases with known answers,
check that the CSV files in analysis/results/ agree with each other, and
rerun a few of the stored results.

Set ECT_FULL=1 to also rerun the finite element model on the mesh of the
script (about 10 s more). The frame rate rerun needs ngspice and is skipped
without it unless REQUIRE_NGSPICE=1.
"""
import csv
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
RESULTS = ANALYSIS / "results"
sys.path.insert(0, str(ANALYSIS))

import fem_sensor as fs  # noqa: E402
import fem_full_pipe as fp  # noqa: E402
import sensitivity as sens  # noqa: E402
import reconstruct as rc  # noqa: E402
import landweber_relaxation as lr  # noqa: E402
import tikhonov as tik  # noqa: E402
import noise_study as ns  # noqa: E402
import wall_deposit as wd  # noqa: E402
import frame_rate as fr  # noqa: E402

HAVE_NGSPICE = shutil.which("ngspice") is not None
FULL = os.environ.get("ECT_FULL") == "1"

needs_ngspice = pytest.mark.skipif(
    not HAVE_NGSPICE and os.environ.get("REQUIRE_NGSPICE") != "1",
    reason="ngspice not installed",
)


def read_csv(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def read_matrix(name):
    rows = read_csv(name)
    return np.array([[float(r[f"e{j + 1}_pF"]) for j in range(fs.N_ELECTRODES)] for r in rows]) * 1e-12


def mutual_by_separation(C):
    return {s: m for s, m, _, _ in fs.by_separation(C)}


# Finite element model of the cross-section


@pytest.fixture(scope="module")
def coarse_mesh():
    return fs.build_mesh(step_deg=1.0, max_area=1.0)


@pytest.fixture(scope="module")
def coarse_empty(coarse_mesh):
    mesh, region = coarse_mesh
    return fs.solve_capacitance(mesh, region)


def test_geometry_of_the_script():
    # values of simulation/ect_sensor_12_electrodes.m
    assert fs.N_ELECTRODES == 12
    assert fs.ELECTRODE_WIDTH_DEG == 26.0
    assert fs.R_OUTER == 23.5
    assert fs.ELECTRODE_THICKNESS == 2.0
    assert fs.HEIGHT_M == 0.100
    assert fp.EPS_EMPTY == 1.0 and fp.EPS_FULL == 4.0
    assert len(fp.PAIRS) == 66


def test_electrode_boundaries(coarse_mesh):
    mesh, _ = coarse_mesh
    electrodes, screen = fs.classify_boundary(mesh)
    assert len(electrodes) == fs.N_ELECTRODES
    lengths = []
    for facets in electrodes:
        p = mesh.p[:, mesh.facets[:, facets]]
        lengths.append(np.hypot(*(p[:, 0] - p[:, 1])).sum())
    # inner face of 26 degrees at 21.5 mm plus the two radial sides of 2 mm
    expected = np.radians(fs.ELECTRODE_WIDTH_DEG) * fs.R_ELECTRODE_IN + 2 * fs.ELECTRODE_THICKNESS
    assert lengths == pytest.approx([expected] * fs.N_ELECTRODES, rel=0.002)
    assert len(screen) > 0


def test_capacitance_matrix_properties(coarse_empty):
    C = coarse_empty
    assert fs.reciprocity_error(C) < 1e-8
    off = ~np.eye(fs.N_ELECTRODES, dtype=bool)
    assert np.all(C[off] > 0)
    # the self capacitance includes the screen, so it is larger than the sum of the mutual terms
    assert np.all(np.diag(C) > C.sum(axis=1) - np.diag(C))
    # rotating by one electrode gives the same matrix
    rolled = np.roll(np.roll(C, 1, axis=0), 1, axis=1)
    assert np.max(np.abs(rolled - C) / np.abs(C)) < 0.01


def test_coarse_mesh_agrees_with_stored_matrix(coarse_empty):
    stored = mutual_by_separation(read_matrix("fem_empty_pipe.csv"))
    coarse = mutual_by_separation(coarse_empty)
    for s in range(1, 7):
        assert coarse[s] == pytest.approx(stored[s], rel=0.03)


def test_full_pipe_ratio_on_coarse_mesh(coarse_mesh, coarse_empty):
    mesh, region = coarse_mesh
    C_full = fs.solve_capacitance(mesh, region, eps_fov=fp.EPS_FULL)
    ratio = fs.by_separation(C_full)[5][1] / fs.by_separation(coarse_empty)[5][1]
    assert ratio == pytest.approx(3.97, rel=0.02)
    # a uniform filling with the wall permittivity gives a capacitance proportional to it
    C_one = fs.solve_capacitance(mesh, region, eps_fov=1.0, eps_pvc=1.0)
    C_two = fs.solve_capacitance(mesh, region, eps_fov=2.0, eps_pvc=2.0)
    assert np.allclose(C_two, 2 * C_one, rtol=1e-9)


@pytest.mark.skipif(not FULL, reason="set ECT_FULL=1 to rerun on the mesh of the script")
def test_rerun_empty_pipe_matrix():
    mesh, region = fs.build_mesh()
    C = fs.solve_capacitance(mesh, region)
    assert np.allclose(C, read_matrix("fem_empty_pipe.csv"), rtol=1e-4)


# Stored finite element results


def test_stored_matrices():
    empty = read_matrix("fem_empty_pipe.csv")
    full = read_matrix("fem_full_pipe.csv")
    for C in (empty, full):
        assert fs.reciprocity_error(C) < 1e-4
    sep_empty = mutual_by_separation(empty)
    # range of the ECTsim model: about 20 fF to about 6 pF
    assert 15e-15 < sep_empty[6] < 25e-15
    assert 5e-12 < sep_empty[1] < 7e-12
    assert np.all(full > empty)


def test_normalized_capacitance_file():
    rows = read_csv("fem_normalized_capacitance.csv")
    assert len(rows) == 66
    assert [(int(r["transmitter"]) - 1, int(r["receiver"]) - 1) for r in rows] == fp.PAIRS
    empty = read_matrix("fem_empty_pipe.csv")
    full = read_matrix("fem_full_pipe.csv")
    for r, (i, j) in zip(rows, fp.PAIRS):
        assert int(r["separation"]) == min(j - i, 12 - (j - i))
        assert float(r["C_empty_fF"]) * 1e-15 == pytest.approx(empty[i, j], rel=1e-4)
        assert float(r["C_full_fF"]) * 1e-15 == pytest.approx(full[i, j], rel=1e-4)
        lam = fp.normalized(float(r["C_objects_fF"]), float(r["C_empty_fF"]), float(r["C_full_fF"]))
        assert lam == pytest.approx(float(r["normalized"]), abs=2e-4)
    lam = np.array([float(r["normalized"]) for r in rows])
    assert -0.02 < lam.min() < 0 and 0.07 < lam.max() < 0.09


def test_normalized_formula():
    assert fp.normalized(1.0, 1.0, 4.0) == 0.0
    assert fp.normalized(4.0, 1.0, 4.0) == 1.0
    assert fp.normalized(2.5, 1.0, 4.0) == 0.5


# Sensitivity matrices


@pytest.fixture(scope="module")
def stored_sensitivity():
    return np.load(RESULTS / "sensitivity_64.npz")


def test_pixel_grid():
    X, Y, mask = sens.pixel_grid()
    assert X.shape == (sens.GRID, sens.GRID)
    assert mask.sum() == 3228
    assert sens.PIXEL == pytest.approx(2 * 19.0 / 64)
    lookup = sens.nearest_pixel_lookup(mask)
    assert lookup.min() == 0 and lookup.max() == mask.sum() - 1
    assert np.array_equal(lookup[mask], np.arange(mask.sum()))


def test_object_image_area():
    X, Y, mask = sens.pixel_grid()
    g = sens.object_image(mask, X, Y)
    area = g.sum() * sens.PIXEL ** 2
    expected = sum(np.pi * r ** 2 for _, _, r in fp.TEST_OBJECTS)
    assert area == pytest.approx(expected, rel=0.01)
    assert g.min() >= 0 and g.max() <= 1


def test_sensitivity_file(stored_sensitivity):
    d = stored_sensitivity
    assert d["S_raw"].shape == (66, 3228)
    assert np.array_equal(d["mask"], sens.pixel_grid()[2])
    assert [(int(i) - 1, int(j) - 1) for i, j in d["pairs"]] == fp.PAIRS
    c_empty, c_full, _ = sens.load_fem_pairs()
    S_raw = d["S_raw"].astype(float)
    S_norm = d["S_norm"].astype(float)
    assert np.allclose(S_norm, S_raw / (c_full - c_empty)[:, None], rtol=1e-4, atol=1e-6)
    assert np.allclose(d["S_rownorm"].astype(float).sum(axis=1), 1.0, atol=1e-4)
    # linear estimate of the full pipe: close to 1 for the opposite pairs
    seps = np.array([min(j - i, 12 - (j - i)) for i, j in fp.PAIRS])
    assert S_norm[seps == 6].sum(axis=1).mean() == pytest.approx(1.01, abs=0.01)


def test_linear_prediction_of_the_test_objects(stored_sensitivity):
    S = stored_sensitivity["S_norm"].astype(float)
    mask = stored_sensitivity["mask"]
    g_ref = rc.reference_image(mask)
    lam_lin = S @ g_ref
    lam_fem = rc.load_measurements()
    assert np.corrcoef(lam_lin, lam_fem)[0, 1] > 0.999
    slope = np.dot(lam_lin, lam_fem) / np.dot(lam_lin, lam_lin)
    assert slope == pytest.approx(0.42, abs=0.01)


# Reconstruction methods on a small problem with a known answer


@pytest.fixture(scope="module")
def small_problem():
    rng = np.random.default_rng(0)
    S = np.abs(rng.normal(size=(40, 25)))
    g_true = rng.uniform(0.0, 1.0, 25)
    return S, g_true, S @ g_true


def test_lbp_of_a_uniform_image(small_problem):
    S, _, _ = small_problem
    g = rc.lbp(S, S @ np.ones(S.shape[1]))
    assert np.all(g > 0)
    assert rc.lbp(S, S.sum(axis=1)) == pytest.approx(g)
    assert np.allclose(rc.lbp(S, np.zeros(S.shape[0])), 0.0)


def test_landweber_converges_on_an_overdetermined_problem(small_problem):
    S, g_true, lam = small_problem
    g, err = rc.landweber(S, lam, n_iter=20000, alpha=1.9 / np.linalg.norm(S, 2) ** 2, g_ref=g_true)
    assert rc.image_error(g, g_true) < 1e-3
    assert err[-1] < err[0]
    assert g.min() >= 0 and g.max() <= 1


def test_landweber_projection_keeps_the_bounds(small_problem):
    S, g_true, lam = small_problem
    g, _ = rc.landweber(S, 3 * lam, n_iter=200)
    assert g.min() >= 0 and g.max() <= 1
    g_free, _ = rc.landweber(S, 3 * lam, n_iter=200, project=False)
    assert g_free.max() > 1


def test_error_measures():
    g = np.array([0.0, 1.0, 0.5])
    assert rc.image_error(g, g) == 0
    assert rc.image_error(np.zeros(3), g) == 1
    assert rc.correlation(2 * g + 1, g) == pytest.approx(1.0)


def test_noise_model():
    rng = np.random.default_rng(5)
    lam = np.linspace(0.0, 0.1, 66)
    noisy = np.array([rc.add_noise(lam, 20.0, rng) - lam for _ in range(4000)])
    sigma = ns.noise_sigma(lam, 20.0)
    assert sigma == pytest.approx(np.sqrt(np.mean(lam ** 2)) / 10)
    assert noisy.std() == pytest.approx(sigma, rel=0.02)
    assert ns.noise_sigma(lam, 40.0) == pytest.approx(sigma / 10)


def test_landweber_batch_matches_single_runs(small_problem):
    S, g_true, lam = small_problem
    Lam = np.column_stack([lam, 0.5 * lam, lam + 0.1])
    G = ns.landweber_batch(S, Lam, n_iter=50)
    for k in range(Lam.shape[1]):
        g, _ = rc.landweber(S, Lam[:, k], n_iter=50)
        assert np.allclose(G[:, k], g)


def test_rerun_reconstruction(stored_sensitivity):
    S = stored_sensitivity["S_norm"].astype(float)
    mask = stored_sensitivity["mask"]
    g_ref = rc.reference_image(mask)
    results = rc.run_cases(S, rc.load_measurements(), g_ref, mask)
    stored = {(r["data"], r["method"]): r for r in read_csv("reconstruction.csv")}
    for r in results:
        row = stored[(r["data"], r["method"])]
        assert r["error"] == pytest.approx(float(row["image_error"]), abs=2e-4)
        assert r["correlation"] == pytest.approx(float(row["correlation"]), abs=2e-4)


# Landweber relaxation factor


def test_relaxation_helpers():
    sigma = np.array([1.0, 0.5, 0.1, 0.01])
    # (1 - m sigma^2)^n below 0.1: 1 - 0 = 1 component at once, 0.75^n, 0.99^n, 0.9999^n
    assert lr.components_recovered(sigma, 1.0, 1) == 1
    assert lr.components_recovered(sigma, 1.0, 10) == 2
    assert lr.components_recovered(sigma, 1.0, 300) == 3
    assert lr.iterations_to(np.array([0.9, 0.85, 0.8, 0.7]), 0.8) == 3
    assert lr.iterations_to(np.array([0.9, 0.85]), 0.8) is None
    g0 = np.zeros(3)
    g_ref = np.array([1.0, 0.0, 1.0])
    assert lr.ectsim_error(g0, g_ref, g0) == 1.0
    assert lr.ectsim_error(g_ref, g_ref, g0) == 0.0


def test_plain_landweber_stability_limit(small_problem):
    S, g_true, lam = small_problem
    norm2 = np.linalg.norm(S, 2) ** 2
    g0 = np.zeros(S.shape[1])
    _, err_stable, _ = lr.landweber_from(S, lam, 1.9 / norm2, g0, 500, g_true, project=False)
    _, err_unstable, _ = lr.landweber_from(S, lam, 2.1 / norm2, g0, 500, g_true, project=False)
    assert err_stable[-1] < err_stable[0]
    assert err_unstable[-1] > 100 * err_unstable[0]


def test_ectsim_alpha_with_the_raw_sensitivity():
    out = {o["name"].split()[0]: o for o in lr.ectsim_scalings()}
    # alpha = 1e4 leaves the image unchanged with S in farad per pixel and diverges with the normalized ones
    assert out["raw"]["product"] < 1e-20
    assert out["normalized"]["product"] > 2
    assert out["row"]["product"] > 2


def test_relaxation_file():
    rows = [r for r in read_csv("landweber_relaxation.csv") if r["study"] == "factor"]
    final = {}
    for r in rows:
        key = (float(r["alpha_times_norm2"]), r["projection"])
        final[key] = max(final.get(key, (0, 0)), (int(r["iterations"]), float(r["image_error"])))
    # with the projection, m = 1.9 reaches a lower error than m = 1
    assert final[(1.9, "1")][1] < final[(1.0, "1")][1]


# Tikhonov regularization


def test_tikhonov_matches_the_normal_equations(small_problem):
    S, g_true, lam = small_problem
    tk = tik.Tikhonov(S)
    assert tk.norm2 == pytest.approx(np.linalg.norm(S, 2) ** 2)
    for mu in (1e-6, 1e-2, 10.0):
        direct = np.linalg.solve(S.T @ S + mu * np.eye(S.shape[1]), S.T @ lam)
        g = tk.solve(lam, mu)
        assert np.allclose(g, direct, rtol=1e-6, atol=1e-9)
        r, s = tk.norms(lam, mu)
        assert r == pytest.approx(np.linalg.norm(S @ g - lam), rel=1e-6, abs=1e-12)
        assert s == pytest.approx(np.linalg.norm(g), rel=1e-6)
    assert np.allclose(tk.solve(lam, 1e-12), g_true, atol=1e-6)


def test_lcurve_corner_of_a_synthetic_curve():
    # an L-shaped curve: steep branch, then a flat branch, joined at index 60
    t = np.arange(121)
    x = np.where(t < 60, 1e-3 * (t - 60), (t - 60) * 0.05)
    y = np.where(t < 60, -(t - 60) * 0.05, 1e-3 * -(t - 60))
    corner, _ = tik.lcurve_corner(np.exp(x), np.exp(y))
    assert abs(corner - 60) <= 2
    # a straight line has no corner
    corner, _ = tik.lcurve_corner(np.exp(np.linspace(0, 1, 50)), np.exp(np.linspace(1, 0, 50)))
    assert corner is None or corner >= tik.EDGE_POINTS


def test_discrepancy_index():
    r = {"residual": np.array([0.1, 0.2, 0.3, 0.4])}
    assert tik.discrepancy(r, 0.25) == 1
    assert tik.discrepancy(r, 0.05) is None


def test_rerun_tikhonov_corner(stored_sensitivity):
    S = stored_sensitivity["S_norm"].astype(float)
    g_ref = rc.reference_image(stored_sensitivity["mask"])
    tk = tik.Tikhonov(S)
    mu_rel = np.logspace(np.log10(tik.MU_MIN), np.log10(tik.MU_MAX), tik.N_MU)
    sets = {name: lam for name, lam, _ in tik.data_sets(S, rc.load_measurements(), g_ref)}
    stored = [r for r in read_csv("tikhonov.csv") if r["data"] == "FEM data, 40 dB"]
    r = tik.sweep(tk, sets["FEM data, 40 dB"], g_ref, mu_rel)
    corner = [float(row["mu_over_norm2"]) for row in stored if row["lcurve_corner"] == "1"]
    assert len(corner) == 1
    assert mu_rel[r["corner"]] == pytest.approx(corner[0], rel=0.01)
    assert r["error"][r["corner"]] == pytest.approx(0.881, abs=0.001)


# Wall deposit and bubble


def test_thickness_of_an_ideal_deposit_image():
    mask = sens.pixel_grid()[2]
    for t in (1.0, 3.0, 5.0, 10.0):
        g = wd.deposit_reference(mask, t)
        # the pixels inside r = 19 mm cover a slightly different area than the circle
        assert wd.thickness_from_area(g) == pytest.approx(t, abs=0.1)
        assert wd.thickness_from_profile(g, mask) == pytest.approx(t, abs=sens.PIXEL)
    assert wd.thickness_from_area(np.zeros(mask.sum())) == 0.0
    assert wd.thickness_from_area(np.ones(mask.sum())) == pytest.approx(fs.R_FOV, rel=0.02)


def test_diameter_of_an_ideal_bubble_image():
    mask = sens.pixel_grid()[2]
    for x, y, rad in wd.BUBBLES:
        g = wd.bubble_reference(mask, x, y, rad)
        assert wd.bubble_diameter(g) == pytest.approx(2 * rad, abs=0.05)


def test_permittivity_values_have_a_source():
    text = (ROOT / "README.md").read_text()
    assert wd.EPS_WAX_RANGE[0] <= wd.EPS_WAX <= wd.EPS_WAX_RANGE[1]
    assert "10.1155/2016/7390470" in text
    assert wd.EPS_GAS == 1.0


def test_wall_deposit_file():
    rows = [r for r in read_csv("wall_deposit.csv")
            if r["scenario"] == "wall deposit" and r["noise"] == "none" and r["eps_wax"] == "2.2"]
    lam = [float(r["lambda_mean"]) for r in rows if r["method"] == "Landweber"]
    thick = [float(r["thickness_or_diameter_mm"]) for r in rows if r["method"] == "Landweber"]
    assert thick == sorted(thick) and len(thick) == 10
    # the mean normalized capacitance grows with the thickness of the deposit
    assert all(b > a for a, b in zip(lam, lam[1:]))


# Frame rate


def test_settling_of_a_first_order_step():
    tau, dt, period, tsw = 100e-6, 0.1e-6, 2e-6, 100e-6
    t = np.arange(0.0, 3e-3, dt)
    v = np.where(t < tsw, 1.0, np.exp(-(t - tsw) / tau))
    tol = {"a": 1e-2, "b": 1e-3}
    times, final, ripple = fr.settling(t, v, tsw, period, dt, tol)
    assert final == pytest.approx(0.0, abs=1e-6)
    assert ripple < 1e-6
    # the period average lags the step by half a period
    for name, tl in tol.items():
        assert times[name] == pytest.approx(tau * math.log(1 / tl) + period / 2, abs=2 * period)


def test_frame_rate_file():
    rows = [r for r in read_csv("frame_rate.csv") if r["tolerance"]]
    for r in rows:
        t_pair = float(r["t_pair_us"]) * 1e-6
        assert float(r["fps_one_channel"]) == pytest.approx(1 / (fr.N_PAIRS * t_pair))
        assert float(r["fps_parallel"]) == pytest.approx(1 / (fr.N_PATTERNS * t_pair))
    assert fr.N_PAIRS == 66 and fr.N_PATTERNS == 11


@needs_ngspice
def test_rerun_frame_rate_case():
    # charge/discharge with Rf Cf = 30 us, step from 6 pF to 20 fF
    times, _, _, _ = fr.simulate_case("charge/discharge", 5, fr.C_ADJ, fr.C_OPP, 0.75 / 1e-12)
    stored = [r for r in read_csv("frame_rate.csv")
              if r["chain"] == "charge/discharge" and r["speed_factor"] == "5" and r["from_pF"] == "6.0"]
    assert times["0.1%"] * 1e6 == pytest.approx(float(stored[0]["settle_0p1pct_us"]), rel=0.01)
