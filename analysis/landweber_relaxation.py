"""Relaxation factor of the Landweber iteration and its convergence.

Simulation only. The sensitivity matrix S is the normalized one of
analysis/sensitivity.py (66 pairs, 64 x 64 grid, 3228 pixels) and the
measurements are the finite element normalized capacitance of the three PVC
test objects of simulation/ect_sensor_12_electrodes.m, as in
analysis/reconstruct.py.

The Landweber iteration g_{k+1} = g_k + alpha S^T (lambda - S g_k) reduces
each singular component of the error by the factor (1 - alpha sigma_i^2) per
iteration, with sigma_i the singular values of S. It converges only when
0 < alpha < 2 / sigma_1^2 = 2 / ||S||^2, and the components with small sigma_i
need about 1 / (alpha sigma_i^2) iterations. The script studies:

1. the relaxation factor written as alpha = m / ||S||^2, with m from 0.5 to 3,
   with and without the projection on [0, 1], over many iterations;
2. the number of singular components that a given number of iterations can
   recover, from the singular values of S;
3. a sweep of alpha * ||S||^2 over many decades, started from the empty image
   g_0 = 0 and with the error defined as in ECTsim,
   ||g_k - g_ref||^2 / ||g_0 - g_ref||^2, to show which values of alpha leave
   that error at 1 for 1000 iterations;
4. the value of alpha * ||S||^2 that the fixed alpha = 1e4 of the ECTsim script
   gives for the scalings of S of this model (raw sensitivity in farad, the
   normalized one and the row normalized one).

Run from the repository root (after analysis/sensitivity.py):

    python analysis/landweber_relaxation.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as rc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"

ECTSIM_ALPHA = 1e4          # alpha of the Landweber call in the ECTsim script
ECTSIM_ITERATIONS = 1000
FACTORS = [0.5, 1.0, 1.5, 1.9, 2.1, 3.0]
LONG_ITERATIONS = 20000
FLAT_TOLERANCE = 1e-3       # the ECTsim error counts as "flat at 1" within this band


def ectsim_error(g, g_ref, g0):
    """Squared image error relative to the starting image, as plotted by ECTsim."""
    return float(np.sum((g - g_ref) ** 2) / np.sum((g0 - g_ref) ** 2))


def landweber_from(S, lam, alpha, g0, n_iter, g_ref, project):
    """Landweber iteration from g0. Returns the final image, the image error and the ECTsim error per iteration."""
    g = g0.copy()
    err = np.empty(n_iter)
    err_ect = np.empty(n_iter)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(n_iter):
            g = g + alpha * (S.T @ (lam - S @ g))
            if project:
                g = np.clip(g, 0.0, 1.0)
            if not np.all(np.isfinite(g)):
                err[k:] = np.inf
                err_ect[k:] = np.inf
                break
            err[k] = rc.image_error(g, g_ref)
            err_ect[k] = ectsim_error(g, g_ref, g0)
    return g, err, err_ect


def components_recovered(sigma, m, n_iter, fraction=0.9):
    """Number of singular components whose error is reduced by at least `fraction` after n_iter iterations."""
    factor = np.abs(1.0 - m * (sigma / sigma[0]) ** 2)
    return int(np.sum(factor ** n_iter <= 1.0 - fraction))


def iterations_to(err, target):
    """First iteration (1 based) where the error is at or below target, or None."""
    idx = np.flatnonzero(err <= target)
    return int(idx[0]) + 1 if idx.size else None


def factor_study(S, lam, g_ref, n_iter):
    alpha0 = 1.0 / np.linalg.norm(S, 2) ** 2
    g_lbp = np.clip(rc.lbp(S, lam), 0.0, 1.0)
    out = []
    for m in FACTORS:
        for project in (True, False):
            _, err, _ = landweber_from(S, lam, m * alpha0, g_lbp, n_iter, g_ref, project)
            out.append({"m": m, "project": project, "curve": err})
    return out


def alpha_sweep(S, lam, g_ref, n_iter=ECTSIM_ITERATIONS, n_points=41):
    """ECTsim error after n_iter iterations from g0 = 0, for alpha ||S||^2 from 1e-10 to 3."""
    norm2 = np.linalg.norm(S, 2) ** 2
    g0 = np.zeros(S.shape[1])
    products = np.logspace(-10, np.log10(3.0), n_points)
    rows = []
    for p in products:
        row = {"alpha_norm2": float(p)}
        for project in (False, True):
            _, _, e = landweber_from(S, lam, p / norm2, g0, n_iter, g_ref, project)
            key = "projected" if project else "plain"
            row[f"final_{key}"] = float(e[-1])
            row[f"max_{key}"] = float(np.max(e))
        rows.append(row)
    return rows


def ectsim_scalings():
    """alpha ||S||^2 for alpha = 1e4 with the three scalings of S written by sensitivity.py."""
    d = np.load(RESULTS / "sensitivity_64.npz")
    out = []
    for key, name in (("S_raw", "raw sensitivity [F per pixel]"), ("S_norm", "normalized (C_full - C_empty)"),
                      ("S_rownorm", "row normalized (rows sum to 1)")):
        n = float(np.linalg.norm(d[key].astype(float), 2))
        out.append({"name": name, "norm": n, "product": ECTSIM_ALPHA * n ** 2})
    return out


def make_figure(path, study, sweep, sigma, n_iter):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=130)

    ax = axes[0]
    cmap = plt.get_cmap("viridis")
    stable = [m for m in FACTORS if m < 2]
    for r in study:
        if not r["project"] or r["m"] not in stable:
            continue
        c = cmap(stable.index(r["m"]) / max(len(stable) - 1, 1))
        ax.plot(np.arange(1, n_iter + 1), r["curve"], color=c, lw=1.3, label=f"m = {r['m']:g}")
    unstable_colors = {2.1: "#e67e22", 3.0: "#c0392b"}
    for r in study:
        if r["project"] and r["m"] > 2:
            ax.plot(np.arange(1, n_iter + 1), r["curve"], color=unstable_colors.get(r["m"], "#c0392b"),
                    lw=0.8, ls="--", alpha=0.8, label=f"m = {r['m']:g} (above 2, projected)")
    ax.axvline(ECTSIM_ITERATIONS, color="#888888", lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Image error ||g - g_ref|| / ||g_ref||")
    ax.set_title("Projected Landweber, alpha = m / ||S||^2, FEM data", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    ax = axes[1]
    ax.semilogy(np.arange(1, sigma.size + 1), (sigma / sigma[0]) ** 2, color="#1f4e79", lw=1.3,
                marker="o", ms=2.5)
    for k, ls in ((100, ":"), (1000, "--"), (n_iter, "-")):
        ax.axhline(2.3 / k, color="#c0392b", lw=0.8, ls=ls, label=f"reached in {k} iterations (m = 1)")
    ax.set_xlabel("Singular value index")
    ax.set_ylabel("(sigma_i / sigma_1)^2")
    ax.set_title("Singular values of S and the components that converge", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    ax = axes[2]
    x = np.array([r["alpha_norm2"] for r in sweep])
    ax.semilogx(x, [r["final_plain"] for r in sweep], color="#1f4e79", lw=1.3, marker="o", ms=2.5,
                label="Landweber after 1000 iterations")
    ax.semilogx(x, [r["final_projected"] for r in sweep], color="#2e8b57", lw=1.1, ls="--",
                label="projected Landweber after 1000 iterations")
    ax.axhline(1.0, color="#888888", lw=0.7, ls=":")
    ax.axvline(2.0, color="#c0392b", lw=0.8, ls=":", label="alpha ||S||^2 = 2 (stability limit)")
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("alpha ||S||^2")
    ax.set_ylabel("ECTsim error ||g - g_ref||^2 / ||g_0 - g_ref||^2")
    ax.set_title("Error from g_0 = 0 after 1000 iterations", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("Landweber relaxation factor and convergence (64 x 64 grid, simulation only)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, study, sweep, n_iter):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "alpha_times_norm2", "projection", "iterations", "image_error",
                    "ectsim_error_from_zero"])
        for r in study:
            for k in (10, 100, 1000, n_iter):
                if k <= n_iter:
                    w.writerow(["factor", r["m"], int(r["project"]), k, f"{r['curve'][k - 1]:.5g}", ""])
        for r in sweep:
            for key, proj in (("plain", 0), ("projected", 1)):
                w.writerow(["sweep", f"{r['alpha_norm2']:.4g}", proj, ECTSIM_ITERATIONS, "",
                            f"{r[f'final_{key}']:.6g}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=LONG_ITERATIONS)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    n_iter = args.iterations

    S, mask = rc.load_sensitivity()
    lam = rc.load_measurements()
    g_ref = rc.reference_image(mask)
    sigma = np.linalg.svd(S, compute_uv=False)
    print(f"sensitivity: {S.shape[0]} pairs x {S.shape[1]} pixels")
    print(f"||S|| = sigma_1 = {sigma[0]:.4g}, sigma_66 = {sigma[-1]:.4g}, "
          f"sigma_1 / sigma_66 = {sigma[0] / sigma[-1]:.4g}, 1/||S||^2 = {1 / sigma[0] ** 2:.4g}")

    print("\nsingular components reduced by 90% (out of 66), alpha = m / ||S||^2:")
    for m in (1.0, 1.9):
        counts = ", ".join(f"{k} it: {components_recovered(sigma, m, k)}" for k in (100, 1000, n_iter))
        print(f"  m = {m:g}: {counts}")

    study = factor_study(S, lam, g_ref, n_iter)
    print(f"\nimage error, FEM data, started from the LBP image ({n_iter} iterations):")
    print(f"{'m':>5s} {'projection':>10s} {'10 it':>8s} {'100 it':>8s} {'1000 it':>8s} {f'{n_iter} it':>9s}"
          f" {'it to 0.80':>11s}")
    for r in study:
        c = r["curve"]
        vals = " ".join(f"{c[k - 1]:8.3f}" if np.isfinite(c[k - 1]) else f"{'diverged':>8s}"
                        for k in (10, 100, 1000))
        last = f"{c[-1]:9.3f}" if np.isfinite(c[-1]) else f"{'diverged':>9s}"
        hit = iterations_to(c, 0.80)
        print(f"{r['m']:5g} {('yes' if r['project'] else 'no'):>10s} {vals} {last} {str(hit):>11s}")

    sweep = alpha_sweep(S, lam, g_ref)
    flat = [r["alpha_norm2"] for r in sweep if abs(r["final_plain"] - 1.0) < FLAT_TOLERANCE
            and r["max_plain"] < 1.0 + FLAT_TOLERANCE]
    print(f"\nECTsim error after {ECTSIM_ITERATIONS} iterations from g_0 = 0 (plain Landweber):")
    for r in sweep[::4]:
        print(f"  alpha ||S||^2 = {r['alpha_norm2']:9.3g}: final {r['final_plain']:10.4g}, max {r['max_plain']:10.4g}")
    if flat:
        print(f"  the error stays within {FLAT_TOLERANCE:g} of 1 for alpha ||S||^2 <= {max(flat):.3g}")

    print(f"\nalpha = {ECTSIM_ALPHA:g} (ECTsim script) with the scalings of S of this model:")
    for s in ectsim_scalings():
        print(f"  {s['name']:34s} ||S|| = {s['norm']:.4g}, alpha ||S||^2 = {s['product']:.3g}")

    out = RESULTS / "landweber_relaxation.csv"
    write_csv(out, study, sweep, n_iter)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "landweber-relaxation.png", study, sweep, sigma, n_iter)


if __name__ == "__main__":
    main()
