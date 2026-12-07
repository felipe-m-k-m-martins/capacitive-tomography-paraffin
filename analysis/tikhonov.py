"""Tikhonov regularization of the reconstruction and choice of its parameter with the L-curve.

Simulation only. The sensitivity matrix S is the normalized one of
analysis/sensitivity.py (66 pairs, 64 x 64 grid, 3228 pixels) and the
measurements are the finite element normalized capacitance of the three PVC
test objects of simulation/ect_sensor_12_electrodes.m, as in
analysis/reconstruct.py.

The Tikhonov image is the minimizer of ||S g - lambda||^2 + mu ||g||^2:

    g_mu = (S^T S + mu I)^-1 S^T lambda.

With the singular value decomposition S = U diag(sigma) V^T and
beta = U^T lambda, this is a filtered pseudoinverse,

    g_mu = sum_i f_i beta_i / sigma_i v_i,   f_i = sigma_i^2 / (sigma_i^2 + mu),

so every value of mu is solved from one decomposition. The script sweeps mu
over many decades (written as mu / ||S||^2), and for each value computes the
residual norm ||S g_mu - lambda||, the solution norm ||g_mu|| and the image
error ||g - g_ref|| / ||g_ref||. The L-curve is the plot of log ||g_mu||
against log ||S g_mu - lambda||, and its corner, the point of largest
curvature, is the usual choice of mu when the reference image is not known.
The image error then shows how close that choice is to the best mu for these
test objects.

Five data sets are used: the FEM data and the linear data S g_ref, each
without noise and with white Gaussian noise at 40 dB SNR (same noise model and
seed as analysis/reconstruct.py), and the FEM data at 20 dB SNR, where the
noise is large enough to give the L-curve a clear corner. For the noisy sets
the script also gives the mu of the discrepancy principle, the largest mu
whose residual norm is still below the norm of the added noise. The Tikhonov image is also given after a
projection on [0, 1], to compare it with the projected Landweber image of
analysis/reconstruct.py.

Run from the repository root (after analysis/sensitivity.py):

    python analysis/tikhonov.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as rc  # noqa: E402
import sensitivity as sens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"

MU_MIN = 1e-10   # mu / ||S||^2, lower end of the sweep
MU_MAX = 1e1     # mu / ||S||^2, upper end of the sweep
N_MU = 221
EDGE_POINTS = 10  # a curvature maximum this close to the smallest mu is not a corner
LOW_SNR_DB = 20.0  # extra noise level that makes the corner of the L-curve clear
FIGURE_SET = "FEM data, 40 dB"  # data set of the images in the figure


class Tikhonov:
    """Tikhonov solutions of S g = lambda for many values of mu from one SVD."""

    def __init__(self, S):
        self.U, self.sigma, self.Vt = np.linalg.svd(S, full_matrices=False)
        self.norm2 = float(self.sigma[0] ** 2)

    def filter_factors(self, mu):
        s2 = self.sigma ** 2
        return s2 / (s2 + mu)

    def solve(self, lam, mu):
        beta = self.U.T @ lam
        f = self.filter_factors(mu)
        return self.Vt.T @ (f * beta / self.sigma)

    def norms(self, lam, mu):
        """Residual norm and solution norm for the value mu."""
        beta = self.U.T @ lam
        f = self.filter_factors(mu)
        outside = lam - self.U @ beta
        residual = np.sqrt(np.sum(((1.0 - f) * beta) ** 2) + np.sum(outside ** 2))
        solution = np.sqrt(np.sum((f * beta / self.sigma) ** 2))
        return float(residual), float(solution)


def lcurve_corner(residual, solution):
    """Index of the point of largest curvature of the L-curve (log residual, log solution norm)."""
    x = np.log(residual)
    y = np.log(solution)
    t = np.arange(x.size, dtype=float)  # the sweep is uniform in log mu
    dx, dy = np.gradient(x, t), np.gradient(y, t)
    ddx, ddy = np.gradient(dx, t), np.gradient(dy, t)
    # signed curvature; the corner, where the curve turns from the steep branch (small mu) to the
    # flat branch (large mu), has positive sign, the bend at very large mu has negative sign
    kappa = (dx * ddy - dy * ddx) / np.power(dx ** 2 + dy ** 2, 1.5)
    kappa[:2] = -np.inf
    kappa[-2:] = -np.inf
    corner = int(np.argmax(kappa))
    if corner < EDGE_POINTS:
        # largest curvature at the small mu end of the sweep: the curve has no corner inside it
        return None, kappa
    return corner, kappa


def sweep(tk, lam, g_ref, mu_rel):
    """Residual, solution norm and image errors over the sweep of mu / ||S||^2."""
    out = {"mu_rel": mu_rel, "residual": [], "solution": [], "error": [], "error_projected": []}
    for m in mu_rel:
        mu = m * tk.norm2
        g = tk.solve(lam, mu)
        r, s = tk.norms(lam, mu)
        out["residual"].append(r)
        out["solution"].append(s)
        out["error"].append(rc.image_error(g, g_ref))
        out["error_projected"].append(rc.image_error(np.clip(g, 0.0, 1.0), g_ref))
    for key in ("residual", "solution", "error", "error_projected"):
        out[key] = np.array(out[key])
    corner, kappa = lcurve_corner(out["residual"], out["solution"])
    out["corner"] = corner
    out["kappa"] = kappa
    out["best"] = int(np.argmin(out["error"]))
    out["best_projected"] = int(np.argmin(out["error_projected"]))
    return out


def data_sets(S, lam_fem, g_ref, snr_db=rc.SNR_DB, low_snr_db=LOW_SNR_DB, seed=rc.SEED):
    """Data sets with the noise norm of each one (0 for the noise free sets)."""
    rng = np.random.default_rng(seed)
    lam_lin = S @ g_ref
    out = [("FEM data", lam_fem, 0.0), ("linear data", lam_lin, 0.0)]
    for name, lam, snr in ((f"FEM data, {snr_db:g} dB", lam_fem, snr_db),
                           (f"linear data, {snr_db:g} dB", lam_lin, snr_db),
                           (f"FEM data, {low_snr_db:g} dB", lam_fem, low_snr_db)):
        noisy = rc.add_noise(lam, snr, rng)
        out.append((name, noisy, float(np.linalg.norm(noisy - lam))))
    return out


def discrepancy(r, noise_norm):
    """Index of the largest mu whose residual norm is still at or below the noise norm."""
    idx = np.flatnonzero(r["residual"] <= noise_norm)
    return int(idx[-1]) if idx.size else None


def make_figure(path, mask, g_ref, tk, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    import fem_full_pipe as fp
    import fem_sensor as fs

    fig = plt.figure(figsize=(12.5, 7.6), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    colors = {"FEM data": "#1f4e79", "linear data": "#c0392b"}

    def style(name):
        base = "FEM data" if name.startswith("FEM") else "linear data"
        if f"{LOW_SNR_DB:g} dB" in name:
            return "#7f8c8d", "-."
        return colors[base], ("--" if "dB" in name else "-")

    ax = fig.add_subplot(gs[0, 0])
    for name, r in runs.items():
        col, ls = style(name)
        ax.loglog(r["residual"], r["solution"], color=col, ls=ls, lw=1.2, label=name)
        c = r["corner"]
        if c is not None:
            ax.plot(r["residual"][c], r["solution"][c], "o", color=col, ms=5, mfc="white")
    ax.set_xlabel("Residual norm ||S g - lambda||")
    ax.set_ylabel("Solution norm ||g||")
    ax.set_title("L-curves (circle: corner, largest curvature)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")

    ax = fig.add_subplot(gs[0, 1:])
    for name, r in runs.items():
        col, ls = style(name)
        ax.semilogx(r["mu_rel"], r["error"], color=col, ls=ls, lw=1.2, label=f"{name}")
        c = r["corner"]
        if c is not None:
            ax.plot(r["mu_rel"][c], r["error"][c], "o", color=col, ms=5, mfc="white")
    r = runs[FIGURE_SET]
    ax.semilogx(r["mu_rel"], r["error_projected"], color="#2e8b57", lw=1.1, ls=":",
                label=f"{FIGURE_SET}, projected on [0, 1]")
    ax.axhline(0.824, color="#888888", lw=0.7, ls="-.", label="projected Landweber, 1000 it, FEM data (0.82)")
    ax.set_ylim(0, 2.0)
    ax.set_xlabel("mu / ||S||^2")
    ax.set_ylabel("Image error ||g - g_ref|| / ||g_ref||")
    ax.set_title("Image error against the regularization parameter (circle: L-curve corner)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)

    ext = [-fs.R_FOV, fs.R_FOV, -fs.R_FOV, fs.R_FOV]
    t = np.linspace(0, 2 * np.pi, 300)
    rf = runs[FIGURE_SET]
    c = rf["corner"]
    g_c = tk.solve(rf["lam"], rf["mu_rel"][c] * tk.norm2)
    panels = [
        ("Reference (test objects)", g_ref),
        (f"Tikhonov, {FIGURE_SET}, L-curve corner\nmu / ||S||^2 = {rf['mu_rel'][c]:.2g}, "
         f"error {rf['error'][c]:.2f}", g_c),
        (f"Same, projected on [0, 1]\nerror {rf['error_projected'][c]:.2f}", np.clip(g_c, 0.0, 1.0)),
    ]
    for k, (title, g) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        img = sens.to_image(g, mask)
        vmin = min(0.0, float(np.nanmin(img)))
        vmax = 1.0 if k == 0 else max(float(np.nanmax(img)), 1e-6)
        im = ax.imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        for ox, oy, rad in fp.TEST_OBJECTS:
            ax.add_patch(Circle((ox, oy), rad, facecolor="none", edgecolor="#ff6f61", lw=0.7, ls=":"))
        ax.plot(fs.R_FOV * np.cos(t), fs.R_FOV * np.sin(t), color="#444444", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xticks([-19, 0, 19])
        ax.set_yticks([-19, 0, 19])
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("normalized permittivity", fontsize=7)

    for a in fig.axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("Tikhonov regularization and L-curve (64 x 64 grid, simulation only)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, runs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "mu_over_norm2", "residual_norm", "solution_norm", "image_error",
                    "image_error_projected", "lcurve_corner", "best_error"])
        for name, r in runs.items():
            for k, m in enumerate(r["mu_rel"]):
                w.writerow([name, f"{m:.4g}", f"{r['residual'][k]:.6g}", f"{r['solution'][k]:.6g}",
                            f"{r['error'][k]:.5f}", f"{r['error_projected'][k]:.5f}",
                            int(k == r["corner"]), int(k == r["best"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snr", type=float, default=rc.SNR_DB, help="SNR of the noisy cases [dB]")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    S, mask = rc.load_sensitivity()
    lam_fem = rc.load_measurements()
    g_ref = rc.reference_image(mask)
    tk = Tikhonov(S)
    mu_rel = np.logspace(np.log10(MU_MIN), np.log10(MU_MAX), N_MU)
    print(f"sensitivity: {S.shape[0]} pairs x {S.shape[1]} pixels, ||S||^2 = {tk.norm2:.4g}")

    runs = {}
    for name, lam, noise_norm in data_sets(S, lam_fem, g_ref, snr_db=args.snr):
        runs[name] = sweep(tk, lam, g_ref, mu_rel)
        runs[name]["lam"] = lam
        runs[name]["noise_norm"] = noise_norm
        runs[name]["discrepancy"] = discrepancy(runs[name], noise_norm) if noise_norm > 0 else None

    print("\nmu written as mu / ||S||^2; error = ||g - g_ref|| / ||g_ref||")
    print(f"{'data':22s} {'corner mu':>10s} {'error':>7s} {'proj.':>7s} {'best mu':>10s} {'best':>7s}"
          f" {'proj. best':>10s} {'discr. mu':>10s} {'error':>7s} {'||g|| at 1e-10':>15s}")
    for name, r in runs.items():
        c, b, bp, d = r["corner"], r["best"], r["best_projected"], r["discrepancy"]
        disc = f"{r['mu_rel'][d]:10.3g} {r['error'][d]:7.3f}" if d is not None else f"{'':10s} {'':7s}"
        corner = (f"{r['mu_rel'][c]:10.3g} {r['error'][c]:7.3f} {r['error_projected'][c]:7.3f}"
                  if c is not None else f"{'none':>10s} {'':7s} {'':7s}")
        print(f"{name:22s} {corner}"
              f" {r['mu_rel'][b]:10.3g} {r['error'][b]:7.3f} {r['error_projected'][bp]:10.3f} {disc}"
              f" {r['solution'][0]:15.3g}")

    rf = runs[FIGURE_SET]
    g_c = tk.solve(rf["lam"], rf["mu_rel"][rf["corner"]] * tk.norm2)
    peaks = rc.object_peaks(g_c, mask)
    peaks_p = rc.object_peaks(np.clip(g_c, 0.0, 1.0), mask)
    print(f"\n{FIGURE_SET} at the corner: correlation {rc.correlation(g_c, g_ref):.3f}, "
          f"peaks in the 2, 3 and 4 mm objects {', '.join(f'{p:.2f}' for p in peaks)}; "
          f"projected: error {rf['error_projected'][rf['corner']]:.3f}, "
          f"correlation {rc.correlation(np.clip(g_c, 0, 1), g_ref):.3f}, "
          f"peaks {', '.join(f'{p:.2f}' for p in peaks_p)}")

    out = RESULTS / "tikhonov.csv"
    write_csv(out, runs)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "tikhonov-lcurve.png", mask, g_ref, tk, runs)


if __name__ == "__main__":
    main()
