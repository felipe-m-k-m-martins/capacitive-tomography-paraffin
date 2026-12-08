"""Image error of the reconstruction against the signal to noise ratio of the measurements.

Simulation only. The sensitivity matrix S is the normalized one of
analysis/sensitivity.py (66 pairs, 64 x 64 grid, 3228 pixels) and the
measurements are the finite element normalized capacitance of the three PVC
test objects of simulation/ect_sensor_12_electrodes.m ("FEM data") and the
values S g_ref that the linear model gives for the reference image ("linear
data"), as in analysis/reconstruct.py.

White Gaussian noise is added to the 66 normalized capacitances with the noise
model of analysis/reconstruct.py: the standard deviation is the rms value of
lambda divided by 10^(SNR / 20), the same for every pair. The SNR goes from
20 dB to 60 dB in steps of 5 dB, with N_REAL independent noise realizations at
each level (fixed seed), and every realization is reconstructed with:

- LBP, g = S^T lambda / S^T 1;
- projected Landweber, 1000 iterations from the LBP image with
  alpha = 1 / ||S||^2 and the projection on [0, 1], as in reconstruct.py;
- Tikhonov with mu at the corner of the L-curve of that realization
  (analysis/tikhonov.py), or the smallest mu of the sweep when the L-curve has
  no corner;
- the unregularized pseudoinverse (Tikhonov with mu / ||S||^2 = 1e-10), to show
  how much of the noise the regularization removes.

For each method, data set and SNR the script gives the mean and the standard
deviation of the image error ||g - g_ref|| / ||g_ref|| and of the correlation
with the reference, and the lowest SNR at which the mean error is still within
0.05 of the noise free error. The noise is also written as a capacitance: the
standard deviation of lambda times C_full - C_empty of each pair gives the
noise of each pair in fF, and since the test objects give a lambda far below 1,
the SNR is also written relative to the full scale (lambda = 1, the full pipe).

Run from the repository root (after analysis/sensitivity.py):

    python analysis/noise_study.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as rc  # noqa: E402
import sensitivity as sens  # noqa: E402
import tikhonov as tik  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"

SNR_LIST = np.arange(20.0, 60.0 + 0.1, 5.0)
N_REAL = 20
SEED = 7
MU_PINV = 1e-10  # mu / ||S||^2 of the unregularized pseudoinverse
TOLERANCE = 0.05  # error increase over the noise free value that defines the lowest usable SNR
METHODS = ("LBP", "Landweber", "Tikhonov, L-curve", "Pseudoinverse")
FIGURE_SNR = (20.0, 30.0, 40.0, 60.0)  # SNR of the Landweber images in the figure


def noise_sigma(lam, snr_db):
    """Standard deviation of the noise added to lambda (same model as reconstruct.add_noise)."""
    return float(np.sqrt(np.mean(lam ** 2)) / 10 ** (snr_db / 20))


def landweber_batch(S, Lam, n_iter=rc.N_ITER, alpha=None):
    """Projected Landweber for many measurement vectors at once (one per column of Lam)."""
    if alpha is None:
        alpha = 1.0 / np.linalg.norm(S, 2) ** 2
    norm = S.T @ np.ones(S.shape[0])
    G = np.clip((S.T @ Lam) / norm[:, None], 0.0, 1.0)
    for _ in range(n_iter):
        G = np.clip(G + alpha * (S.T @ (Lam - S @ G)), 0.0, 1.0)
    return G


def lcurve_mu(tk, lam, mu_rel):
    """mu / ||S||^2 at the L-curve corner of one data vector, or the smallest mu without a corner."""
    res = np.empty(mu_rel.size)
    sol = np.empty(mu_rel.size)
    for k, m in enumerate(mu_rel):
        res[k], sol[k] = tk.norms(lam, m * tk.norm2)
    corner, _ = tik.lcurve_corner(res, sol)
    return float(mu_rel[0] if corner is None else mu_rel[corner])


def reconstruct_all(S, tk, Lam, mu_rel, n_iter):
    """Images of every method for the columns of Lam. Returns a dict of (pixels x columns) arrays."""
    norm = S.T @ np.ones(S.shape[0])
    images = {
        "LBP": (S.T @ Lam) / norm[:, None],
        "Landweber": landweber_batch(S, Lam, n_iter=n_iter),
        "Pseudoinverse": np.column_stack([tk.solve(Lam[:, k], MU_PINV * tk.norm2)
                                          for k in range(Lam.shape[1])]),
    }
    mus = [lcurve_mu(tk, Lam[:, k], mu_rel) for k in range(Lam.shape[1])]
    images["Tikhonov, L-curve"] = np.column_stack([tk.solve(Lam[:, k], m * tk.norm2)
                                                   for k, m in enumerate(mus)])
    return images, np.array(mus)


def run(S, lam_fem, g_ref, snr_list=SNR_LIST, n_real=N_REAL, n_iter=rc.N_ITER, seed=SEED):
    """Error statistics for every data set, method and SNR, with the noise free values."""
    tk = tik.Tikhonov(S)
    mu_rel = np.logspace(np.log10(tik.MU_MIN), np.log10(tik.MU_MAX), tik.N_MU)
    rng = np.random.default_rng(seed)
    data = {"FEM data": lam_fem, "linear data": S @ g_ref}
    rows, clean, examples = [], {}, {}
    for name, lam in data.items():
        images, _ = reconstruct_all(S, tk, lam[:, None], mu_rel, n_iter)
        for method in METHODS:
            g = images[method][:, 0]
            clean[(name, method)] = (rc.image_error(g, g_ref), rc.correlation(g, g_ref))
        for snr in snr_list:
            sigma = noise_sigma(lam, snr)
            Lam = lam[:, None] + rng.normal(0.0, sigma, (lam.size, n_real))
            images, mus = reconstruct_all(S, tk, Lam, mu_rel, n_iter)
            for method in METHODS:
                G = images[method]
                err = np.array([rc.image_error(G[:, k], g_ref) for k in range(n_real)])
                cor = np.array([rc.correlation(G[:, k], g_ref) for k in range(n_real)])
                rows.append({"data": name, "method": method, "snr": float(snr), "sigma": sigma,
                             "error_mean": float(err.mean()), "error_std": float(err.std(ddof=1)),
                             "corr_mean": float(cor.mean()), "corr_std": float(cor.std(ddof=1)),
                             "mu_median": float(np.median(mus)) if method == "Tikhonov, L-curve" else np.nan})
            examples[(name, float(snr))] = images["Landweber"][:, 0]
    return rows, clean, examples


def lowest_usable_snr(rows, clean, name, method, tol=TOLERANCE):
    """Lowest SNR from which the mean error stays within tol of the noise free error."""
    pts = sorted((r["snr"], r["error_mean"]) for r in rows if r["data"] == name and r["method"] == method)
    limit = clean[(name, method)][0] + tol
    usable = None
    for snr, err in reversed(pts):
        if err > limit:
            break
        usable = snr
    return usable


def capacitance_noise(lam_fem, snr_db):
    """Noise standard deviation of each pair in fF for the FEM data at one SNR."""
    c_empty, c_full, _ = sens.load_fem_pairs()
    return noise_sigma(lam_fem, snr_db) * (c_full - c_empty) * 1e15


def make_figure(path, mask, g_ref, rows, clean, examples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    import fem_full_pipe as fp
    import fem_sensor as fs

    fig = plt.figure(figsize=(12.5, 8.0), dpi=130)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])
    colors = {"LBP": "#7f8c8d", "Landweber": "#1f4e79", "Tikhonov, L-curve": "#2e8b57",
              "Pseudoinverse": "#c0392b"}

    for col, (key, label, ylim) in enumerate((("error", "Image error ||g - g_ref|| / ||g_ref||", (0, 2.0)),
                                              ("corr", "Correlation with the reference", (0, 1.0)))):
        ax = fig.add_subplot(gs[0, 2 * col:2 * col + 2])
        for name, ls in (("FEM data", "-"), ("linear data", "--")):
            for method in METHODS:
                sel = sorted((r for r in rows if r["data"] == name and r["method"] == method),
                             key=lambda r: r["snr"])
                snr = np.array([r["snr"] for r in sel])
                m = np.array([r[f"{key}_mean"] for r in sel])
                s = np.array([r[f"{key}_std"] for r in sel])
                ax.plot(snr, m, color=colors[method], ls=ls, lw=1.3, marker="o", ms=3,
                        label=f"{method}, {name}")
                ax.fill_between(snr, m - s, m + s, color=colors[method], alpha=0.12, lw=0)
        ax.set_xlabel("SNR of the normalized capacitance [dB]")
        ax.set_ylabel(label)
        ax.set_ylim(*ylim)
        ax.set_xticks(SNR_LIST)
        if col == 0:
            ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
            ax.set_title(f"Mean over {N_REAL} noise realizations (band: one standard deviation)", fontsize=9)
        else:
            ax.set_title("Solid: FEM data, dashed: linear data", fontsize=9)

    ext = [-fs.R_FOV, fs.R_FOV, -fs.R_FOV, fs.R_FOV]
    t = np.linspace(0, 2 * np.pi, 300)
    for k, snr in enumerate(FIGURE_SNR):
        ax = fig.add_subplot(gs[1, k])
        g = examples[("FEM data", snr)]
        img = sens.to_image(g, mask)
        im = ax.imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=0.0,
                       vmax=max(float(np.nanmax(img)), 1e-6), interpolation="nearest")
        for ox, oy, rad in fp.TEST_OBJECTS:
            ax.add_patch(Circle((ox, oy), rad, facecolor="none", edgecolor="#ff6f61", lw=0.7, ls=":"))
        ax.plot(fs.R_FOV * np.cos(t), fs.R_FOV * np.sin(t), color="#444444", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xticks([-19, 0, 19])
        ax.set_yticks([-19, 0, 19])
        ax.tick_params(labelsize=7)
        ax.set_title(f"Landweber, FEM data, {snr:g} dB\nerror {rc.image_error(g, g_ref):.2f}", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)

    for a in fig.axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("Image error against the SNR of the measurements (64 x 64 grid, simulation only)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, rows, clean):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "method", "snr_db", "noise_sigma", "error_mean", "error_std",
                    "correlation_mean", "correlation_std", "mu_over_norm2_median"])
        for (name, method), (err, cor) in clean.items():
            w.writerow([name, method, "inf", "0", f"{err:.5f}", "0", f"{cor:.5f}", "0", ""])
        for r in rows:
            mu = "" if np.isnan(r["mu_median"]) else f"{r['mu_median']:.3g}"
            w.writerow([r["data"], r["method"], f"{r['snr']:g}", f"{r['sigma']:.4g}",
                        f"{r['error_mean']:.5f}", f"{r['error_std']:.5f}",
                        f"{r['corr_mean']:.5f}", f"{r['corr_std']:.5f}", mu])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--realizations", type=int, default=N_REAL)
    parser.add_argument("--iterations", type=int, default=rc.N_ITER)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    S, mask = rc.load_sensitivity()
    lam_fem = rc.load_measurements()
    g_ref = rc.reference_image(mask)
    print(f"sensitivity: {S.shape[0]} pairs x {S.shape[1]} pixels; {args.realizations} realizations per SNR")

    rows, clean, examples = run(S, lam_fem, g_ref, n_real=args.realizations, n_iter=args.iterations)

    print("\nimage error, mean (standard deviation); 'inf' is the noise free value")
    header = f"{'data':12s} {'method':18s} {'inf':>7s}" + "".join(f"{s:>14g}" for s in SNR_LIST)
    print(header)
    for name in ("FEM data", "linear data"):
        for method in METHODS:
            sel = {r["snr"]: r for r in rows if r["data"] == name and r["method"] == method}
            line = f"{name:12s} {method:18s} {clean[(name, method)][0]:7.3f}"
            line += "".join(f"{sel[s]['error_mean']:7.3f} ({sel[s]['error_std']:.3f})" for s in SNR_LIST)
            print(line)

    print(f"\nlowest SNR with a mean error within {TOLERANCE} of the noise free error")
    for name in ("FEM data", "linear data"):
        for method in METHODS:
            snr = lowest_usable_snr(rows, clean, name, method)
            print(f"{name:12s} {method:18s} {'above 60' if snr is None else f'{snr:g}'} dB")

    c_empty, c_full, _ = sens.load_fem_pairs()
    dC = (c_full - c_empty) * 1e15
    rms = float(np.sqrt(np.mean(lam_fem ** 2)))
    print(f"\nrms of the FEM data lambda = {rms:.4g}: an SNR of x dB here is a noise of x + "
          f"{-20 * np.log10(rms):.1f} dB below the full scale (lambda = 1, full pipe)")
    print("\nnoise of the FEM data written as a capacitance (sigma times C_full - C_empty) [fF]")
    print(f"{'SNR':>5s} {'sigma':>9s} {'smallest pair':>14s} {'largest pair':>13s}")
    for snr in SNR_LIST:
        c = capacitance_noise(lam_fem, snr)
        print(f"{snr:5g} {noise_sigma(lam_fem, snr):9.3g} {c[np.argmin(dC)]:14.3g} {c[np.argmax(dC)]:13.3g}")

    out = RESULTS / "noise_study.csv"
    write_csv(out, rows, clean)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "noise-study.png", mask, g_ref, rows, clean, examples)


if __name__ == "__main__":
    main()
