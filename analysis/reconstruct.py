"""Image reconstruction of the three test objects with LBP and Landweber in numpy.

Simulation only. The sensitivity matrix is the one of analysis/sensitivity.py
(empty pipe fields of the 2D finite element model, 64 x 64 grid, 3228 pixels
inside the field of view) and the measurements are the normalized capacitance
of the three PVC test objects of simulation/ect_sensor_12_electrodes.m computed
by analysis/fem_full_pipe.py.

With lambda the vector of the 66 normalized capacitances, S the normalized
sensitivity matrix (S_norm) and g the normalized permittivity of each pixel
(0 air, 1 PVC):

- linear back projection (LBP): g = S^T lambda / S^T 1;
- Landweber: g_{k+1} = P(g_k + alpha S^T (lambda - S g_k)), started from the
  LBP image, with P the projection on [0, 1] and alpha = 1 / ||S||^2, where
  ||S|| is the largest singular value of S (1000 iterations, the number used in
  the ECTsim script).

Two sets of measurements are reconstructed:

- "FEM data": the finite element normalized capacitance of the test objects;
- "linear data": S g_ref, the measurements the linear model itself predicts for
  the reference image, to separate the error of the method from the error of
  the linear model.

Both are also run with white Gaussian noise added to lambda at 40 dB SNR, the
value used in the ECTsim script. Here the noise standard deviation is the rms
value of lambda divided by 10^(SNR / 20), the same for every pair, with a fixed
random seed.

The image error is ||g - g_ref|| / ||g_ref|| over the pixels of the field of
view, the normalized permittivity error plotted by ECTsim, and the correlation
coefficient between g and g_ref is also given.

Run from the repository root (after analysis/sensitivity.py):

    python analysis/reconstruct.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fem_full_pipe as fp  # noqa: E402
import fem_sensor as fs  # noqa: E402
import sensitivity as sens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"

N_ITER = 1000
SNR_DB = 40.0
SEED = 1


def load_sensitivity(path=RESULTS / "sensitivity_64.npz"):
    """Normalized sensitivity matrix (66 x pixels) and pixel mask written by sensitivity.py."""
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} not found: run python analysis/sensitivity.py first")
    d = np.load(path)
    return d["S_norm"].astype(float), d["mask"]


def load_measurements():
    _, _, lam = sens.load_fem_pairs()
    return lam


def reference_image(mask):
    X, Y, _ = sens.pixel_grid()
    return sens.object_image(mask, X, Y)


def lbp(S, lam):
    """Linear back projection: S^T lambda divided by S^T 1, pixel by pixel."""
    return (S.T @ lam) / (S.T @ np.ones(S.shape[0]))


def landweber(S, lam, n_iter=N_ITER, alpha=None, g0=None, g_ref=None, project=True):
    """Projected Landweber iteration. Returns the image and the image error after each iteration."""
    if alpha is None:
        alpha = 1.0 / np.linalg.norm(S, 2) ** 2
    g = lbp(S, lam) if g0 is None else g0.copy()
    if project:
        g = np.clip(g, 0.0, 1.0)
    errors = np.empty(n_iter)
    for k in range(n_iter):
        g = g + alpha * (S.T @ (lam - S @ g))
        if project:
            g = np.clip(g, 0.0, 1.0)
        errors[k] = image_error(g, g_ref) if g_ref is not None else np.nan
    return g, errors


def image_error(g, g_ref):
    return float(np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref))


def correlation(g, g_ref):
    return float(np.corrcoef(g, g_ref)[0, 1])


def add_noise(lam, snr_db, rng):
    sigma = np.sqrt(np.mean(lam**2)) / 10 ** (snr_db / 20)
    return lam + rng.normal(0.0, sigma, lam.shape)


def object_peaks(g, mask):
    """Largest value of the image inside each test object (with a margin of one pixel)."""
    X, Y, _ = sens.pixel_grid()
    x, y = X[mask], Y[mask]
    peaks = []
    for ox, oy, r in fp.TEST_OBJECTS:
        inside = np.hypot(x - ox, y - oy) < r + sens.PIXEL
        peaks.append(float(g[inside].max()))
    return peaks


def run_cases(S, lam_fem, g_ref, mask, snr_db=SNR_DB, n_iter=N_ITER, seed=SEED):
    """Reconstruct the four data sets with LBP and Landweber. Returns a list of result dictionaries."""
    rng = np.random.default_rng(seed)
    lam_lin = S @ g_ref
    data = [
        ("FEM data", lam_fem),
        ("linear data", lam_lin),
        (f"FEM data, {snr_db:g} dB", add_noise(lam_fem, snr_db, rng)),
        (f"linear data, {snr_db:g} dB", add_noise(lam_lin, snr_db, rng)),
    ]
    out = []
    for name, lam in data:
        g_lbp = lbp(S, lam)
        g_lw, err = landweber(S, lam, n_iter=n_iter, g_ref=g_ref)
        for method, g, curve in (("LBP", g_lbp, None), ("Landweber", g_lw, err)):
            out.append({
                "data": name, "method": method, "image": g, "curve": curve,
                "error": image_error(g, g_ref), "correlation": correlation(g, g_ref),
                "total": float(g.sum() / g_ref.sum()), "peaks": object_peaks(g, mask),
            })
    return out



def make_figure(path, mask, g_ref, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    pick = {(r["data"], r["method"]): r for r in results}
    panels = [
        ("Reference (test objects)", g_ref, None),
        ("LBP, FEM data", pick[("FEM data", "LBP")]["image"], pick[("FEM data", "LBP")]),
        ("Landweber, FEM data", pick[("FEM data", "Landweber")]["image"], pick[("FEM data", "Landweber")]),
        ("Landweber, linear data", pick[("linear data", "Landweber")]["image"], pick[("linear data", "Landweber")]),
    ]
    fig = plt.figure(figsize=(12, 7.0), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.75])
    ext = [-fs.R_FOV, fs.R_FOV, -fs.R_FOV, fs.R_FOV]
    t = np.linspace(0, 2 * np.pi, 300)
    for k, (title, g, r) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        img = sens.to_image(g, mask)
        vmax = 1.0 if k == 0 else max(float(np.nanmax(img)), 1e-6)
        im = ax.imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=min(0.0, float(np.nanmin(img))),
                       vmax=vmax, interpolation="nearest")
        for ox, oy, rad in fp.TEST_OBJECTS:
            ax.add_patch(Circle((ox, oy), rad, facecolor="none", edgecolor="#ff6f61", lw=0.7, ls=":"))
        ax.plot(fs.R_FOV * np.cos(t), fs.R_FOV * np.sin(t), color="#444444", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xticks([-19, 0, 19])
        ax.set_yticks([-19, 0, 19])
        ax.tick_params(labelsize=7)
        sub = "" if r is None else f"\nerror {r['error']:.2f}, correlation {r['correlation']:.2f}"
        ax.set_title(title + sub, fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.1, orientation="horizontal")
        cb.ax.tick_params(labelsize=6)
        cb.locator = matplotlib.ticker.MaxNLocator(5)
        cb.update_ticks()
        cb.set_label("normalized permittivity", fontsize=7)

    ax = fig.add_subplot(gs[1, :])
    colors = {"FEM data": "#1f4e79", "linear data": "#c0392b"}
    for r in results:
        if r["method"] != "Landweber":
            continue
        base = "FEM data" if r["data"].startswith("FEM") else "linear data"
        ls = "--" if "dB" in r["data"] else "-"
        ax.plot(np.arange(1, len(r["curve"]) + 1), r["curve"], color=colors[base], ls=ls, lw=1.2,
                label=f"Landweber, {r['data']}")
    for r in results:
        if r["method"] == "LBP" and "dB" not in r["data"]:
            ax.axhline(r["error"], color=colors[r["data"]], lw=0.7, ls=":",
                       label=f"LBP, {r['data']} ({r['error']:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Image error ||g - g_ref|| / ||g_ref||")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("LBP and Landweber reconstruction of the three test objects (64 x 64 grid, simulation only)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "method", "image_error", "correlation", "total_over_reference",
                    "peak_object_2mm", "peak_object_3mm", "peak_object_4mm"])
        for r in results:
            w.writerow([r["data"], r["method"], f"{r['error']:.4f}", f"{r['correlation']:.4f}",
                        f"{r['total']:.4f}"] + [f"{p:.4f}" for p in r["peaks"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=N_ITER)
    parser.add_argument("--snr", type=float, default=SNR_DB, help="SNR of the noisy cases [dB]")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    S, mask = load_sensitivity()
    lam_fem = load_measurements()
    g_ref = reference_image(mask)
    alpha = 1.0 / np.linalg.norm(S, 2) ** 2
    print(f"sensitivity: {S.shape[0]} pairs x {S.shape[1]} pixels, alpha = 1/||S||^2 = {alpha:.4g}")

    results = run_cases(S, lam_fem, g_ref, mask, snr_db=args.snr, n_iter=args.iterations)
    print("\nobject peaks: largest value inside the 2, 3 and 4 mm objects (reference 1)")
    print(f"{'data':22s} {'method':10s} {'error':>6s} {'corr':>6s} {'total':>6s}   peaks")
    for r in results:
        peaks = " ".join(f"{p:5.2f}" for p in r["peaks"])
        print(f"{r['data']:22s} {r['method']:10s} {r['error']:6.3f} {r['correlation']:6.3f} {r['total']:6.2f}   {peaks}")

    out = RESULTS / "reconstruction.csv"
    write_csv(out, results)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "python-reconstruction.png", mask, g_ref, results)


if __name__ == "__main__":
    main()
