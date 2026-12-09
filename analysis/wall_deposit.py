"""Wall deposit and gas bubble scenarios, and the deposit thickness estimated from the image.

Simulation only. The sensor geometry, the PVC wall and the solver are the ones
of analysis/fem_sensor.py (geometry of simulation/ect_sensor_12_electrodes.m).
Two scenarios with paraffin wax are added inside the field of view (r < 19 mm):

- wall deposit: an annular layer of wax on the inner wall, thickness t from
  1 mm to 10 mm, with gas (relative permittivity 1) in the core;
- gas bubble: a void of gas inside a pipe full of gelled wax, centred bubbles
  of 4, 8 and 12 mm diameter and an 8 mm bubble at (11, 0) mm.

Relative permittivities: wax 2.2, the middle of the range 1.9 to 2.5 given by
Li et al. (2016) for wax; gas 1, the value used for air in the ECTsim script.
Both ends of the wax range are also run for one deposit thickness.

For each case the capacitance of the 66 pairs is normalized with two
calibrations on the same mesh, pipe full of gas (0) and pipe full of wax (1):

    lambda = (C - C_gas) / (C_wax - C_gas).

The images are reconstructed with the normalized sensitivity matrix of
analysis/sensitivity.py (air to PVC step) by LBP and by projected Landweber
(1000 iterations, alpha = 1.9 / ||S||^2, the value suggested by
analysis/landweber_relaxation.py). The deposit thickness is then estimated
from each image in two ways:

- area method: the deposit area is the sum of the image times the pixel area,
  and t = R - sqrt(R^2 - A / pi), with R = 19 mm;
- profile method: the image is averaged over the angle in rings of one pixel,
  and t = R - r at the outermost radius where the profile drops below 0.5.

For the bubbles, the void area is the sum of (1 - g) times the pixel area,
and the equivalent diameter is 2 sqrt(A / pi).

Run from the repository root (after analysis/sensitivity.py):

    python analysis/wall_deposit.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import triangle
from scipy.sparse.linalg import splu
from skfem import Basis, ElementTriP0, ElementTriP2, MeshTri, asm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fem_full_pipe as fp  # noqa: E402
import fem_sensor as fs  # noqa: E402
import reconstruct as rc  # noqa: E402
import sensitivity as sens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"

EPS_GAS = 1.0
EPS_WAX = 2.2                 # middle of 1.9 to 2.5, Li et al. (2016)
EPS_WAX_RANGE = (1.9, 2.5)    # ends of the range, run for one thickness
THICKNESS_MM = np.arange(1.0, 10.0 + 0.1, 1.0)
RANGE_THICKNESS_MM = 5.0
BUBBLES = [(0.0, 0.0, 2.0), (0.0, 0.0, 4.0), (0.0, 0.0, 6.0), (11.0, 0.0, 4.0)]  # (x, y, radius) mm
ALPHA_FACTOR = 1.9
N_ITER = 1000
SNR_DB = 40.0
SEED = 3


def build_mesh(loops_inside, step_deg=0.5, max_area=0.25):
    """Mesh of the sensor with extra closed loops inside the field of view as internal boundaries."""
    loops = [fp.outer_boundary(step_deg), fs.arc(fs.R_FOV, 0.0, 360.0, step_deg)] + loops_inside
    vertices, segments, offset = [], [], 0
    for loop in loops:
        vertices.append(loop)
        segments.append(fp.closed_loop(loop, offset))
        offset += len(loop)
    geom = {"vertices": np.vstack(vertices), "segments": np.vstack(segments)}
    t = triangle.triangulate(geom, f"pq30a{max_area}")
    mesh = MeshTri(np.ascontiguousarray(t["vertices"].T), np.ascontiguousarray(t["triangles"].T))
    centroid = mesh.p[:, mesh.t].mean(axis=1)
    return mesh, centroid


def deposit_mesh():
    """One mesh with circles at r = 19 - t for every thickness, so all deposits share the mesh."""
    loops = [fs.arc(fs.R_FOV - t, 0.0, 360.0, 1.0) for t in THICKNESS_MM]
    return build_mesh(loops)


def bubble_mesh():
    loops = [fs.arc(r, 0.0, 360.0, 3.0) + np.array([x, y]) for x, y, r in BUBBLES]
    return build_mesh(loops)


class Solver:
    """Capacitance matrix of the sensor for any permittivity per element (same method as fem_sensor)."""

    def __init__(self, mesh, centroid):
        self.mesh = mesh
        self.basis = Basis(mesh, ElementTriP2())
        self.basis0 = self.basis.with_element(ElementTriP0())
        self.r = np.hypot(centroid[0], centroid[1])
        self.xy = centroid
        electrode_facets, screen_facets = fs.classify_boundary(mesh)
        self.electrode_dofs = [self.basis.get_dofs(facets=f).all() for f in electrode_facets]
        all_electrode = np.unique(np.concatenate(self.electrode_dofs))
        screen = np.setdiff1d(self.basis.get_dofs(facets=screen_facets).all(), all_electrode)
        self.fixed = np.unique(np.concatenate([all_electrode, screen]))
        self.free = np.setdiff1d(np.arange(self.basis.N), self.fixed)

    def capacitance(self, eps_fov_elem):
        """eps_fov_elem gives the permittivity of every element; elements outside r = 19 mm are PVC."""
        eps = np.where(self.r < fs.R_FOV, eps_fov_elem, fs.EPS_PVC)
        K = asm(fs.laplace_eps, self.basis, eps=self.basis0.interpolate(eps)).tocsr()
        Kff = splu(K[self.free][:, self.free].tocsc())
        Kfd = K[self.free][:, self.fixed]
        C = np.zeros((fs.N_ELECTRODES, fs.N_ELECTRODES))
        for i in range(fs.N_ELECTRODES):
            u = np.zeros(self.basis.N)
            u[self.electrode_dofs[i]] = 1.0
            u[self.free] = Kff.solve(-(Kfd @ u[self.fixed]))
            reaction = K @ u
            for j in range(fs.N_ELECTRODES):
                q = fs.EPS0 * reaction[self.electrode_dofs[j]].sum() * fs.HEIGHT_M
                C[i, j] = q if i == j else -q
        return fp.pair_values(C)

    def uniform(self, eps):
        return np.full(self.r.size, eps)

    def deposit(self, t, eps_wax=EPS_WAX):
        return np.where(self.r > fs.R_FOV - t, eps_wax, EPS_GAS)

    def bubble(self, x, y, rad, eps_wax=EPS_WAX):
        inside = np.hypot(self.xy[0] - x, self.xy[1] - y) < rad
        return np.where(inside, EPS_GAS, eps_wax)


def covered_fraction(mask, inside):
    """Fraction of each pixel where inside(x, y) is true, sampled on 8 x 8 points per pixel."""
    X, Y, _ = sens.pixel_grid()
    sub = 8
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    g = np.zeros_like(X)
    for dx in offs:
        for dy in offs:
            g += inside(X + dx * sens.PIXEL, Y + dy * sens.PIXEL)
    return (g / sub**2)[mask]


def deposit_reference(mask, t):
    return covered_fraction(mask, lambda x, y: np.hypot(x, y) > fs.R_FOV - t)


def bubble_reference(mask, x0, y0, rad):
    return 1.0 - covered_fraction(mask, lambda x, y: np.hypot(x - x0, y - y0) < rad)


def thickness_from_area(g):
    area = float(np.sum(g)) * sens.PIXEL**2
    area = min(area, np.pi * fs.R_FOV**2)
    return fs.R_FOV - np.sqrt(fs.R_FOV**2 - area / np.pi)


def radial_profile(g, mask):
    X, Y, _ = sens.pixel_grid()
    r = np.hypot(X[mask], Y[mask])
    edges = np.arange(0.0, fs.R_FOV + sens.PIXEL, sens.PIXEL)
    idx = np.clip(np.digitize(r, edges) - 1, 0, len(edges) - 2)
    prof = np.array([g[idx == k].mean() if np.any(idx == k) else np.nan for k in range(len(edges) - 1)])
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, prof


def thickness_from_profile(g, mask, level=0.5):
    """Thickness from the outermost crossing of the angular mean profile through level (linear interpolation)."""
    r, p = radial_profile(g, mask)
    ok = ~np.isnan(p)
    r, p = r[ok], p[ok]
    for k in range(len(p) - 1, 0, -1):
        if p[k] >= level > p[k - 1]:
            rc_ = r[k - 1] + (level - p[k - 1]) * (r[k] - r[k - 1]) / (p[k] - p[k - 1])
            return float(fs.R_FOV - rc_)
    if p[-1] < level:
        return 0.0
    return float(fs.R_FOV)


def bubble_diameter(g):
    area = float(np.sum(1.0 - g)) * sens.PIXEL**2
    return 2.0 * np.sqrt(area / np.pi)


def reconstruct(S, lam, alpha):
    g_lbp = rc.lbp(S, lam)
    g_lw, _ = rc.landweber(S, lam, n_iter=N_ITER, alpha=alpha)
    return g_lbp, g_lw


def run(S, mask, n_iter=N_ITER, seed=SEED, thickness=THICKNESS_MM, bubbles=BUBBLES, wax_range=True):
    """Solve every case, reconstruct and estimate thickness and bubble size. Returns lists of result dicts."""
    global N_ITER
    N_ITER = n_iter
    alpha = ALPHA_FACTOR / np.linalg.norm(S, 2) ** 2
    rng = np.random.default_rng(seed)

    mesh, cen = deposit_mesh()
    sol = Solver(mesh, cen)
    calib = {}

    def calibration(eps_wax):
        if eps_wax not in calib:
            calib[eps_wax] = (sol.capacitance(sol.uniform(EPS_GAS)), sol.capacitance(sol.uniform(eps_wax)))
        return calib[eps_wax]

    deposits = []
    cases = [(t, EPS_WAX) for t in thickness]
    if wax_range:
        cases += [(RANGE_THICKNESS_MM, e) for e in EPS_WAX_RANGE]
    for t, eps_wax in cases:
        c_gas, c_wax = calibration(eps_wax)
        c = sol.capacitance(sol.deposit(t, eps_wax))
        lam = (c - c_gas) / (c_wax - c_gas)
        g_ref = deposit_reference(mask, t)
        for noisy in (False, True):
            lam_used = rc.add_noise(lam, SNR_DB, rng) if noisy else lam
            g_lbp, g_lw = reconstruct(S, lam_used, alpha)
            for method, g in (("LBP", g_lbp), ("Landweber", g_lw)):
                deposits.append({
                    "t": float(t), "eps_wax": eps_wax, "noise": f"{SNR_DB:g} dB" if noisy else "none",
                    "method": method, "lam_mean": float(lam.mean()), "lam_min": float(lam.min()),
                    "lam_max": float(lam.max()), "image": g, "ref": g_ref,
                    "error": rc.image_error(g, g_ref), "correlation": rc.correlation(g, g_ref),
                    "t_area": thickness_from_area(g), "t_profile": thickness_from_profile(g, mask),
                })

    bmesh, bcen = bubble_mesh()
    bsol = Solver(bmesh, bcen)
    b_gas, b_wax = bsol.capacitance(bsol.uniform(EPS_GAS)), bsol.capacitance(bsol.uniform(EPS_WAX))
    bubble_rows = []
    for x, y, rad in bubbles:
        c = bsol.capacitance(bsol.bubble(x, y, rad))
        lam = (c - b_gas) / (b_wax - b_gas)
        g_ref = bubble_reference(mask, x, y, rad)
        for noisy in (False, True):
            lam_used = rc.add_noise(lam, SNR_DB, rng) if noisy else lam
            g_lbp, g_lw = reconstruct(S, lam_used, alpha)
            for method, g in (("LBP", g_lbp), ("Landweber", g_lw)):
                void_ref = 1.0 - g_ref
                void = 1.0 - g
                bubble_rows.append({
                    "x": x, "y": y, "d": 2 * rad, "noise": f"{SNR_DB:g} dB" if noisy else "none",
                    "method": method, "lam_mean": float(lam.mean()), "lam_min": float(lam.min()),
                    "image": g, "ref": g_ref,
                    "void_error": rc.image_error(void, void_ref),
                    "void_correlation": rc.correlation(void, void_ref),
                    "d_est": bubble_diameter(g),
                })
    return deposits, bubble_rows, mesh.t.shape[1], bmesh.t.shape[1]


def write_csv(path, deposits, bubbles):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "thickness_or_diameter_mm", "x_mm", "y_mm", "eps_wax", "noise", "method",
                    "lambda_mean", "image_error", "correlation", "estimate_area_mm", "estimate_profile_mm"])
        for d in deposits:
            w.writerow(["wall deposit", f"{d['t']:g}", "", "", f"{d['eps_wax']:g}", d["noise"], d["method"],
                        f"{d['lam_mean']:.5f}", f"{d['error']:.4f}", f"{d['correlation']:.4f}",
                        f"{d['t_area']:.3f}", f"{d['t_profile']:.3f}"])
        for b in bubbles:
            w.writerow(["gas bubble", f"{b['d']:g}", f"{b['x']:g}", f"{b['y']:g}", f"{EPS_WAX:g}", b["noise"],
                        b["method"], f"{b['lam_mean']:.5f}", f"{b['void_error']:.4f}",
                        f"{b['void_correlation']:.4f}", f"{b['d_est']:.3f}", ""])


def make_figure(path, mask, deposits, bubbles):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def pick(rows, **kw):
        return [r for r in rows if all(r[k] == v for k, v in kw.items())]

    fig = plt.figure(figsize=(12.5, 8.2), dpi=130)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0])
    ext = [-fs.R_FOV, fs.R_FOV, -fs.R_FOV, fs.R_FOV]
    circ = np.linspace(0, 2 * np.pi, 300)

    def show(ax, g, title, ref_r=None, bubble=None):
        im = ax.imshow(sens.to_image(g, mask), origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=1,
                       interpolation="nearest")
        ax.plot(fs.R_FOV * np.cos(circ), fs.R_FOV * np.sin(circ), color="#444444", lw=0.6)
        if ref_r is not None:
            ax.plot(ref_r * np.cos(circ), ref_r * np.sin(circ), color="#ff6f61", lw=0.8, ls=":")
        if bubble is not None:
            x, y, rad = bubble
            ax.plot(x + rad * np.cos(circ), y + rad * np.sin(circ), color="#ff6f61", lw=0.8, ls=":")
        ax.set_aspect("equal")
        ax.set_xticks([-19, 0, 19])
        ax.set_yticks([-19, 0, 19])
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=8.5)
        return im

    for k, t in enumerate((2.0, 5.0, 8.0)):
        r = pick(deposits, t=t, eps_wax=EPS_WAX, noise="none", method="Landweber")[0]
        show(fig.add_subplot(gs[0, k]), r["image"],
             f"Wall deposit t = {t:g} mm, Landweber\nestimate {r['t_area']:.1f} mm (area), "
             f"{r['t_profile']:.1f} mm (profile)", ref_r=fs.R_FOV - t)
    b = pick(bubbles, x=0.0, d=8.0, noise="none", method="Landweber")[0]
    im = show(fig.add_subplot(gs[0, 3]), b["image"],
              f"Gas bubble 8 mm at centre, Landweber\nequivalent diameter {b['d_est']:.1f} mm",
              bubble=(0.0, 0.0, 4.0))
    cb = fig.colorbar(im, ax=fig.axes[:4], fraction=0.02, pad=0.02)
    cb.set_label("normalized permittivity (0 gas, 1 wax)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[1, :2])
    t_true = THICKNESS_MM
    ax.plot(t_true, t_true, color="#888888", lw=0.8, ls="--", label="true thickness")
    styles = {("Landweber", "t_area"): ("#1f4e79", "o", "Landweber, area"),
              ("Landweber", "t_profile"): ("#2f9e44", "s", "Landweber, profile"),
              ("LBP", "t_area"): ("#c0392b", "^", "LBP, area")}
    for (method, key), (col, mk, lab) in styles.items():
        rows = pick(deposits, eps_wax=EPS_WAX, noise="none", method=method)
        rows = sorted(rows, key=lambda r: r["t"])
        ax.plot([r["t"] for r in rows], [r[key] for r in rows], color=col, marker=mk, ms=4, lw=1.1, label=lab)
        rows = sorted(pick(deposits, eps_wax=EPS_WAX, noise=f"{SNR_DB:g} dB", method=method), key=lambda r: r["t"])
        ax.plot([r["t"] for r in rows], [r[key] for r in rows], color=col, lw=0.8, ls=":")
    ax.set_xlabel("True deposit thickness [mm]")
    ax.set_ylabel("Thickness estimated from the image [mm]")
    ax.set_title(f"Deposit thickness from the image (dotted: {SNR_DB:g} dB noise)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(color="#eeeeee", lw=0.6)

    ax = fig.add_subplot(gs[1, 2:])
    for t, col in ((2.0, "#9bbbe0"), (5.0, "#2f6db3"), (8.0, "#1f2f5e")):
        r = pick(deposits, t=t, eps_wax=EPS_WAX, noise="none", method="Landweber")[0]
        rr, prof = radial_profile(r["image"], mask)
        _, pref = radial_profile(r["ref"], mask)
        ax.plot(rr, prof, color=col, lw=1.3, label=f"Landweber, t = {t:g} mm")
        ax.plot(rr, pref, color=col, lw=0.8, ls="--")
    ax.axhline(0.5, color="#888888", lw=0.6, ls=":")
    ax.set_xlabel("Radius [mm]")
    ax.set_ylabel("Mean over the angle")
    ax.set_title("Radial profile of the image (dashed: reference)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_xlim(0, fs.R_FOV)
    ax.grid(color="#eeeeee", lw=0.6)
    for a in fig.axes[-3:]:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Wax deposit on the wall and gas bubble in gelled wax (simulation only)", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    S, mask = rc.load_sensitivity()
    deposits, bubbles, n_tri, n_tri_b = run(S, mask)
    print(f"meshes: {n_tri} triangles (deposits), {n_tri_b} triangles (bubbles), P2 elements")
    print(f"wax {EPS_WAX:g}, gas {EPS_GAS:g}; Landweber {N_ITER} iterations, alpha = {ALPHA_FACTOR:g} / ||S||^2")

    print("\nwall deposit: t [mm], eps_wax, noise, method, lambda mean (min, max), error, corr, "
          "t from area, t from profile")
    for d in deposits:
        print(f"{d['t']:5.1f} {d['eps_wax']:4.1f} {d['noise']:>5s} {d['method']:10s} "
              f"{d['lam_mean']:.4f} ({d['lam_min']:+.4f}, {d['lam_max']:.4f}) {d['error']:.3f} "
              f"{d['correlation']:.3f} {d['t_area']:6.2f} {d['t_profile']:6.2f}")
    print("\ngas bubble: x, y, d [mm], noise, method, lambda mean (min), void error, void corr, equivalent diameter")
    for b in bubbles:
        print(f"{b['x']:5.1f} {b['y']:5.1f} {b['d']:5.1f} {b['noise']:>5s} {b['method']:10s} "
              f"{b['lam_mean']:.4f} ({b['lam_min']:.4f}) {b['void_error']:.3f} {b['void_correlation']:.3f} "
              f"{b['d_est']:6.2f}")

    out = RESULTS / "wall_deposit.csv"
    write_csv(out, deposits, bubbles)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "wall-deposit.png", mask, deposits, bubbles)


if __name__ == "__main__":
    main()
