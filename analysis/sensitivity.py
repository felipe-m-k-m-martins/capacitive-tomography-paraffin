"""Sensitivity maps of the 12-electrode ECT sensor from the 2D finite element model.

Simulation only. The geometry, materials and solver are the ones of
analysis/fem_sensor.py (geometry of simulation/ect_sensor_12_electrodes.m).

For a pair of electrodes i and j, the first order change of the mutual
capacitance when the relative permittivity of a small area A of the field of
view changes by d_eps is

    dC_ij = -eps0 * h * d_eps * integral over A of grad(phi_i) . grad(phi_j) dA,

where phi_i is the potential with electrode i at 1 V and all the other
electrodes and the screen at 0 V, and h = 100 mm is the electrode height.
The map of -grad(phi_i) . grad(phi_j) is the sensitivity map of the pair: it
is the product of the two fields, positive where the field lines of the two
electrodes run in the same direction and negative where they oppose.

The field of view (r < 19 mm) is divided into a 64 x 64 grid over the square
[-19, 19] mm, the same image size as the ECTsim reconstructions; only the
pixels whose centre is inside the field of view are kept. The integral is
taken with the quadrature points of a fine mesh of the field of view, and each
point is given to the pixel that contains it.

Three matrices are written to analysis/results/sensitivity_64.npz (float32):

- S_raw [F per pixel]: dC_ij for d_eps = eps_full - eps_empty = 3 on one pixel,
  with the fields of the empty pipe;
- S_norm: S_raw divided by C_full - C_empty of the same pair (from the FEM),
  so that the linear model of the normalized capacitance is lambda = S_norm g,
  with g the normalized permittivity of each pixel (0 air, 1 PVC);
- S_rownorm: each row of S_raw scaled to sum to 1, the usual normalization in
  ECT reconstruction (a full pipe then gives lambda = 1 exactly).

The script also checks the linear model against the finite element results:
the sum of S_norm over all the pixels against 1 (full pipe), and the linear
prediction for the three test objects against the normalized capacitance of
analysis/fem_full_pipe.py.

Run from the repository root:

    python analysis/sensitivity.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import triangle
from skfem import Basis, ElementTriP2, MeshTri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fem_full_pipe as fp  # noqa: E402
import fem_sensor as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

GRID = 64
PIXEL = 2 * fs.R_FOV / GRID           # pixel size [mm]
D_EPS = fp.EPS_FULL - fp.EPS_EMPTY    # permittivity step used for S_raw

# Pairs shown in the figure: (transmitter, receiver), 0 based
FIGURE_PAIRS = [(0, 1), (0, 2), (0, 3), (0, 6)]
FIGURE_NAMES = ["1-2 (adjacent)", "1-3 (separation 2)", "1-4 (separation 3)", "1-7 (opposite)"]


def build_mesh(fov_area=0.1, wall_area=0.25, step_deg=0.5):
    """Mesh with a finer size limit in the field of view (region 1) than in the PVC wall (region 2)."""
    loops = [fp.outer_boundary(step_deg), fs.arc(fs.R_FOV, 0.0, 360.0, step_deg)]
    vertices, segments, offset = [], [], 0
    for loop in loops:
        vertices.append(loop)
        segments.append(fp.closed_loop(loop, offset))
        offset += len(loop)
    regions = np.array([[0.0, 0.0, 1, fov_area], [0.5 * (fs.R_FOV + fs.R_ELECTRODE_IN), 0.0, 2, wall_area]])
    geom = {"vertices": np.vstack(vertices), "segments": np.vstack(segments), "regions": regions}
    t = triangle.triangulate(geom, "pq30Aa")
    mesh = MeshTri(np.ascontiguousarray(t["vertices"].T), np.ascontiguousarray(t["triangles"].T))
    region = t["triangle_attributes"].ravel().astype(int)
    return mesh, region


def pixel_grid():
    """Pixel centres [mm] and the mask of the pixels inside the field of view."""
    c = -fs.R_FOV + PIXEL * (np.arange(GRID) + 0.5)
    X, Y = np.meshgrid(c, c)
    mask = np.hypot(X, Y) < fs.R_FOV
    return X, Y, mask


def nearest_pixel_lookup(mask):
    """For every cell of the grid, the index of the nearest pixel inside the field of view."""
    from scipy.ndimage import distance_transform_edt

    pixel_index = -np.ones(mask.shape, dtype=int)
    pixel_index[mask] = np.arange(mask.sum())
    _, (rows, cols) = distance_transform_edt(~mask, return_indices=True)
    return pixel_index[rows, cols]


def sensitivity(mesh, region, fields, basis, intorder=6):
    """Raw sensitivity matrix [F per pixel] of the 66 pairs on the 64 x 64 grid, and the pixel mask.

    The integrand grad(phi_i) . grad(phi_j) is evaluated at the quadrature
    points of every element of the field of view and each point, with its
    weight, goes to the pixel that contains it. The thin strips of the field
    of view that fall in pixels whose centre is outside r = 19 mm go to the
    nearest pixel inside.
    """
    X, Y, mask = pixel_grid()
    fov = np.where(region == 1)[0]
    qb = Basis(mesh, ElementTriP2(), intorder=intorder, elements=fov)
    xy = qb.global_coordinates().value          # (2, elements, points) [mm]
    dx = qb.dx                                  # quadrature weights times area [mm^2]
    col = np.clip(((xy[0] + fs.R_FOV) / PIXEL).astype(int), 0, GRID - 1)
    row = np.clip(((xy[1] + fs.R_FOV) / PIXEL).astype(int), 0, GRID - 1)
    pix = nearest_pixel_lookup(mask)[row, col].ravel()
    grads = [qb.interpolate(u).grad for u in fields]
    S = np.zeros((len(fp.PAIRS), mask.sum()))
    for n, (i, j) in enumerate(fp.PAIRS):
        integrand = (grads[i][0] * grads[j][0] + grads[i][1] * grads[j][1]) * dx
        S[n] = np.bincount(pix, weights=integrand.ravel(), minlength=mask.sum())
    # In 2D, (V/mm)^2 times mm^2 is V^2; eps0 times the height turns it into farad.
    S_raw = -fs.EPS0 * fs.HEIGHT_M * D_EPS * S
    return S_raw, mask, X, Y


def empty_fields(mesh, region):
    """Potentials of the 12 electrodes with the empty pipe, and the capacitance matrix."""
    C, basis, fields = fs.solve_capacitance(mesh, region, eps_fov=fp.EPS_EMPTY, return_fields=True)
    return C, basis, fields


def load_fem_pairs():
    """Empty, full and test object capacitance [F] and normalized capacitance of analysis/fem_full_pipe.py."""
    path = ROOT / "analysis" / "results" / "fem_normalized_capacitance.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    get = lambda key, scale=1.0: np.array([float(r[key]) * scale for r in rows])  # noqa: E731
    return get("C_empty_fF", 1e-15), get("C_full_fF", 1e-15), get("normalized")


def object_image(mask, X, Y):
    """Normalized permittivity of the three test objects on the grid (fraction of each pixel covered)."""
    sub = 8
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    g = np.zeros_like(X)
    for dx in offs:
        for dy in offs:
            x, y = X + dx * PIXEL, Y + dy * PIXEL
            inside = np.zeros_like(X, dtype=bool)
            for ox, oy, r in fp.TEST_OBJECTS:
                inside |= np.hypot(x - ox, y - oy) < r
            g += inside
    return (g / sub**2)[mask]


def to_image(values, mask):
    img = np.full(mask.shape, np.nan)
    img[mask] = values
    return img


def make_figure(path, S_norm, mask, lam_fem, lam_lin):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Wedge

    fig = plt.figure(figsize=(12, 7.4), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.8])
    ext = [-fs.R_FOV, fs.R_FOV, -fs.R_FOV, fs.R_FOV]
    t = np.linspace(0, 2 * np.pi, 300)
    for k, ((i, j), name) in enumerate(zip(FIGURE_PAIRS, FIGURE_NAMES)):
        ax = fig.add_subplot(gs[0, k])
        n = fp.PAIRS.index((i, j))
        img = to_image(S_norm[n], mask)
        lim = np.nanmax(np.abs(img))
        norm = TwoSlopeNorm(vmin=-lim * 0.25, vcenter=0.0, vmax=lim)
        im = ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="nearest")
        for e in range(fs.N_ELECTRODES):
            a0 = fs.electrode_start_deg(e)
            ax.add_patch(Wedge((0, 0), fs.R_OUTER, a0, a0 + fs.ELECTRODE_WIDTH_DEG, width=fs.ELECTRODE_THICKNESS,
                               facecolor="#1f4e79" if e in (i, j) else "#c8c8c8", edgecolor="none"))
        ax.plot(fs.R_FOV * np.cos(t), fs.R_FOV * np.sin(t), color="#444444", lw=0.6)
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_aspect("equal")
        ax.set_xticks([-19, 0, 19])
        ax.set_yticks([-19, 0, 19])
        ax.tick_params(labelsize=7)
        ax.set_title(f"Pair {name}", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, orientation="horizontal")
        cb.ax.tick_params(labelsize=6)
        cb.set_label("S_norm per pixel", fontsize=7)
        cb.formatter.set_powerlimits((-2, 2))
        cb.update_ticks()

    ax = fig.add_subplot(gs[1, :3])
    n = np.arange(1, len(fp.PAIRS) + 1)
    ax.bar(n - 0.2, lam_fem, width=0.4, color="#1f4e79", label="finite element model (fem_full_pipe.py)")
    ax.bar(n + 0.2, lam_lin, width=0.4, color="#9bbbe0", label="linear model, S_norm times object image")
    ax.axhline(0, color="#222222", lw=0.6)
    starts = [k + 1 for k, (i, j) in enumerate(fp.PAIRS) if j == i + 1]
    ax.set_xticks(starts)
    ax.set_xticklabels([str(fp.PAIRS[k - 1][0] + 1) for k in starts], fontsize=8)
    ax.set_xlim(0.3, len(fp.PAIRS) + 0.7)
    ax.set_xlabel("Electrode pair, grouped by transmitter (tick at the first pair of transmitters 1 to 11)")
    ax.set_ylabel("Normalized capacitance")
    ax.set_title("Three test objects: finite element result and linear prediction", fontsize=9)
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[1, 3])
    lim = 1.1 * max(lam_fem.max(), lam_lin.max())
    ax.plot([-0.02, lim], [-0.02, lim], color="#888888", lw=0.8, ls="--")
    slope = float(np.dot(lam_lin, lam_fem) / np.dot(lam_lin, lam_lin))
    ax.plot([-0.02, lim], [-0.02 * slope, lim * slope], color="#c0392b", lw=0.8,
            label=f"least squares slope {slope:.2f}")
    ax.scatter(lam_lin, lam_fem, s=10, color="#1f4e79")
    ax.set_xlabel("Linear prediction", fontsize=8)
    ax.set_ylabel("Finite element", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for a in fig.axes:
        if a.get_label() != "<colorbar>":
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    fig.suptitle("Normalized sensitivity maps (empty pipe fields, 64 x 64 grid, simulation only)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--fov-area", type=float, default=0.1, help="largest triangle in the field of view [mm^2]")
    args = parser.parse_args()

    mesh, region = build_mesh(fov_area=args.fov_area)
    n_fov = int((region == 1).sum())
    print(f"mesh: {mesh.t.shape[1]} triangles, {n_fov} in the field of view (P2 elements)")
    C_empty, basis, fields = empty_fields(mesh, region)
    S_raw, mask, X, Y = sensitivity(mesh, region, fields, basis)
    print(f"grid: {GRID} x {GRID}, pixel {PIXEL:.3f} mm, {mask.sum()} pixels inside the field of view")

    c_empty, c_full, lam_fem = load_fem_pairs()
    S_norm = S_raw / (c_full - c_empty)[:, None]
    S_rownorm = S_raw / S_raw.sum(axis=1, keepdims=True)

    total = S_norm.sum(axis=1)
    print("\nsum of S_norm over the field of view (linear estimate of a full pipe, exact value 1)")
    print("separation   mean    min    max")
    sep = np.array([min(j - i, fs.N_ELECTRODES - (j - i)) for i, j in fp.PAIRS])
    for s in range(1, 7):
        v = total[sep == s]
        print(f"{s:10d}  {v.mean():5.2f}  {v.min():5.2f}  {v.max():5.2f}")

    neg_weight = np.where(S_raw < 0, -S_raw, 0.0).sum(axis=1) / np.abs(S_raw).sum(axis=1)
    print("\nshare of the absolute sensitivity in negative pixels")
    for s in range(1, 7):
        print(f"separation {s}: {100 * neg_weight[sep == s].mean():5.1f}%")

    g = object_image(mask, X, Y)
    lam_lin = S_norm @ g
    lam_row = S_rownorm @ g
    corr = np.corrcoef(lam_lin, lam_fem)[0, 1]
    slope = float(np.dot(lam_lin, lam_fem) / np.dot(lam_lin, lam_lin))
    print(f"\ntest objects: covered area on the grid {g.sum() * PIXEL**2:.2f} mm^2 "
          f"(circles {sum(np.pi * r * r for _, _, r in fp.TEST_OBJECTS):.2f} mm^2)")
    print(f"linear prediction (S_norm): max {lam_lin.max():.4f}, FEM max {lam_fem.max():.4f}")
    print(f"correlation with the FEM normalized capacitance: {corr:.4f}")
    print(f"least squares slope FEM / linear: {slope:.3f}")
    print(f"row normalized sensitivity: correlation {np.corrcoef(lam_row, lam_fem)[0, 1]:.4f}")

    out = ROOT / "analysis" / "results" / "sensitivity_64.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, S_raw=S_raw.astype(np.float32), S_norm=S_norm.astype(np.float32),
                        S_rownorm=S_rownorm.astype(np.float32), mask=mask,
                        pairs=np.array(fp.PAIRS) + 1, pixel_mm=PIXEL, grid=GRID)
    print(f"\nwrote {out.relative_to(ROOT)}")
    if not args.no_figure:
        make_figure(ROOT / "images" / "sensitivity-maps.png", S_norm, mask, lam_fem, lam_lin)


if __name__ == "__main__":
    main()
