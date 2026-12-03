"""2D finite element model of the ECT sensor with a full pipe, and normalized capacitance.

Simulation only. This script reuses the geometry, materials and solver of
analysis/fem_sensor.py and adds the two other fillings of
simulation/ect_sensor_12_electrodes.m:

- empty pipe (modelMin): field of view filled with air, relative permittivity 1;
- full pipe (modelMax): field of view filled with PVC, relative permittivity 4;
- test objects (modelObj): the three PVC objects of the script in air, centred
  at (0, 6) mm, (0, -9) mm and (15, 0) mm with diameters 2, 3 and 4 mm.

The three cases are solved on the same mesh, which has the boundaries of the
test objects built in, so that the differences between them come only from
the permittivity. For each of the 66 independent electrode pairs the
normalized capacitance is

    lambda = (C - C_empty) / (C_full - C_empty),

which is 0 for the empty pipe and 1 for the full pipe.

Run from the repository root:

    python analysis/fem_full_pipe.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import triangle
from skfem import MeshTri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fem_sensor as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Fillings of the field of view in simulation/ect_sensor_12_electrodes.m
EPS_EMPTY = 1.0   # air_eps, modelMin
EPS_FULL = 4.0    # pvc_eps, modelMax
EPS_OBJECT = 4.0  # pvc_eps, objects of modelObj

# Test objects: (x, y, radius) in mm, from newSimpleElement in the script
TEST_OBJECTS = [(0.0, 6.0, 1.0), (0.0, -9.0, 1.5), (15.0, 0.0, 2.0)]

PAIRS = [(i, j) for i in range(fs.N_ELECTRODES) for j in range(i + 1, fs.N_ELECTRODES)]


def outer_boundary(step_deg):
    """Closed boundary around the electrodes and the screen, as in fem_sensor.build_mesh."""
    pts = []
    for i in range(fs.N_ELECTRODES):
        a0 = i * 360.0 / fs.N_ELECTRODES
        a1 = a0 + fs.ELECTRODE_WIDTH_DEG
        a2 = a0 + 360.0 / fs.N_ELECTRODES
        pts.append(fs.arc(fs.R_OUTER, a0, a0 + 1e-9, 1.0)[:1])
        radial = np.linspace(fs.R_OUTER, fs.R_ELECTRODE_IN, 9)[1:-1]
        pts.append(np.column_stack([radial * np.cos(np.radians(a0)), radial * np.sin(np.radians(a0))]))
        pts.append(fs.arc(fs.R_ELECTRODE_IN, a0, a1, step_deg))
        pts.append(np.array([[fs.R_ELECTRODE_IN * np.cos(np.radians(a1)),
                              fs.R_ELECTRODE_IN * np.sin(np.radians(a1))]]))
        radial = np.linspace(fs.R_ELECTRODE_IN, fs.R_OUTER, 9)[1:-1]
        pts.append(np.column_stack([radial * np.cos(np.radians(a1)), radial * np.sin(np.radians(a1))]))
        pts.append(fs.arc(fs.R_OUTER, a1, a2, step_deg))
    return np.vstack(pts)


def closed_loop(points, offset):
    n = len(points)
    return offset + np.column_stack([np.arange(n), (np.arange(n) + 1) % n])


def build_mesh(step_deg=0.5, max_area=0.25, object_step_deg=5.0):
    """Mesh with regions 1 = field of view, 2 = PVC wall, 3, 4, 5 = test objects."""
    loops = [outer_boundary(step_deg), fs.arc(fs.R_FOV, 0.0, 360.0, step_deg)]
    for x, y, r in TEST_OBJECTS:
        loops.append(fs.arc(r, 0.0, 360.0, object_step_deg) + np.array([x, y]))
    vertices, segments, offset = [], [], 0
    for loop in loops:
        vertices.append(loop)
        segments.append(closed_loop(loop, offset))
        offset += len(loop)

    regions = [[0.0, -16.0, 1, 0], [0.5 * (fs.R_FOV + fs.R_ELECTRODE_IN), 0.0, 2, 0]]
    for k, (x, y, _) in enumerate(TEST_OBJECTS):
        regions.append([x, y, 3 + k, 0])
    geom = {"vertices": np.vstack(vertices), "segments": np.vstack(segments), "regions": np.array(regions)}
    t = triangle.triangulate(geom, f"pq30Aa{max_area}")
    mesh = MeshTri(np.ascontiguousarray(t["vertices"].T), np.ascontiguousarray(t["triangles"].T))
    region = t["triangle_attributes"].ravel().astype(int)
    return mesh, region


def solve_case(mesh, region, eps_fov, objects_present):
    """Capacitance matrix [F] for one filling, using the solver of fem_sensor.

    fem_sensor.solve_capacitance gives eps_fov to region 1 and the PVC value to
    every other region, so the object regions are folded into region 1 when
    the objects are absent and into the PVC region when they are present
    (the objects are PVC, relative permittivity 4).
    """
    if objects_present:
        assert EPS_OBJECT == fs.EPS_PVC
        mapped = np.where(region == 1, 1, 2)
    else:
        mapped = np.where(region == 2, 2, 1)
    return fs.solve_capacitance(mesh, mapped, eps_fov=eps_fov, eps_pvc=fs.EPS_PVC, return_fields=True)


def pair_values(C):
    return np.array([C[i, j] for i, j in PAIRS])


def normalized(c_obj, c_empty, c_full):
    return (c_obj - c_empty) / (c_full - c_empty)


def write_matrix_csv(path, C):
    fs.write_csv(path, C)


def write_pairs_csv(path, c_empty, c_full, c_obj, lam):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "transmitter", "receiver", "separation",
                    "C_empty_fF", "C_full_fF", "C_objects_fF", "normalized"])
        for n, (i, j) in enumerate(PAIRS):
            sep = min(j - i, fs.N_ELECTRODES - (j - i))
            w.writerow([n + 1, i + 1, j + 1, sep,
                        f"{c_empty[n] * 1e15:.6g}", f"{c_full[n] * 1e15:.6g}",
                        f"{c_obj[n] * 1e15:.6g}", f"{lam[n]:.6g}"])


def make_figure(path, mesh, region, basis, field_full, c_empty, c_full, lam):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge

    fig = plt.figure(figsize=(12, 7.6), dpi=140)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])

    v = field_full[basis.nodal_dofs[0]]
    tpc = ax0.tripcolor(mesh.p[0], mesh.p[1], mesh.t.T, v, shading="gouraud", cmap="Blues", vmin=0, vmax=1)
    ax0.tricontour(mesh.p[0], mesh.p[1], mesh.t.T, v, levels=[0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
                   colors="#444444", linewidths=0.6)
    for k in range(fs.N_ELECTRODES):
        a0 = fs.electrode_start_deg(k)
        ax0.add_patch(Wedge((0, 0), fs.R_OUTER, a0, a0 + fs.ELECTRODE_WIDTH_DEG, width=fs.ELECTRODE_THICKNESS,
                            facecolor="#1f4e79" if k == 0 else "#9a9a9a", edgecolor="none"))
        am = np.radians(a0 + fs.ELECTRODE_WIDTH_DEG / 2)
        ax0.text(26.2 * np.cos(am), 26.2 * np.sin(am), str(k + 1), ha="center", va="center", fontsize=8)
    for x, y, r in TEST_OBJECTS:
        ax0.add_patch(Circle((x, y), r, facecolor="none", edgecolor="#c0392b", lw=0.9, ls=":"))
    t = np.linspace(0, 2 * np.pi, 400)
    ax0.plot(fs.R_FOV * np.cos(t), fs.R_FOV * np.sin(t), color="#444444", lw=0.6, ls="--")
    ax0.plot(fs.R_OUTER * np.cos(t), fs.R_OUTER * np.sin(t), color="#222222", lw=1.0)
    ax0.set_aspect("equal")
    ax0.set_xlim(-28, 28)
    ax0.set_ylim(-28, 28)
    ax0.set_xlabel("x [mm]")
    ax0.set_ylabel("y [mm]")
    ax0.set_title("Potential, electrode 1 at 1 V (full pipe, relative permittivity 4)\n"
                  "dotted circles: positions of the test objects", fontsize=9)
    fig.colorbar(tpc, ax=ax0, fraction=0.046, pad=0.04, label="V")

    sep_e = fs.by_separation(full_matrix_from_pairs(c_empty))
    sep_f = fs.by_separation(full_matrix_from_pairs(c_full))
    s = np.array([r[0] for r in sep_e])
    me = np.array([r[1] for r in sep_e]) * 1e15
    mf = np.array([r[1] for r in sep_f]) * 1e15
    w = 0.38
    ax1.bar(s - w / 2, me, width=w, color="#9bbbe0", label="empty pipe (air)")
    ax1.bar(s + w / 2, mf, width=w, color="#1f4e79", label="full pipe (relative permittivity 4)")
    for si, a, b in zip(s, me, mf):
        ax1.text(si + w / 2, b * 1.15, f"x{b / a:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.set_yscale("log")
    ax1.set_ylim(5, 1e5)
    ax1.set_xticks(s)
    ax1.set_xticklabels(["1\nadjacent", "2", "3", "4", "5", "6\nopposite"])
    ax1.set_xlabel("Electrode separation")
    ax1.set_ylabel("Mutual capacitance [fF]")
    ax1.set_title("Empty and full pipe, 100 mm electrodes (labels: full / empty)", fontsize=9)
    ax1.legend(loc="upper right", fontsize=8, frameon=False)
    ax1.grid(axis="y", which="major", color="#dddddd", lw=0.6)
    ax1.set_axisbelow(True)

    n = np.arange(1, len(PAIRS) + 1)
    ax2.bar(n, lam, width=0.75, color="#2f6db3")
    starts = [k + 1 for k, (i, j) in enumerate(PAIRS) if j == i + 1]
    for st in starts[1:]:
        ax2.axvline(st - 0.5, color="#cccccc", lw=0.6)
    ax2.axhline(0, color="#222222", lw=0.6)
    ax2.set_xlim(0.3, len(PAIRS) + 0.7)
    ax2.set_xticks(starts)
    ax2.set_xticklabels([f"{PAIRS[k - 1][0] + 1}-{PAIRS[k - 1][1] + 1}" for k in starts], fontsize=8)
    ax2.set_xlabel("Electrode pair (tick at the first pair of each transmitter)")
    ax2.set_ylabel("Normalized capacitance")
    ax2.set_title("Normalized capacitance of the 66 pairs with the three test objects "
                  "(0 = empty pipe, 1 = full pipe)", fontsize=9)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def full_matrix_from_pairs(values):
    C = np.zeros((fs.N_ELECTRODES, fs.N_ELECTRODES))
    for (i, j), c in zip(PAIRS, values):
        C[i, j] = C[j, i] = c
    return C


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    mesh, region = build_mesh()
    print(f"mesh: {mesh.p.shape[1]} vertices, {mesh.t.shape[1]} triangles (P2 elements)")
    for k, (x, y, r) in enumerate(TEST_OBJECTS):
        area = mesh_area(mesh, region == 3 + k)
        print(f"object {k + 1} at ({x:g}, {y:g}) mm: meshed area {area:.3f} mm^2, circle {np.pi * r * r:.3f} mm^2")

    C_empty, _, _ = solve_case(mesh, region, EPS_EMPTY, objects_present=False)
    C_full, basis, fields_full = solve_case(mesh, region, EPS_FULL, objects_present=False)
    C_obj, _, _ = solve_case(mesh, region, EPS_EMPTY, objects_present=True)

    c_empty, c_full, c_obj = pair_values(C_empty), pair_values(C_full), pair_values(C_obj)
    lam = normalized(c_obj, c_empty, c_full)

    print("\nseparation  empty [fF]   full [fF]   full/empty")
    for (s, me, _, _), (_, mf, _, _) in zip(fs.by_separation(C_empty), fs.by_separation(C_full)):
        print(f"{s:10d}  {me * 1e15:10.2f}  {mf * 1e15:10.2f}  {mf / me:10.3f}")
    print(f"reciprocity error, full pipe: {fs.reciprocity_error(C_full):.2e}")
    print(f"\nnormalized capacitance with the test objects: min {lam.min():.4f}, max {lam.max():.4f}, "
          f"mean {lam.mean():.4f}")
    order = np.argsort(lam)[::-1][:5]
    print("largest five: " + ", ".join(f"{PAIRS[k][0] + 1}-{PAIRS[k][1] + 1}: {lam[k]:.4f}" for k in order))

    results = ROOT / "analysis" / "results"
    write_matrix_csv(results / "fem_full_pipe.csv", C_full)
    write_pairs_csv(results / "fem_normalized_capacitance.csv", c_empty, c_full, c_obj, lam)
    if not args.no_figure:
        make_figure(ROOT / "images" / "fem-full-pipe.png", mesh, region, basis, fields_full[0], c_empty, c_full, lam)


def mesh_area(mesh, mask):
    p = mesh.p[:, mesh.t[:, mask]]
    x0, y0 = p[0, 0], p[1, 0]
    x1, y1 = p[0, 1], p[1, 1]
    x2, y2 = p[0, 2], p[1, 2]
    return float(np.sum(0.5 * np.abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))))


if __name__ == "__main__":
    main()
