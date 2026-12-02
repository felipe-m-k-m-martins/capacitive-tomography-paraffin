"""2D finite element model of the cross-section of the 12-electrode ECT sensor.

Simulation only. The geometry and materials follow
simulation/ect_sensor_12_electrodes.m:

- 12 electrodes of 26 degrees, 2 mm thick, outer radius 23.5 mm (so they
  occupy 21.5 mm to 23.5 mm), electrode k rotated by -(k-1)*30 degrees;
- PVC (relative permittivity 4) from 19 mm to 23.5 mm between the electrodes
  (sensor wall and insulation);
- field of view r < 19 mm filled with air for the empty pipe;
- grounded metal outside r = 23.5 mm;
- electrode height 100 mm, used to turn the 2D capacitance per unit length
  into a capacitance.

The Laplace equation div(eps grad V) = 0 is solved with quadratic triangular
elements (scikit-fem) on a mesh made with Triangle. Each electrode is driven
at 1 V in turn with the other electrodes and the screen at 0 V. The charge on
electrode j is the sum of the reactions K u over its degrees of freedom, and
the mutual capacitance is C_ij = -Q_j / 1 V.

Run from the repository root:

    python analysis/fem_sensor.py            # default mesh, figure and CSV
    python analysis/fem_sensor.py --refine   # also checks mesh convergence
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import triangle
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP2, MeshTri, asm, condense, solve
from skfem.helpers import dot, grad

ROOT = Path(__file__).resolve().parents[1]

EPS0 = 8.8541878128e-12

# Geometry and materials from simulation/ect_sensor_12_electrodes.m
N_ELECTRODES = 12
ELECTRODE_WIDTH_DEG = 26.0
R_OUTER = 23.5          # outer radius of the electrode ring and screen [mm]
ELECTRODE_THICKNESS = 2.0
R_ELECTRODE_IN = R_OUTER - ELECTRODE_THICKNESS
R_FOV = 19.0            # field of view radius [mm]
HEIGHT_M = 0.100        # electrode height [m]
EPS_AIR = 1.0
EPS_PVC = 4.0

# ECTsim range quoted in the README for the same sensor
ECTSIM_MIN_F = 20e-15
ECTSIM_MAX_F = 6e-12


def electrode_start_deg(k):
    """Start angle of electrode k (0 based), in degrees in [0, 360)."""
    return (-k * 360.0 / N_ELECTRODES) % 360.0


def arc(r, a0, a1, step):
    """Points on an arc from a0 to a1 (degrees), end point excluded."""
    n = max(1, int(round((a1 - a0) / step)))
    a = np.radians(a0 + (a1 - a0) * np.arange(n) / n)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def build_mesh(step_deg=0.5, max_area=0.25):
    """Mesh of the region inside the screen without the electrodes.

    The outer boundary goes around the circle: along each electrode it follows
    the inner face at 21.5 mm and the two radial sides, and in each gap it
    follows the screen at 23.5 mm. The circle r = 19 mm is an internal
    boundary between the field of view and the PVC.
    """
    pts = []
    # Walk counterclockwise starting at electrode 0 (0 to 26 degrees), then the
    # gap up to 30 degrees, then the electrode that starts at 30 degrees, etc.
    for i in range(N_ELECTRODES):
        a0 = i * 360.0 / N_ELECTRODES
        a1 = a0 + ELECTRODE_WIDTH_DEG
        a2 = a0 + 360.0 / N_ELECTRODES
        pts.append(arc(R_OUTER, a0, a0 + 1e-9, 1.0)[:1])      # outer corner at a0
        radial = np.linspace(R_OUTER, R_ELECTRODE_IN, 9)[1:-1]
        pts.append(np.column_stack([radial * np.cos(np.radians(a0)), radial * np.sin(np.radians(a0))]))
        pts.append(arc(R_ELECTRODE_IN, a0, a1, step_deg))
        pts.append(np.array([[R_ELECTRODE_IN * np.cos(np.radians(a1)), R_ELECTRODE_IN * np.sin(np.radians(a1))]]))
        radial = np.linspace(R_ELECTRODE_IN, R_OUTER, 9)[1:-1]
        pts.append(np.column_stack([radial * np.cos(np.radians(a1)), radial * np.sin(np.radians(a1))]))
        pts.append(arc(R_OUTER, a1, a2, step_deg))
    outer = np.vstack(pts)
    n_out = len(outer)
    seg_out = np.column_stack([np.arange(n_out), (np.arange(n_out) + 1) % n_out])

    fov = arc(R_FOV, 0.0, 360.0, step_deg)
    n_fov = len(fov)
    seg_fov = n_out + np.column_stack([np.arange(n_fov), (np.arange(n_fov) + 1) % n_fov])

    geom = {
        "vertices": np.vstack([outer, fov]),
        "segments": np.vstack([seg_out, seg_fov]),
        "regions": np.array([[0.0, 0.0, 1, 0], [0.5 * (R_FOV + R_ELECTRODE_IN), 0.0, 2, 0]]),
    }
    t = triangle.triangulate(geom, f"pq30Aa{max_area}")
    mesh = MeshTri(np.ascontiguousarray(t["vertices"].T), np.ascontiguousarray(t["triangles"].T))
    region = t["triangle_attributes"].ravel().astype(int)  # 1 = field of view, 2 = PVC
    return mesh, region


def classify_boundary(mesh):
    """Return a list of boundary facet indices per electrode and for the screen."""
    facets = mesh.boundary_facets()
    mid = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    r = np.hypot(mid[0], mid[1])
    ang = np.degrees(np.arctan2(mid[1], mid[0])) % 360.0
    electrodes = [[] for _ in range(N_ELECTRODES)]
    screen = []
    tol = 1e-6
    for f, rf, af in zip(facets, r, ang):
        owner = None
        for k in range(N_ELECTRODES):
            rel = (af - electrode_start_deg(k)) % 360.0
            if rel <= ELECTRODE_WIDTH_DEG + tol or rel >= 360.0 - tol:
                owner = k
                break
        if owner is not None and rf < R_OUTER - 1e-3:
            electrodes[owner].append(f)
        else:
            screen.append(f)
    return [np.array(e) for e in electrodes], np.array(screen)


@BilinearForm
def laplace_eps(u, v, w):
    return w["eps"] * dot(grad(u), grad(v))


def solve_capacitance(mesh, region, eps_fov=EPS_AIR, eps_pvc=EPS_PVC, return_fields=False):
    """Capacitance matrix [F] of the sensor with a uniform filling of the field of view.

    Diagonal terms are the self capacitances to everything else (screen
    included); off-diagonal terms are the mutual capacitances, positive.
    """
    basis = Basis(mesh, ElementTriP2())
    basis0 = basis.with_element(ElementTriP0())
    eps_elem = np.where(region == 1, eps_fov, eps_pvc)
    K = asm(laplace_eps, basis, eps=basis0.interpolate(eps_elem))

    electrode_facets, screen_facets = classify_boundary(mesh)
    electrode_dofs = [basis.get_dofs(facets=f).all() for f in electrode_facets]
    screen_dofs = basis.get_dofs(facets=screen_facets).all()
    # Corner nodes where an electrode meets the screen belong to the electrode.
    all_electrode = np.unique(np.concatenate(electrode_dofs))
    screen_dofs = np.setdiff1d(screen_dofs, all_electrode)
    fixed = np.unique(np.concatenate([all_electrode, screen_dofs]))

    C = np.zeros((N_ELECTRODES, N_ELECTRODES))
    fields = []
    for i in range(N_ELECTRODES):
        u = np.zeros(basis.N)
        u[electrode_dofs[i]] = 1.0
        u = solve(*condense(K, x=u, D=fixed))
        reaction = K @ u
        for j in range(N_ELECTRODES):
            q = EPS0 * reaction[electrode_dofs[j]].sum() * HEIGHT_M
            C[i, j] = q if i == j else -q
        if return_fields:
            fields.append(u)
    if return_fields:
        return C, basis, fields
    return C


def by_separation(C):
    """Mean, min and max mutual capacitance for each electrode separation 1..6."""
    out = []
    for s in range(1, N_ELECTRODES // 2 + 1):
        vals = np.array([C[i, (i + s) % N_ELECTRODES] for i in range(N_ELECTRODES)])
        out.append((s, vals.mean(), vals.min(), vals.max()))
    return out


def reciprocity_error(C):
    off = ~np.eye(N_ELECTRODES, dtype=bool)
    return np.max(np.abs(C - C.T)[off] / np.abs(C)[off])


def write_csv(path, C):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["electrode"] + [f"e{j + 1}_pF" for j in range(N_ELECTRODES)])
        for i in range(N_ELECTRODES):
            w.writerow([f"e{i + 1}"] + [f"{C[i, j] * 1e12:.6g}" for j in range(N_ELECTRODES)])


def make_figure(path, mesh, basis, field, C):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    # Potential with electrode 1 at 1 V, sampled at the mesh vertices.
    v = field[basis.nodal_dofs[0]]
    tpc = ax0.tripcolor(mesh.p[0], mesh.p[1], mesh.t.T, v, shading="gouraud", cmap="Blues", vmin=0, vmax=1)
    ax0.tricontour(mesh.p[0], mesh.p[1], mesh.t.T, v, levels=[0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
                   colors="#444444", linewidths=0.6)
    for k in range(N_ELECTRODES):
        a0 = electrode_start_deg(k)
        ax0.add_patch(Wedge((0, 0), R_OUTER, a0, a0 + ELECTRODE_WIDTH_DEG, width=ELECTRODE_THICKNESS,
                            facecolor="#1f4e79" if k == 0 else "#9a9a9a", edgecolor="none"))
        am = np.radians(a0 + ELECTRODE_WIDTH_DEG / 2)
        ax0.text(26.2 * np.cos(am), 26.2 * np.sin(am), str(k + 1), ha="center", va="center", fontsize=8)
    t = np.linspace(0, 2 * np.pi, 400)
    ax0.plot(R_FOV * np.cos(t), R_FOV * np.sin(t), color="#444444", lw=0.6, ls="--")
    ax0.plot(R_OUTER * np.cos(t), R_OUTER * np.sin(t), color="#222222", lw=1.0)
    ax0.set_aspect("equal")
    ax0.set_xlim(-28, 28)
    ax0.set_ylim(-28, 28)
    ax0.set_xlabel("x [mm]")
    ax0.set_ylabel("y [mm]")
    ax0.set_title("Potential, electrode 1 at 1 V (empty pipe)", fontsize=10)
    fig.colorbar(tpc, ax=ax0, fraction=0.046, pad=0.04, label="V")

    sep = by_separation(C)
    s = np.array([r[0] for r in sep])
    mean = np.array([r[1] for r in sep]) * 1e15
    ax1.bar(s, mean, width=0.55, color="#2f6db3")
    for si, m in zip(s, mean):
        ax1.text(si, m * 1.15, f"{m:.0f} fF" if m < 1000 else f"{m / 1000:.2f} pF",
                 ha="center", va="bottom", fontsize=8)
    for n, val in enumerate((ECTSIM_MIN_F, ECTSIM_MAX_F)):
        ax1.axhline(val * 1e15, color="#555555", lw=0.9, ls="--",
                    label="ECTsim range for the same sensor (about 20 fF to 6 pF)" if n == 0 else None)
    ax1.legend(loc="upper right", fontsize=8, frameon=False)
    ax1.set_yscale("log")
    ax1.set_ylim(5, 3e4)
    ax1.set_xticks(s)
    ax1.set_xticklabels(["1\nadjacent", "2", "3", "4", "5", "6\nopposite"])
    ax1.set_xlabel("Electrode separation")
    ax1.set_ylabel("Mutual capacitance [fF]")
    ax1.set_title("FEM, empty pipe, 100 mm electrodes", fontsize=10)
    ax1.grid(axis="y", which="major", color="#dddddd", lw=0.6)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def print_table(C):
    print("separation  mean [fF]   min [fF]   max [fF]")
    for s, m, lo, hi in by_separation(C):
        print(f"{s:10d}  {m * 1e15:9.2f}  {lo * 1e15:9.2f}  {hi * 1e15:9.2f}")
    print(f"reciprocity error (max |Cij - Cji| / Cij): {reciprocity_error(C):.2e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refine", action="store_true", help="repeat on finer meshes to check convergence")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    mesh, region = build_mesh()
    print(f"mesh: {mesh.p.shape[1]} vertices, {mesh.t.shape[1]} triangles (P2 elements)")
    C, basis, fields = solve_capacitance(mesh, region, return_fields=True)
    print_table(C)
    write_csv(ROOT / "analysis" / "results" / "fem_empty_pipe.csv", C)
    if not args.no_figure:
        make_figure(ROOT / "images" / "fem-empty-pipe.png", mesh, basis, fields[0], C)

    if args.refine:
        print("\nmesh convergence (mean mutual capacitance per separation, fF)")
        for step, area in ((1.0, 1.0), (0.5, 0.25), (0.25, 0.06)):
            m, r = build_mesh(step, area)
            Cr = solve_capacitance(m, r)
            vals = " ".join(f"{row[1] * 1e15:9.2f}" for row in by_separation(Cr))
            print(f"step {step:4.2f} deg, max area {area:4.2f} mm^2, {m.t.shape[1]:6d} triangles: {vals}")


if __name__ == "__main__":
    main()
