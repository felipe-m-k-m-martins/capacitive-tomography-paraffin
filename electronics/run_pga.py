"""Run the AC-based chain with programmable gain (ac_chain_pga.cir) over the
electrode-pair capacitance range and compare it with the fixed gain chain.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python run_pga.py
Writes results_pga.csv here and images/ac-chain-pga.png.
"""
import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_simulations as sims

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "images"

# Gain settings of the netlist: sel -> nominal total gain before the rectifier
GAINS = {0: 2, 1: 20, 2: 100}

# Gain chosen for a pair from its largest expected capacitance (full pipe):
# the highest gain that keeps the gain stage output below about 12 V.
# Each range is calibrated with two known capacitances at its ends.
RANGES = [
    {"sel": 2, "cx_max": 0.2e-12, "cal": (0.02e-12, 0.2e-12)},
    {"sel": 1, "cx_max": 0.8e-12, "cal": (0.2e-12, 0.8e-12)},
    {"sel": 0, "cx_max": 6e-12, "cal": (0.8e-12, 6e-12)},
]

CX_SWEEP = [0.02e-12, 0.03e-12, 0.05e-12, 0.07e-12, 0.1e-12, 0.15e-12, 0.2e-12,
            0.3e-12, 0.5e-12, 0.65e-12, 0.8e-12, 1e-12, 1.5e-12, 2e-12, 3e-12,
            4e-12, 6e-12]

CS = 50e-12


def simulate_pga(cx, sel, cs=CS):
    """Run one transient simulation of ac_chain_pga.cir.

    Returns the filter output averaged in steady state and the peak of the
    gain stage output.
    """
    text = (HERE / "ac_chain_pga.cir").read_text()
    text = re.sub(r"^\.param cx=.*$", f".param cx={cx:g} cs={cs:g}", text, count=1, flags=re.M)
    text = re.sub(r"^\.param sel=.*$", f".param sel={sel}", text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.loadtxt(Path(tmp) / "out.txt")
    t = data[:, 0]
    v = data[:, 1::2]
    steady = t >= 350e-6
    return float(v[steady, 3].mean()), float(np.abs(v[steady, 1]).max())


def pga_output(cx, sel, cs=CS):
    return simulate_pga(cx, sel, cs)[0]


def select_range(cx):
    for r in RANGES:
        if cx <= r["cx_max"] * (1 + 1e-9):
            return r
    return RANGES[-1]


def two_point_line(c1, v1, c2, v2):
    """Gain and offset of the line through two calibration points."""
    k = (v2 - v1) / (c2 - c1)
    return k, v1 - k * c1


def main():
    IMAGES.mkdir(exist_ok=True)

    # Every gain setting over the whole sweep (to show where each one saturates)
    out = {sel: [] for sel in GAINS}
    peak = {sel: [] for sel in GAINS}
    for sel in GAINS:
        for cx in CX_SWEEP:
            v, p = simulate_pga(cx, sel)
            out[sel].append(v)
            peak[sel].append(p)
    fixed = [sims.ac_output(cx, CS) for cx in CX_SWEEP]

    def value(sel, cx):
        return out[sel][CX_SWEEP.index(cx)]

    lines = {}
    for r in RANGES:
        c1, c2 = r["cal"]
        lines[r["sel"]] = two_point_line(c1, value(r["sel"], c1), c2, value(r["sel"], c2))
    i1, i2 = CX_SWEEP.index(0.02e-12), CX_SWEEP.index(6e-12)
    k_fix, b_fix = two_point_line(CX_SWEEP[i1], fixed[i1], CX_SWEEP[i2], fixed[i2])

    rows = []
    for i, cx in enumerate(CX_SWEEP):
        r = select_range(cx)
        sel = r["sel"]
        k, b = lines[sel]
        v = out[sel][i]
        est = (v - b) / k
        est_fix = (fixed[i] - b_fix) / k_fix
        rows.append({
            "cx_pF": cx * 1e12,
            "gain": GAINS[sel],
            "out_V": v,
            "gain_stage_peak_V": peak[sel][i],
            "out_x2_V": out[0][i],
            "out_x20_V": out[1][i],
            "out_x100_V": out[2][i],
            "cx_est_pF": est * 1e12,
            "error_fF": (est - cx) * 1e15,
            "error_pct": 100 * (est - cx) / cx,
            "fixed_out_V": fixed[i],
            "fixed_cx_est_pF": est_fix * 1e12,
            "fixed_error_fF": (est_fix - cx) * 1e15,
            "fixed_error_pct": 100 * (est_fix - cx) / cx,
        })

    with open(HERE / "results_pga.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cx_pf = np.array(CX_SWEEP) * 1e12
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    for sel, style in zip(GAINS, ("o-", "s-", "^-")):
        ax.loglog(cx_pf, out[sel], style, ms=4, label=f"PGA x{GAINS[sel]}")
    ax.loglog(cx_pf, np.abs(fixed), "k:", label="fixed gain chain")
    sel_v = [row["out_V"] for row in rows]
    ax.loglog(cx_pf, sel_v, "o", mfc="none", mec="k", ms=9, label="selected gain")
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("filter output [V]")
    ax.set_title("Output for each gain setting")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogx(cx_pf, [row["error_pct"] for row in rows], "o-", label="PGA, two-point line per range")
    ax.semilogx(cx_pf, [row["fixed_error_pct"] for row in rows], "^--", label="fixed gain, one two-point line")
    ax.set_ylim(-60, 10)
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("error of the estimated Cx [%]")
    ax.set_title("Linearity after calibration")
    ax.legend(fontsize=8)
    ax = axes[2]
    cal_points = {c for r in RANGES for c in r["cal"]}
    keep = [i for i, cx in enumerate(CX_SWEEP) if cx not in cal_points]
    ax.semilogx(cx_pf[keep], [abs(rows[i]["error_fF"]) for i in keep], "o", label="PGA")
    keep_fix = [i for i in range(len(CX_SWEEP)) if i not in (i1, i2)]
    ax.semilogx(cx_pf[keep_fix], [abs(rows[i]["fixed_error_fF"]) for i in keep_fix], "^",
                label="fixed gain")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 200)
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("|error| [fF]")
    ax.set_title("Absolute error away from the calibration points")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        for r in RANGES[:-1]:
            ax.axvline(r["cx_max"] * 1e12, color="0.6", lw=0.8)
    fig.tight_layout()
    fig.savefig(IMAGES / "ac-chain-pga.png", dpi=110)
    plt.close(fig)

    for row in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
