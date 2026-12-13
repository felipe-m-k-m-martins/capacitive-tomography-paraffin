"""Charge injection of the analog switches in the charge/discharge circuit.

Runs charge_injection.cir with ngspice for several injected charges per clock
edge and reports the offset they add to the output of the difference
amplifier, in mV and as an equivalent capacitance in fF.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python run_charge_injection.py
Writes results_charge_injection.csv here and the figure to ../images/.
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

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "images"
NETLIST = "charge_injection.cir"
T_START = 1.8e-3  # steady state after 12 time constants of the detectors
PERIOD = 4e-6

PC = 1e-12
CX_NOM = 1e-12
CS_NOM = 100e-12
# Charge per edge, in pC, of each switch alone (single switch cases)
SINGLE_Q = 1.0
# Matched detector switches S3 = S4
MATCHED_Q = [0.5, 1.0, 2.0, 5.0]
# S4 fixed at 1 pC, S3 swept for the mismatch study
Q4_REF = 1.0
MISMATCH_Q3 = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
# 10% mismatch used for the Cx and stray capacitance sweeps
Q3_MIS = 1.1
CX_SWEEP = [0.02e-12, 0.2e-12, 1e-12, 6e-12]
CS_SWEEP = [0, 50e-12, 100e-12, 200e-12]

FIELDS = ["test", "cx_pF", "cs_pF", "q1_pC", "q2_pC", "q3_pC", "q4_pC",
          "oc_V", "od_V", "vo_V", "vo_base_V", "offset_mV", "offset_fF"]


def simulate(cx, cs, q=(0, 0, 0, 0), keep=False):
    """Run one transient. q holds the charge per edge of S1 to S4 in pC.

    Returns the steady state means of v(oc), v(od), v(vo) and, if keep is
    set, the time vector and the waveforms of the last few periods.
    """
    text = (HERE / NETLIST).read_text()
    text = re.sub(r"^\.param cx=.*$", f".param cx={cx:g} cs={cs:g}", text, count=1, flags=re.M)
    qtxt = " ".join(f"q{i + 1}={v * PC:g}" for i, v in enumerate(q))
    text = re.sub(r"^\.param q1=.*$", f".param {qtxt}", text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.loadtxt(Path(tmp) / "out.txt")
    t = data[:, 0]
    v = data[:, 1::2]
    steady = t >= T_START
    means = [float(v[steady, k].mean()) for k in range(3)]
    if keep:
        tail = t >= t[-1] - 3 * PERIOD
        return means, t[tail], v[tail]
    return means


def row(test, cx, cs, q, means, base):
    """Offset of vo against the case without injection at the same Cx and Cs."""
    offset = means[2] - base
    sens = base / (cx * 1e12)  # V per pF at this point
    return {
        "test": test, "cx_pF": cx * 1e12, "cs_pF": cs * 1e12,
        "q1_pC": q[0], "q2_pC": q[1], "q3_pC": q[2], "q4_pC": q[3],
        "oc_V": means[0], "od_V": means[1], "vo_V": means[2], "vo_base_V": base,
        "offset_mV": offset * 1e3, "offset_fF": offset / sens * 1e3,
    }


def run_all():
    rows = []
    base_cache = {}

    def base(cx, cs):
        key = (cx, cs)
        if key not in base_cache:
            base_cache[key] = simulate(cx, cs)[2]
        return base_cache[key]

    b = base(CX_NOM, CS_NOM)
    for k in range(4):
        q = [0, 0, 0, 0]
        q[k] = SINGLE_Q
        rows.append(row(f"single_s{k + 1}", CX_NOM, CS_NOM, q, simulate(CX_NOM, CS_NOM, q), b))
    for qm in MATCHED_Q:
        q = [0, 0, qm, qm]
        rows.append(row("matched", CX_NOM, CS_NOM, q, simulate(CX_NOM, CS_NOM, q), b))
    q = [SINGLE_Q] * 4
    rows.append(row("matched_all", CX_NOM, CS_NOM, q, simulate(CX_NOM, CS_NOM, q), b))
    for q3 in MISMATCH_Q3:
        q = [0, 0, q3, Q4_REF]
        rows.append(row("mismatch", CX_NOM, CS_NOM, q, simulate(CX_NOM, CS_NOM, q), b))
    q = [0, 0, Q3_MIS, Q4_REF]
    for cx in CX_SWEEP:
        rows.append(row("cx", cx, CS_NOM, q, simulate(cx, CS_NOM, q), base(cx, CS_NOM)))
    for cs in CS_SWEEP:
        rows.append(row("stray", CX_NOM, cs, q, simulate(CX_NOM, cs, q), base(CX_NOM, cs)))
    return rows


def two_point_error(rows):
    """Error after a calibration line through the lowest and highest Cx.

    Returns the largest error in fF over the Cx sweep, with and without
    injection, both read through a line fitted to their own end points.
    """
    cx = np.array([float(r["cx_pF"]) for r in rows])
    out = {}
    for key in ("vo_V", "vo_base_V"):
        v = np.array([float(r[key]) for r in rows])
        slope = (v[-1] - v[0]) / (cx[-1] - cx[0])
        est = cx[0] + (v - v[0]) / slope
        out[key] = float(np.max(np.abs(est - cx)) * 1e3)
    return out


def plot(rows, wave_base, wave_inj):
    IMAGES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

    ax = axes[0, 0]
    for (t, v), label in ((wave_base, "no injection"), (wave_inj, "S3 and S4, 1 pC each")):
        us = (t - t[0]) * 1e6
        ax.plot(us, v[:, 3] * 1e3, label=label)
    ax.set_xlim(0, 2 * PERIOD * 1e6)
    ax.set_xlabel("time [us]")
    ax.set_ylabel("detector electrode v(de) [mV]")
    ax.set_title("Detector electrode voltage, Cx = 1 pF, Cs = 100 pF")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    mis = [r for r in rows if r["test"] == "mismatch"]
    dq = np.array([float(r["q3_pC"]) - float(r["q4_pC"]) for r in mis])
    off = np.array([float(r["offset_fF"]) for r in mis])
    ax.plot(dq, off, "o-")
    ax.axhline(20, color="k", ls=":", lw=1)
    ax.text(dq[0], 21.5, "20 fF, opposite pair", fontsize=8)
    ax.set_xlabel("mismatch q3 - q4 [pC] (q4 = 1 pC)")
    ax.set_ylabel("offset [fF equivalent]")
    ax.set_title("Offset against the mismatch of S3 and S4")

    ax = axes[1, 0]
    cxr = [r for r in rows if r["test"] == "cx"]
    ax.semilogx([float(r["cx_pF"]) for r in cxr], [float(r["offset_mV"]) for r in cxr], "o-")
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("offset [mV]")
    ax.set_title("Offset against Cx (q3 = 1.1 pC, q4 = 1 pC)")
    ax.set_ylim(bottom=0)

    ax = axes[1, 1]
    csr = [r for r in rows if r["test"] == "stray"]
    ax.plot([float(r["cs_pF"]) for r in csr], [float(r["offset_mV"]) for r in csr], "o-")
    ax.set_xlabel("stray capacitance to ground [pF]")
    ax.set_ylabel("offset [mV]")
    ax.set_title("Offset against stray capacitance (q3 = 1.1 pC, q4 = 1 pC)")
    ax.set_ylim(bottom=0)

    for ax in axes.flat:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES / "charge-injection.png", dpi=110)
    plt.close(fig)


def main():
    rows = run_all()
    with open(HERE / "results_charge_injection.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    _, tb, vb = simulate(CX_NOM, CS_NOM, keep=True)
    _, ti, vi = simulate(CX_NOM, CS_NOM, (0, 0, SINGLE_Q, SINGLE_Q), keep=True)
    plot(rows, (tb, vb), (ti, vi))
    for r in rows:
        print(f"{r['test']:12s} cx={r['cx_pF']:5.2f} pF cs={r['cs_pF']:5.0f} pF "
              f"q=({r['q1_pC']},{r['q2_pC']},{r['q3_pC']},{r['q4_pC']}) pC "
              f"offset={r['offset_mV']:8.3f} mV = {r['offset_fF']:8.3f} fF")
    err = two_point_error([r for r in rows if r["test"] == "cx"])
    print(f"two point calibration, largest error: {err['vo_V']:.3f} fF with injection, "
          f"{err['vo_base_V']:.3f} fF without")


if __name__ == "__main__":
    main()
