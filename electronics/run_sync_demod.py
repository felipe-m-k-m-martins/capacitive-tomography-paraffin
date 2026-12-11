"""Run the AC-based chain with synchronous demodulation (ac_chain_sync_demod.cir)
and compare its linearity and its sensitivity to the stray capacitance with
the chain with the precision rectifier (fixed and programmable gain) and the
charge/discharge circuit.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python run_sync_demod.py
Writes results_sync_demod.csv here and images/ac-chain-sync-demod.png.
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

import run_pga as pga
import run_simulations as sims

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "images"

F_EXC = 500e3
CS_NOMINAL = 50e-12
T_STEADY = 350e-6


def simulate_sd(cx, cs=CS_NOMINAL, tref=0.0):
    """Run one transient simulation of ac_chain_sync_demod.cir.

    Returns the time vector and the columns o1, o2, vd and vs.
    """
    text = (HERE / "ac_chain_sync_demod.cir").read_text()
    text = re.sub(r"^\.param cx=.*$", f".param cx={cx:g} cs={cs:g}", text, count=1, flags=re.M)
    text = re.sub(r"^\.param tref=.*$", f".param tref={tref:g}", text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.loadtxt(Path(tmp) / "out.txt")
    return data[:, 0], data[:, 1::2]


def sd_output(cx, cs=CS_NOMINAL, tref=0.0):
    """Filter output averaged in steady state."""
    t, v = simulate_sd(cx, cs, tref)
    return float(v[t >= T_STEADY, 3].mean())


def phase_lag(t, x, f=F_EXC):
    """Phase lag of x behind the excitation sin(2 pi f t), in radians,
    from the projection of x on sin and cos over whole periods in steady state."""
    period = 1 / f
    n = int((t[-1] - T_STEADY) / period)
    sel = (t >= t[-1] - n * period)
    ts, xs = t[sel], x[sel]
    s = np.trapezoid(xs * np.sin(2 * np.pi * f * ts), ts)
    c = np.trapezoid(xs * np.cos(2 * np.pi * f * ts), ts)
    return float(-np.arctan2(c, s))


def reference_delay(cx=1e-12, cs=CS_NOMINAL):
    """Delay that puts the reference in phase with the gain stage output."""
    t, v = simulate_sd(cx, cs)
    phi = phase_lag(t, v[:, 1])
    return phi / (2 * np.pi * F_EXC), phi


def load_csv(name):
    with open(HERE / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    IMAGES.mkdir(exist_ok=True)
    tref, phi = reference_delay()
    print(f"phase lag of the gain stage at Cs = 50 pF: {np.degrees(phi):.1f} deg, "
          f"reference delay {tref * 1e9:.1f} ns")

    # Transfer from 20 fF to 6 pF, Cs = 50 pF, with the reference in phase with
    # the excitation and with the reference delayed to the gain stage output
    cxs = pga.CX_SWEEP
    pga_rows = load_csv("results_pga.csv")
    i1, i2 = cxs.index(0.02e-12), cxs.index(6e-12)
    refs = (0.0, tref)
    transfer = {}
    rows = []
    for delay in refs:
        out = [sd_output(cx, tref=delay) for cx in cxs]
        transfer[delay] = out
        k, b = pga.two_point_line(cxs[i1], out[i1], cxs[i2], out[i2])
        lines = {}
        for r in pga.RANGES:
            c1, c2 = r["cal"]
            lines[r["sel"]] = pga.two_point_line(c1, out[cxs.index(c1)], c2, out[cxs.index(c2)])
        for i, cx in enumerate(cxs):
            est = (out[i] - b) / k
            kr, br = lines[pga.select_range(cx)["sel"]]
            est_r = (out[i] - br) / kr
            rows.append({
                "test": "transfer", "cx_pF": cx * 1e12, "cs_pF": CS_NOMINAL * 1e12,
                "tref_ns": delay * 1e9, "out_V": out[i],
                "one_line_error_fF": (est - cx) * 1e15,
                "one_line_error_pct": 100 * (est - cx) / cx,
                "per_range_error_fF": (est_r - cx) * 1e15,
                "per_range_error_pct": 100 * (est_r - cx) / cx,
            })

    # Stray capacitance, Cx = 1 pF, same two references
    stray = {}
    for delay in refs:
        stray[delay] = [sd_output(1e-12, cs, delay) for cs in sims.CS_VALUES]
        for cs, v in zip(sims.CS_VALUES, stray[delay]):
            rows.append({
                "test": "stray", "cx_pF": 1.0, "cs_pF": cs * 1e12,
                "tref_ns": delay * 1e9, "out_V": v,
                "one_line_error_fF": "", "one_line_error_pct": "",
                "per_range_error_fF": "", "per_range_error_pct": "",
            })

    with open(HERE / "results_sync_demod.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    base = [r for r in load_csv("results.csv") if r["test"] == "stray"]
    ac_stray = np.array([float(r["ac_1n4148_V"]) for r in base])
    cd_stray = np.array([float(r["charge_discharge_V"]) for r in base])
    cs_pf = np.array(sims.CS_VALUES) * 1e12
    cx_pf = np.array(cxs) * 1e12

    def errors(delay, key):
        return [abs(r[key]) for r in rows
                if r["test"] == "transfer" and r["tref_ns"] == delay * 1e9]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.loglog(cx_pf, transfer[tref], "o-", label="synchronous demodulation, x2")
    ax.loglog(cx_pf, [abs(float(r["fixed_out_V"])) for r in pga_rows], "k:",
              label="rectifier, fixed x2")
    ax.loglog(cx_pf, [float(r["out_V"]) for r in pga_rows], "s--", ms=4,
              label="rectifier, programmable gain")
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("filter output [V]")
    ax.set_title("Output, Cs = 50 pF")
    ax.legend(fontsize=8)
    ax = axes[1]
    keep = [i for i in range(len(cxs)) if i not in (i1, i2)]
    cal_points = {cxs.index(c) for r in pga.RANGES for c in r["cal"]}
    keep_r = [i for i in range(len(cxs)) if i not in cal_points]
    def pick(values, idx):
        return [values[i] for i in idx]

    ax.semilogx(cx_pf[keep], pick(errors(0.0, "one_line_error_pct"), keep), "o-",
                label="sync. demod., reference at 0 deg, one line")
    ax.semilogx(cx_pf[keep], pick(errors(tref, "one_line_error_pct"), keep), "D-",
                label="sync. demod., delayed reference, one line")
    ax.semilogx(cx_pf[keep_r], pick(errors(tref, "per_range_error_pct"), keep_r), "v-",
                label="sync. demod., delayed reference, line per range")
    ax.semilogx(cx_pf[keep], [abs(float(pga_rows[i]["fixed_error_pct"])) for i in keep], "^:",
                label="rectifier, fixed x2, one line")
    ax.semilogx(cx_pf[keep_r], [abs(float(pga_rows[i]["error_pct"])) for i in keep_r], "s--",
                ms=4, label="rectifier, programmable gain, line per range")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e3)
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("|error of the estimated Cx| [%]")
    ax.set_title("Linearity after calibration (calibration points left out)")
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[2]
    ax.plot(cs_pf, np.array(stray[0.0]) / stray[0.0][0], "o-",
            label="synchronous demodulation, reference at 0 deg")
    ax.plot(cs_pf, np.array(stray[tref]) / stray[tref][0], "D-",
            label=f"synchronous demodulation, reference delayed {tref * 1e9:.0f} ns")
    ax.plot(cs_pf, ac_stray / ac_stray[0], "^:", label="rectifier, fixed x2")
    ax.plot(cs_pf, cd_stray / cd_stray[0], "s--", label="charge/discharge")
    ax.set_xlabel("stray capacitance Cs [pF]")
    ax.set_ylabel("output / output with Cs = 0")
    ax.set_title("Effect of the stray capacitance, Cx = 1 pF")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES / "ac-chain-sync-demod.png", dpi=110)
    plt.close(fig)

    for row in rows:
        print({key: (round(v, 6) if isinstance(v, float) else v) for key, v in row.items()})


if __name__ == "__main__":
    main()
