"""Run the ngspice simulations of the two ECT front ends and plot the results.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python run_simulations.py
Writes results.csv here and the figures to ../images/.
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

# Inter-electrode capacitances of the 12-electrode sensor in the ECTsim model
# go from about 20 fF (opposite electrodes, empty pipe) to about 6 pF (adjacent electrodes).
CX_VALUES = [0.02e-12, 0.05e-12, 0.1e-12, 0.2e-12, 0.5e-12, 1e-12, 2e-12, 4e-12, 6e-12]
CS_VALUES = [0, 20e-12, 50e-12, 100e-12, 200e-12]


def simulate(netlist, cx, cs, diode="D1N4148"):
    """Run one transient simulation and return the columns written by wrdata."""
    text = (HERE / netlist).read_text()
    text = re.sub(r"^\.param .*$", f".param cx={cx:g} cs={cs:g}", text, count=1, flags=re.M)
    text = text.replace(" D1N4148", f" {diode}")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.loadtxt(Path(tmp) / "out.txt")
    t = data[:, 0]
    return t, data[:, 1::2]


def final_value(t, v, t_start):
    """Mean of the signal after t_start (steady state)."""
    return float(v[t >= t_start].mean())


def ac_output(cx, cs=50e-12, diode="D1N4148"):
    t, v = simulate("ac_based_chain.cir", cx, cs, diode)
    return final_value(t, v[:, 3], 350e-6)


def cd_output(cx, cs=100e-12):
    t, v = simulate("charge_discharge.cir", cx, cs)
    return final_value(t, v[:, 2], 1.8e-3)


def main():
    IMAGES.mkdir(exist_ok=True)
    rows = []

    # AC-based chain: waveforms for Cx = 1 pF
    t, v = simulate("ac_based_chain.cir", 1e-12, 50e-12)
    us = t * 1e6
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    win = (us >= 380) & (us <= 386)
    exc = 8 * np.sin(2 * np.pi * 500e3 * t)
    ax = axes[0, 0]
    ax.plot(us[win], exc[win] / 10, label="excitation / 10")
    ax.plot(us[win], v[win, 0], label="transimpedance output")
    ax.set_title("Excitation and transimpedance stage")
    ax = axes[0, 1]
    ax.plot(us[win], v[win, 1], label="gain stage output")
    ax.plot(us[win], v[win, 2], label="rectifier output")
    ax.set_title("Gain stage and full-wave rectifier")
    ax = axes[1, 0]
    ax.plot(us, v[:, 3], color="C3")
    ax.set_title("Filter output (Cx = 1 pF)")
    ax.set_xlabel("time [us]")
    ax = axes[1, 1]
    zoom = us >= 300
    ax.plot(us[zoom], v[zoom, 3] * 1e3, color="C3")
    ax.set_title("Filter output, ripple in steady state")
    ax.set_ylabel("[mV]")
    ax.set_xlabel("time [us]")
    for ax in axes[0]:
        ax.set_xlabel("time [us]")
        ax.legend(loc="upper right", fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("[V]")
    axes[1, 0].set_ylabel("[V]")
    fig.tight_layout()
    fig.savefig(IMAGES / "ac-chain-waveforms.png", dpi=110)
    plt.close(fig)

    # Transfer curves
    ideal = 2 / np.pi * 2 * 8 / 10e-12  # mean of |2 * 8 V * Cx / Cf|, in V per F
    ac_fast = [ac_output(cx) for cx in CX_VALUES]
    ac_slow = [ac_output(cx, diode="D1N4007") for cx in CX_VALUES]
    cd = [cd_output(cx) for cx in CX_VALUES]
    for cx, a, b, c in zip(CX_VALUES, ac_fast, ac_slow, cd):
        rows.append({"test": "transfer", "cx_pF": cx * 1e12, "cs_pF": "",
                     "ac_1n4148_V": a, "ac_1n4007_V": b, "charge_discharge_V": c})

    # Stray capacitance, Cx = 1 pF
    ac_stray = [ac_output(1e-12, cs) for cs in CS_VALUES]
    cd_stray = [cd_output(1e-12, cs) for cs in CS_VALUES]
    for cs, a, c in zip(CS_VALUES, ac_stray, cd_stray):
        rows.append({"test": "stray", "cx_pF": 1.0, "cs_pF": cs * 1e12,
                     "ac_1n4148_V": a, "ac_1n4007_V": "", "charge_discharge_V": c})

    cx_pf = np.array(CX_VALUES) * 1e12
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axes[0]
    ax.loglog(cx_pf, ac_fast, "o-", label="AC-based, 1N4148")
    ax.loglog(cx_pf, np.abs(ac_slow), "s--", label="AC-based, 1N4007")
    ax.loglog(cx_pf, cd, "^-", label="charge/discharge")
    ax.loglog(cx_pf, ideal * np.array(CX_VALUES), "k:", label="AC-based, ideal")
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("output [V]")
    ax.set_title("Output against electrode-pair capacitance")
    ax.legend(fontsize=8)
    ax = axes[1]
    sens_ac = np.array(ac_fast) / cx_pf
    sens_cd = np.array(cd) / cx_pf
    ax.semilogx(cx_pf, 100 * (sens_ac / sens_ac[5] - 1), "o-", label="AC-based, 1N4148")
    ax.semilogx(cx_pf, 100 * (sens_cd / sens_cd[5] - 1), "^-", label="charge/discharge")
    ax.set_xlabel("Cx [pF]")
    ax.set_ylabel("deviation from the 1 pF gain [%]")
    ax.set_title("Linearity")
    ax.legend(fontsize=8)
    ax = axes[2]
    cs_pf = np.array(CS_VALUES) * 1e12
    ax.plot(cs_pf, 100 * (np.array(ac_stray) / ac_stray[0] - 1), "o-", label="AC-based")
    ax.plot(cs_pf, 100 * (np.array(cd_stray) / cd_stray[0] - 1), "^-", label="charge/discharge")
    ax.set_xlabel("stray capacitance to ground [pF]")
    ax.set_ylabel("output change [%]")
    ax.set_title("Effect of stray capacitance (Cx = 1 pF)")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES / "front-end-comparison.png", dpi=110)
    plt.close(fig)

    with open(HERE / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
