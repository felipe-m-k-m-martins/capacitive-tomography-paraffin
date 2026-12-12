"""Noise analysis of the transimpedance stage of the AC-based chain
(tia_noise.cir) with the ngspice .noise analysis, and the capacitance
resolution that follows from it after demodulation and the 5 kHz low-pass
filter.

The op amp noise densities en and in are swept over assumed values; they are
not the data of a specific op amp.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python noise_analysis.py
Writes results_noise.csv here and images/tia-noise.png.
"""
import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "images"

F_EXC = 500e3
V_EXC = 8.0
K_B = 1.380649e-23
T_NOISE = 300.15  # ngspice default temperature, 27 C

# Values of ac_based_chain.cir
RF, CF = 1e6, 10e-12
R1, R2 = 10e3, 20e3
# Op amp model of models.lib: transconductance 1e-3 S into 1e8 Ohm and 15.9 pF
A0 = 1e-3 * 1e8
WP = 1 / (1e8 * 15.9e-12)
# Sallen-Key low-pass of ac_based_chain.cir
R9, R10, C1, C2 = 10e3, 10e3, 4.7e-9, 2.2e-9

CS_NOMINAL = 50e-12
EN_VALUES = [1e-9, 2e-9, 5e-9, 10e-9, 20e-9]
IN_VALUES = [1e-15, 1e-12]
CS_VALUES = [0.0, 20e-12, 50e-12, 100e-12, 200e-12]
CX_VALUES = [0.02e-12, 1e-12, 6e-12]
EN_NOMINAL, IN_NOMINAL = 5e-9, 1e-15
N_HARMONICS = 10  # odd harmonics 1, 3, ..., 19 for the square wave reference

# Resolution targets from analysis/noise_study.py: rms capacitance noise for
# 40 dB SNR on the three test objects (opposite and adjacent pairs)
TARGETS_FF = {"opposite pairs, 40 dB": 0.012, "adjacent pairs, 40 dB": 0.071}


def filter_response(f):
    """Transfer function of the unity gain Sallen-Key low-pass."""
    s = 2j * np.pi * np.asarray(f)
    return 1 / (1 + s * C2 * (R9 + R10) + s**2 * R9 * R10 * C1 * C2)


def filter_enbw():
    """Equivalent noise bandwidth of the low-pass filter, in Hz."""
    f = np.linspace(0, 2e6, 2_000_001)
    return float(np.trapezoid(np.abs(filter_response(f)) ** 2, f))


def run_noise(cx=1e-12, cs=CS_NOMINAL, en=EN_NOMINAL, in_=IN_NOMINAL):
    """Run tia_noise.cir once.

    Returns a dict with the frequency vector, the output noise densities at o1
    and o2 with the contribution of each source (V/sqrt(Hz)) and the complex
    transfer from the excitation to o1 and o2 at 500 kHz (per volt).
    """
    text = (HERE / "tia_noise.cir").read_text()
    text = re.sub(r"^\.param cx=.*$", f".param cx={cx:g} cs={cs:g}", text, count=1, flags=re.M)
    text = re.sub(r"^\.param en=.*$", f".param en={en:g} in={in_:g}", text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        gain = np.loadtxt(Path(tmp) / "gain.txt").ravel()
        n1 = np.loadtxt(Path(tmp) / "noise_o1.txt")
        n2 = np.loadtxt(Path(tmp) / "noise_o2.txt")
    v1, v2 = n1[:, 1::2], n2[:, 1::2]
    return {
        "f": n1[:, 0],
        "o1": v1[:, 0],
        "o1_parts": {"Rf": v1[:, 1], "en": v1[:, 2], "in": v1[:, 3]},
        "o2": v2[:, 0],
        "o2_parts": {"Rf": v2[:, 1], "en, transimpedance": v2[:, 2],
                     "in, transimpedance": v2[:, 3], "R1": v2[:, 4], "R2": v2[:, 5],
                     "en, gain stage": v2[:, 6], "in, gain stage": v2[:, 7]},
        "h1": complex(gain[1], gain[2]),
        "h2": complex(gain[4], gain[5]),
    }


def density_at(f, density, f0):
    """Noise density at f0, interpolated on a log scale."""
    return float(np.exp(np.interp(np.log(f0), np.log(f), np.log(density))))


def resolution(f, density, h, cx, enbw):
    """rms capacitance noise (F) after demodulation and low-pass filtering.

    The signal at the output is a 500 kHz sine of amplitude V_EXC |h|, which is
    proportional to Cx. A demodulator with a sine reference measures it with
    an rms noise of sqrt(2 S(f0) ENBW), with S the one-sided output noise
    density. A square wave reference also picks up the noise around the odd
    harmonics, weighted by 1/n^2.
    Returns the resolution with a sine and with a square wave reference.
    """
    sens = V_EXC * abs(h) / cx  # output amplitude per farad
    s0 = density_at(f, density, F_EXC) ** 2
    sq = sum(density_at(f, density, n * F_EXC) ** 2 / n**2
             for n in range(1, 2 * N_HARMONICS, 2))
    return np.sqrt(2 * s0 * enbw) / sens, np.sqrt(2 * sq * enbw) / sens


def analytic_o1(f, cx, cs, en, in_):
    """Output noise density at o1 from the small signal equations of the
    transimpedance stage with the single pole op amp of models.lib (output
    resistance neglected). Used to check the ngspice result."""
    w = 2 * np.pi * np.asarray(f)
    a = A0 / (1 + 1j * w / WP)
    yf = 1 / RF + 1j * w * CF
    yin = 1j * w * (cx + cs)
    zt = 1 / (yf + (yf + yin) / a)  # transimpedance seen by a current into din
    beta = yf / (yf + yin)
    e_out = en * np.abs(a / (1 + a * beta))
    i_out = np.sqrt(4 * K_B * T_NOISE / RF + in_**2) * np.abs(zt)
    return np.sqrt(e_out**2 + i_out**2)


def case(cx, cs, en, in_, enbw):
    r = run_noise(cx, cs, en, in_)
    res1 = resolution(r["f"], r["o1"], r["h1"], cx, enbw)
    res2 = resolution(r["f"], r["o2"], r["h2"], cx, enbw)
    parts = {k: density_at(r["f"], v, F_EXC) for k, v in r["o1_parts"].items()}
    return {
        "cx_pF": cx * 1e12, "cs_pF": cs * 1e12, "en_nV": en * 1e9, "in_pA": in_ * 1e12,
        "sens_o1_V_per_pF": V_EXC * abs(r["h1"]) / cx * 1e-12,
        "noise_o1_nV": density_at(r["f"], r["o1"], F_EXC) * 1e9,
        "rf_part_nV": parts["Rf"] * 1e9, "en_part_nV": parts["en"] * 1e9,
        "in_part_nV": parts["in"] * 1e9,
        "res_o1_sine_fF": res1[0] * 1e15, "res_o1_square_fF": res1[1] * 1e15,
        "res_o2_sine_fF": res2[0] * 1e15, "res_o2_square_fF": res2[1] * 1e15,
    }


FIELDS = ["sweep", "cx_pF", "cs_pF", "en_nV", "in_pA", "sens_o1_V_per_pF", "noise_o1_nV",
          "rf_part_nV", "en_part_nV", "in_part_nV", "res_o1_sine_fF", "res_o1_square_fF",
          "res_o2_sine_fF", "res_o2_square_fF"]


def main():
    enbw = filter_enbw()
    print(f"equivalent noise bandwidth of the low-pass filter: {enbw:.0f} Hz")
    rows = []
    for in_ in IN_VALUES:
        for en in EN_VALUES:
            rows.append({"sweep": "en", **case(1e-12, CS_NOMINAL, en, in_, enbw)})
    for cs in CS_VALUES:
        rows.append({"sweep": "cs", **case(1e-12, cs, EN_NOMINAL, IN_NOMINAL, enbw)})
    for cx in CX_VALUES:
        rows.append({"sweep": "cx", **case(cx, CS_NOMINAL, EN_NOMINAL, IN_NOMINAL, enbw)})

    with open(HERE / "results_noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (r[k] if k == "sweep" else f"{r[k]:.5g}") for k in FIELDS})

    print(f"{'sweep':5} {'Cx':>6} {'Cs':>5} {'en':>5} {'in':>6} {'S(f0)':>7} "
          f"{'Rf':>6} {'en':>6} {'in':>6} {'sine':>8} {'square':>8} {'+gain':>8}")
    for r in rows:
        print(f"{r['sweep']:5} {r['cx_pF']:6.2f} {r['cs_pF']:5.0f} {r['en_nV']:5.0f} "
              f"{r['in_pA']:6.3f} {r['noise_o1_nV']:7.2f} {r['rf_part_nV']:6.2f} "
              f"{r['en_part_nV']:6.2f} {r['in_part_nV']:6.2f} {r['res_o1_sine_fF']:8.5f} "
              f"{r['res_o1_square_fF']:8.5f} {r['res_o2_square_fF']:8.5f}")

    plot(rows, enbw)


def plot(rows, enbw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nominal = run_noise()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    f = nominal["f"]
    ax.loglog(f, nominal["o1"] * 1e9, color="black", lw=2, label="total at o1")
    colors = {"Rf": "tab:green", "en": "tab:blue", "in": "tab:orange"}
    for k, v in nominal["o1_parts"].items():
        ax.loglog(f, v * 1e9, color=colors[k], label=f"{k} part")
    ax.loglog(f, analytic_o1(f, 1e-12, CS_NOMINAL, EN_NOMINAL, IN_NOMINAL) * 1e9,
              "k:", label="hand calculation")
    for n in range(1, 8, 2):
        ax.axvline(n * F_EXC, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Output noise density (nV/√Hz)")
    ax.set_title("Transimpedance stage output noise\n"
                 "Cx = 1 pF, Cs = 50 pF, en = 5 nV/√Hz, in = 1 fA/√Hz", fontsize=10)
    ax.set_ylim(1e-2, 1e3)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    for in_, ls in zip(IN_VALUES, ("-", "--")):
        in_label = f"{in_ * 1e15:g} fA/√Hz" if in_ < 1e-12 else f"{in_ * 1e12:g} pA/√Hz"
        sel = [r for r in rows if r["sweep"] == "en" and r["in_pA"] == in_ * 1e12]
        en = [r["en_nV"] for r in sel]
        ax.loglog(en, [r["res_o1_square_fF"] for r in sel], "o" + ls, color="tab:blue",
                  label=f"transimpedance stage, in = {in_label}")
        ax.loglog(en, [r["res_o2_square_fF"] for r in sel], "s" + ls, color="tab:red",
                  label=f"with the x2 gain stage, in = {in_label}")
    for (name, v), c in zip(TARGETS_FF.items(), ("gray", "silver")):
        ax.axhline(v, color=c, ls=":", label=f"target, {name}")
    ax.set_xlabel("Op amp voltage noise en (nV/√Hz)")
    ax.set_ylabel("rms capacitance noise (fF)")
    ax.set_title(f"Resolution, square wave reference, ENBW {enbw / 1e3:.2f} kHz\n"
                 "Cx = 1 pF, Cs = 50 pF", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[2]
    sel = [r for r in rows if r["sweep"] == "cs"]
    cs = [r["cs_pF"] for r in sel]
    ax.plot(cs, [r["res_o1_sine_fF"] * 1e3 for r in sel], "o-", label="sine reference")
    ax.plot(cs, [r["res_o1_square_fF"] * 1e3 for r in sel], "s-", label="square wave reference")
    ax.plot(cs, [r["res_o2_square_fF"] * 1e3 for r in sel], "^-",
            label="square wave, with the x2 gain stage")
    ax.set_xlabel("Stray capacitance Cs (pF)")
    ax.set_ylabel("rms capacitance noise (aF)")
    ax.set_title("Effect of the stray capacitance\nCx = 1 pF, en = 5 nV/√Hz, in = 1 fA/√Hz",
                 fontsize=10)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Noise of the AC-based chain front end (ngspice .noise, simulation only)",
                 fontsize=12)
    fig.tight_layout()
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / "tia-noise.png", dpi=110)


if __name__ == "__main__":
    main()
