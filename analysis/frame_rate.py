"""Time budget of one ECT frame: settling of each front end after a change of
electrode pair, and the frame rate that it allows for the 66 independent pairs.

The change of pair is modelled in ngspice as an instant change of Cx: two
capacitors, each in series with an ideal switch, are swapped at t_sw. The
settling time is the time after t_sw until the output, averaged over one
period of the excitation or of the clocks, stays within a tolerance of its
final value. The tolerance is given as a capacitance error and converted to
volts with the sensitivity of each chain.

Requires ngspice (tested with ngspice-42), numpy and matplotlib.
Usage: python analysis/frame_rate.py [--quick]
Writes analysis/results/frame_rate.csv and images/frame-rate.png.
"""
import argparse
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

ROOT = Path(__file__).resolve().parent.parent
ELEC = ROOT / "electronics"
RESULTS = ROOT / "analysis" / "results"
IMAGES = ROOT / "images"

N_ELECTRODES = 12
N_PAIRS = N_ELECTRODES * (N_ELECTRODES - 1) // 2   # 66 independent pairs
N_PATTERNS = N_ELECTRODES - 1                      # 11 excitation patterns

C_ADJ = 6e-12      # adjacent pair, largest capacitance of the sensor
C_OPP = 0.02e-12   # opposite pair, empty pipe
# Capacitance tolerances: 1% and 0.1% of the 58 fF full scale of an opposite
# pair between empty and full pipe (finite element model of this repository).
FULL_SCALE_OPP = 58e-15
TOLERANCES = {"1%": 0.01 * FULL_SCALE_OPP, "0.1%": 0.001 * FULL_SCALE_OPP}

# Reference delay of the synchronous demodulator for 50 pF of stray
# capacitance (section on synchronous demodulation of the README).
TREF_SYNC = 133e-9

# Ideal switch for the change of pair: the off resistance is high enough that
# the leakage through the open branch is negligible.
SWX_MODEL = ".model SWX SW(VT=2.5 VH=0.1 RON=1 ROFF=1e18)"


def pga_sensitivities():
    """Slope of the x100 and x2 ranges of the programmable gain chain, from
    the calibration points of results_pga.csv, in V/F."""
    rows = list(csv.DictReader(open(ELEC / "results_pga.csv")))
    by_c = {round(float(r["cx_pF"]), 3): r for r in rows}
    s100 = (float(by_c[0.2]["out_x100_V"]) - float(by_c[0.02]["out_x100_V"])) / 0.18e-12
    s2 = (float(by_c[6.0]["out_x2_V"]) - float(by_c[0.8]["out_x2_V"])) / 5.2e-12
    return {2: s100, 0: s2}


def swap_cx(text, ca, cb, tsw):
    """Replace the Cx line of a netlist with two switched capacitors."""
    m = re.search(r"^Cx (\S+) (\S+) \{cx\}$", text, flags=re.M)
    n1, n2 = m.group(1), m.group(2)
    block = "\n".join([
        f"Cxa {n1} xa {ca:g}",
        f"Sxa xa {n2} pa 0 SWX",
        f"Cxb {n1} xb {cb:g}",
        f"Sxb xb {n2} pb 0 SWX",
        f"Vpa pa 0 PWL(0 5 {tsw:g} 5 {tsw + 5e-9:g} 0)",
        f"Vpb pb 0 PWL(0 0 {tsw:g} 0 {tsw + 5e-9:g} 5)",
        SWX_MODEL,
    ])
    return text[:m.start()] + block + text[m.end():]


def run(text, out_node):
    """Run a netlist and return time and the output node voltage."""
    text = re.sub(r"^wrdata .*$", f"wrdata out.txt v({out_node})", text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(ELEC / "models.lib", tmp)
        (Path(tmp) / "run.cir").write_text(text)
        subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.loadtxt(Path(tmp) / "out.txt")
    return data[:, 0], data[:, 1]


def period_average(t, v, period, dt):
    """Resample on a uniform grid and average over one period."""
    tu = np.arange(t[0], t[-1], dt)
    vu = np.interp(tu, t, v)
    n = int(round(period / dt))
    kernel = np.ones(n) / n
    va = np.convolve(vu, kernel, mode="valid")
    return tu[n - 1:], va, tu, vu


def settling(t, v, tsw, period, dt, tol_v):
    """Settling time after tsw for each voltage tolerance, final value and
    peak to peak ripple at the end of the run."""
    ta, va, tu, vu = period_average(t, v, period, dt)
    final = va[-int(round(10 * period / dt)):].mean()
    end = tu >= tu[-1] - 10 * period
    ripple = vu[end].max() - vu[end].min()
    after = ta >= tsw
    ta, va = ta[after], va[after]
    times = {}
    for name, tol in tol_v.items():
        outside = np.nonzero(np.abs(va - final) > tol)[0]
        if len(outside) == 0:
            times[name] = 0.0
        elif outside[-1] >= len(va) - int(round(20 * period / dt)):
            times[name] = float("nan")   # not settled within the run
        else:
            times[name] = float(ta[outside[-1] + 1] - tsw)
    return times, final, ripple


def netlist_cd(k):
    """Charge/discharge circuit with the detector feedback capacitors divided by k."""
    text = (ELEC / "charge_discharge.cir").read_text()
    cf = 1e-9 / k
    text = text.replace("Cfc dc oc 1n", f"Cfc dc oc {cf:g}")
    text = text.replace("Cfd dd od 1n", f"Cfd dd od {cf:g}")
    return text


def netlist_ac(name, k, tref=None):
    """AC chain with the Sallen-Key capacitors divided by k (cutoff times k)."""
    text = (ELEC / name).read_text()
    text = text.replace("C1 f1 vs 4.7n", f"C1 f1 vs {4.7e-9 / k:g}")
    text = text.replace("C2 f2 0 2.2n", f"C2 f2 0 {2.2e-9 / k:g}")
    if tref is not None:
        text = re.sub(r"^\.param tref=.*$", f".param tref={tref:g}", text, count=1, flags=re.M)
    return text


def set_pga_steps(text, sel_a, sel_b, tsw):
    """Make the gain select lines of ac_chain_pga.cir change at tsw."""
    def levels(sel):
        return {"ka": 5 if sel == 0 else 0, "kb1": 5 if sel == 1 else 0,
                "kb2": 5 if sel == 0 else 0}
    la, lb = levels(sel_a), levels(sel_b)
    for line in ("ka", "kb1", "kb2"):
        src = f"V{line} {line} 0 {{{line}}}"
        new = (f"V{line} {line} 0 PWL(0 {la[line]} {tsw:g} {la[line]} "
               f"{tsw + 5e-9:g} {lb[line]})")
        text = text.replace(src, new)
    return text


def simulate_case(chain, k, ca, cb, sens):
    """Run one change of pair and return the settling result."""
    if chain == "charge/discharge":
        tsw, t_after, period, dt = 2e-3, 4e-3 / k, 4e-6, 10e-9
        text = netlist_cd(k)
        node, step = "vo", "10n"
    else:
        tsw, t_after, period, dt = 400e-6, 900e-6 / k, 2e-6, 5e-9
        if chain == "synchronous demodulation":
            text = netlist_ac("ac_chain_sync_demod.cir", k, TREF_SYNC)
        else:
            text = netlist_ac("ac_chain_pga.cir", k)
            sel_a = 0 if ca > 0.8e-12 else 2
            sel_b = 0 if cb > 0.8e-12 else 2
            text = set_pga_steps(text, sel_a, sel_b, tsw)
        node, step = "vs", "5n"
    tstop = tsw + max(t_after, 60 * period)
    text = re.sub(r"^\.tran .*$", f".tran {step} {tstop:g} 0 {step}", text, count=1, flags=re.M)
    text = swap_cx(text, ca, cb, tsw)
    t, v = run(text, node)
    tol_v = {name: tol * sens for name, tol in TOLERANCES.items()}
    times, final, ripple = settling(t, v, tsw, period, dt, tol_v)
    return times, final, ripple, (t, v, tsw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="nominal filters only, one step direction")
    args = parser.parse_args()

    pga_sens = pga_sensitivities()
    # Sensitivities in V/F: charge/discharge 0.75 V/pF (results.csv); the
    # synchronous demodulator and the programmable gain chain use the slope of
    # the range of the final pair.
    cases = []
    k_cd = [1] if args.quick else [1, 2.5, 5]
    k_ac = [1] if args.quick else [1, 2.5, 5]
    steps = [(C_ADJ, C_OPP)] if args.quick else [(C_ADJ, C_OPP), (C_OPP, C_ADJ)]
    for k in k_cd:
        cases.append(("charge/discharge", k))
    for k in k_ac:
        cases.append(("synchronous demodulation", k))
    cases.append(("programmable gain rectifier", 1))

    rows, traces = [], {}
    for chain, k in cases:
        for ca, cb in steps:
            if chain == "charge/discharge":
                sens = 0.75 / 1e-12
            elif chain == "synchronous demodulation":
                sens = 0.97 / 1e-12
            else:
                sens = pga_sens[0 if cb > 0.8e-12 else 2]
            times, final, ripple, trace = simulate_case(chain, k, ca, cb, sens)
            if k == 1 and ca == C_ADJ:
                traces[chain] = (trace, sens, final)
            row = {"chain": chain, "speed_factor": k,
                   "from_pF": ca * 1e12, "to_pF": cb * 1e12,
                   "sensitivity_V_per_pF": sens * 1e-12, "final_V": final,
                   "ripple_pp_mV": ripple * 1e3,
                   "ripple_pp_fF": ripple / sens * 1e15,
                   "settle_1pct_us": times["1%"] * 1e6,
                   "settle_0p1pct_us": times["0.1%"] * 1e6}
            rows.append(row)
            print(f"{chain:30s} k={k:<4g} {ca * 1e12:5.2f} -> {cb * 1e12:5.2f} pF: "
                  f"settle {row['settle_1pct_us']:7.1f} us (1%), "
                  f"{row['settle_0p1pct_us']:7.1f} us (0.1%), ripple {row['ripple_pp_fF']:.3f} fF")

    # Frame rate from the worst step direction of each chain and speed
    summary = []
    for chain, k in cases:
        sub = [r for r in rows if r["chain"] == chain and r["speed_factor"] == k]
        for tol in ("1pct", "0p1pct"):
            t_pair = max(r[f"settle_{tol}_us"] for r in sub) * 1e-6
            summary.append({"chain": chain, "speed_factor": k, "tolerance": tol,
                            "t_pair_us": t_pair * 1e6,
                            "fps_one_channel": 1 / (N_PAIRS * t_pair),
                            "fps_parallel": 1 / (N_PATTERNS * t_pair)})
    for s in summary:
        print(f"{s['chain']:30s} k={s['speed_factor']:<4g} {s['tolerance']:6s} "
              f"t_pair {s['t_pair_us']:7.1f} us, {s['fps_one_channel']:7.1f} fps one channel, "
              f"{s['fps_parallel']:7.1f} fps parallel")

    if not args.quick:
        RESULTS.mkdir(exist_ok=True)
        with open(RESULTS / "frame_rate.csv", "w", newline="") as f:
            fields = list(rows[0].keys()) + ["tolerance", "t_pair_us",
                                             "fps_one_channel", "fps_parallel"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)
            for s in summary:
                w.writerow(s)
        plot(traces, summary)


def plot(traces, summary):
    IMAGES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    for i, (chain, ((t, v, tsw), sens, final)) in enumerate(traces.items()):
        period = 4e-6 if chain == "charge/discharge" else 2e-6
        dt = 10e-9 if chain == "charge/discharge" else 5e-9
        ta, va, _, _ = period_average(t, v, period, dt)
        sel = ta >= tsw - 50e-6
        err = np.abs(va[sel] - final) / sens * 1e15
        ax.semilogy((ta[sel] - tsw) * 1e6, np.maximum(err, 1e-4), color=f"C{i}", label=chain)
    for name, tol in TOLERANCES.items():
        ax.axhline(tol * 1e15, color="k", ls=":", lw=0.8)
        ax.text(5, tol * 1e15 * 1.2, f"{name} of 58 fF", fontsize=8)
    ax.set_xlim(-50, 2000)
    ax.set_xlabel("time after the change of pair [us]")
    ax.set_ylabel("error, as a capacitance [fF]")
    ax.set_title("Settling after a 6 pF to 20 fF change")
    ax.legend(fontsize=8)

    ax = axes[1]
    for i, chain in enumerate(["charge/discharge", "synchronous demodulation"]):
        sub = [s for s in summary if s["chain"] == chain and s["tolerance"] == "0p1pct"]
        ax.plot([s["speed_factor"] for s in sub], [s["t_pair_us"] for s in sub],
                "o-", color=f"C{i}", label=chain)
    ax.set_xlabel("speed factor k (filter time constant divided by k)")
    ax.set_ylabel("settling time per pair, 0.1% [us]")
    ax.set_title("Settling against the filter speed")
    ax.legend(fontsize=8)

    ax = axes[2]
    labels, one, par = [], [], []
    for s in summary:
        if s["tolerance"] != "0p1pct":
            continue
        short = {"charge/discharge": "C/D", "synchronous demodulation": "sync",
                 "programmable gain rectifier": "PGA"}[s["chain"]]
        labels.append(f"{short} k={s['speed_factor']:g}")
        one.append(s["fps_one_channel"])
        par.append(s["fps_parallel"])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, one, 0.4, label="one front end, 66 pairs in turn")
    ax.bar(x + 0.2, par, 0.4, label="one front end per electrode, 11 patterns")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("frames per second (0.1% settling)")
    ax.set_title("Frame rate set by the settling")
    ax.legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES / "frame-rate.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
