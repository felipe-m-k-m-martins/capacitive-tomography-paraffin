"""Checks of the ngspice front end simulations in electronics/.

The quick mode (default) checks results.csv and reruns a few cases of each
netlist. Set ECT_FULL=1 to rerun every case of results.csv.
Set REQUIRE_NGSPICE=1 to fail instead of skipping when ngspice is missing.
"""
import csv
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ELECTRONICS = ROOT / "electronics"
sys.path.insert(0, str(ELECTRONICS))

import run_simulations as sims  # noqa: E402
import run_pga as pga  # noqa: E402
import run_sync_demod as sd  # noqa: E402
import noise_analysis as na  # noqa: E402
import run_charge_injection as ci  # noqa: E402

HAVE_NGSPICE = shutil.which("ngspice") is not None
FULL = os.environ.get("ECT_FULL") == "1"

# Expected charge/discharge gain: 2 * f * Vc * Rf = 2 * 250 kHz * 10 V * 150 kOhm
CD_GAIN_V_PER_PF = 2 * 250e3 * 10 * 150e3 * 1e-12

needs_ngspice = pytest.mark.skipif(
    not HAVE_NGSPICE and os.environ.get("REQUIRE_NGSPICE") != "1",
    reason="ngspice not installed",
)


def load_results():
    with open(ELECTRONICS / "results.csv", newline="") as f:
        return list(csv.DictReader(f))


def transfer_rows():
    return [r for r in load_results() if r["test"] == "transfer"]


def stray_rows():
    return [r for r in load_results() if r["test"] == "stray"]


def test_results_csv_layout():
    rows = load_results()
    assert list(rows[0].keys()) == [
        "test", "cx_pF", "cs_pF", "ac_1n4148_V", "ac_1n4007_V", "charge_discharge_V",
    ]
    cx = [float(r["cx_pF"]) for r in transfer_rows()]
    assert cx == pytest.approx([c * 1e12 for c in sims.CX_VALUES])
    cs = [float(r["cs_pF"]) for r in stray_rows()]
    assert cs == pytest.approx([c * 1e12 for c in sims.CS_VALUES])
    for r in rows:
        for key in ("ac_1n4148_V", "charge_discharge_V"):
            assert math.isfinite(float(r[key]))


def test_charge_discharge_gain_and_linearity():
    for r in transfer_rows():
        cx = float(r["cx_pF"])
        gain = float(r["charge_discharge_V"]) / cx
        assert gain == pytest.approx(CD_GAIN_V_PER_PF, rel=0.01)
    gains = [float(r["charge_discharge_V"]) / float(r["cx_pF"]) for r in transfer_rows()]
    assert (max(gains) - min(gains)) / gains[5] < 1e-3


def test_charge_discharge_stray_insensitive():
    out = [float(r["charge_discharge_V"]) for r in stray_rows()]
    assert max(abs(v / out[0] - 1) for v in out) < 0.005


def test_ac_chain_monotonic_and_scale():
    out = [float(r["ac_1n4148_V"]) for r in transfer_rows()]
    assert all(b > a for a, b in zip(out, out[1:]))
    ideal = 2 / math.pi * 2 * 8 / 10e-12 * 1e-12  # V per pF
    at_1pf = out[5] / 1.0
    assert at_1pf == pytest.approx(ideal, rel=0.15)


def test_netlists_are_complete():
    for name in ("ac_based_chain.cir", "charge_discharge.cir", "ac_chain_pga.cir",
                 "ac_chain_sync_demod.cir", "charge_injection.cir"):
        text = (ELECTRONICS / name).read_text()
        assert ".include models.lib" in text
        assert ".param cx=" in text
        assert "wrdata out.txt" in text
        assert text.rstrip().endswith(".end")


def cases(values, quick):
    return values if FULL else quick


@needs_ngspice
@pytest.mark.parametrize("index", cases(list(range(9)), [2, 5, 8]))
def test_rerun_transfer(index):
    row = transfer_rows()[index]
    cx = sims.CX_VALUES[index]
    assert sims.cd_output(cx) == pytest.approx(float(row["charge_discharge_V"]), rel=0.01)
    assert sims.ac_output(cx) == pytest.approx(float(row["ac_1n4148_V"]), rel=0.02, abs=1e-4)


@needs_ngspice
@pytest.mark.parametrize("index", cases(list(range(5)), [4]))
def test_rerun_stray(index):
    row = stray_rows()[index]
    cs = sims.CS_VALUES[index]
    assert sims.cd_output(1e-12, cs) == pytest.approx(float(row["charge_discharge_V"]), rel=0.01)
    assert sims.ac_output(1e-12, cs) == pytest.approx(float(row["ac_1n4148_V"]), rel=0.02)


def load_pga():
    with open(ELECTRONICS / "results_pga.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_pga_results_layout_and_ranges():
    rows = load_pga()
    cx = [float(r["cx_pF"]) for r in rows]
    assert cx == pytest.approx([c * 1e12 for c in pga.CX_SWEEP])
    for r in rows:
        expected = pga.GAINS[pga.select_range(float(r["cx_pF"]) * 1e-12)["sel"]]
        assert int(r["gain"]) == expected
        # the selected gain keeps the gain stage away from the 13.5 V output limit
        assert float(r["gain_stage_peak_V"]) < 12.5
        assert float(r["out_V"]) > 0.5


def test_pga_linearity_against_fixed_gain():
    rows = load_pga()
    pga_err = [abs(float(r["error_pct"])) for r in rows]
    fixed_err = [abs(float(r["fixed_error_pct"])) for r in rows]
    assert max(pga_err) < 0.5
    assert max(fixed_err) > 20
    assert max(abs(float(r["error_fF"])) for r in rows) < 10


def test_pga_x2_matches_fixed_chain():
    for r in load_pga():
        assert float(r["out_x2_V"]) == pytest.approx(float(r["fixed_out_V"]), rel=0.01, abs=1e-4)


@needs_ngspice
@pytest.mark.parametrize("index", cases(list(range(len(pga.CX_SWEEP))), [2, 13]))
def test_rerun_pga(index):
    row = load_pga()[index]
    cx = pga.CX_SWEEP[index]
    sel = pga.select_range(cx)["sel"]
    assert pga.pga_output(cx, sel) == pytest.approx(float(row["out_V"]), rel=0.002)


def load_sd():
    with open(ELECTRONICS / "results_sync_demod.csv", newline="") as f:
        return list(csv.DictReader(f))


def sd_rows(test, delayed):
    rows = [r for r in load_sd() if r["test"] == test]
    return [r for r in rows if (float(r["tref_ns"]) > 0) == delayed]


def test_phase_lag_of_a_known_sine():
    t = np.linspace(0, 400e-6, 200001)
    x = 3 * np.sin(2 * np.pi * sd.F_EXC * t - np.radians(30))
    assert sd.phase_lag(t, x) == pytest.approx(np.radians(30), abs=1e-4)


def test_sync_demod_results_layout():
    for delayed in (False, True):
        cx = [float(r["cx_pF"]) for r in sd_rows("transfer", delayed)]
        assert cx == pytest.approx([c * 1e12 for c in pga.CX_SWEEP])
        cs = [float(r["cs_pF"]) for r in sd_rows("stray", delayed)]
        assert cs == pytest.approx([c * 1e12 for c in sims.CS_VALUES])
    delays = {float(r["tref_ns"]) for r in load_sd()}
    assert len(delays) == 2 and 50 < max(delays) < 250


def test_sync_demod_has_no_dead_zone():
    # the output stays proportional to Cx down to 20 fF, unlike the rectifier
    for delayed in (False, True):
        rows = sd_rows("transfer", delayed)
        sens = [float(r["out_V"]) / float(r["cx_pF"]) for r in rows]
        at_1pf = sens[pga.CX_SWEEP.index(1e-12)]
        assert sens[0] == pytest.approx(at_1pf, rel=0.01)
        assert max(abs(s / at_1pf - 1) for s in sens) < 0.03
    fixed = [float(r["fixed_out_V"]) / float(r["cx_pF"]) for r in load_pga()]
    assert fixed[0] < 0.01 * fixed[pga.CX_SWEEP.index(1e-12)]


def test_sync_demod_linearity():
    rows = sd_rows("transfer", True)
    assert max(abs(float(r["one_line_error_pct"])) for r in rows) < 1.0
    small = [r for r in rows if float(r["cx_pF"]) <= 0.8]
    assert max(abs(float(r["per_range_error_pct"])) for r in small) < 0.1
    assert max(abs(float(r["per_range_error_fF"])) for r in rows) < 15
    centered = max(abs(float(r["one_line_error_pct"])) for r in rows)
    at_zero = max(abs(float(r["one_line_error_pct"])) for r in sd_rows("transfer", False))
    assert centered < at_zero


def test_sync_demod_stray_capacitance():
    out0 = [float(r["out_V"]) for r in sd_rows("stray", False)]
    outd = [float(r["out_V"]) for r in sd_rows("stray", True)]
    # with the delayed reference the output changes by less than 2% up to 50 pF
    assert max(abs(v / outd[0] - 1) for v in outd[:3]) < 0.02
    # at 200 pF the output falls with both references, more with the one at 0 degrees
    assert outd[-1] / outd[0] < 0.7
    assert out0[-1] / out0[0] < outd[-1] / outd[0]


@needs_ngspice
@pytest.mark.parametrize("index", cases(list(range(len(pga.CX_SWEEP))), [0, 11]))
def test_rerun_sync_demod(index):
    rows = sd_rows("transfer", True)
    row = rows[index]
    tref = float(row["tref_ns"]) * 1e-9
    out = sd.sd_output(pga.CX_SWEEP[index], tref=tref)
    assert out == pytest.approx(float(row["out_V"]), rel=0.002)


def load_noise():
    with open(ELECTRONICS / "results_noise.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_noise_results_layout():
    rows = load_noise()
    assert list(rows[0].keys()) == na.FIELDS
    assert len([r for r in rows if r["sweep"] == "en"]) == len(na.EN_VALUES) * len(na.IN_VALUES)
    cs = [float(r["cs_pF"]) for r in rows if r["sweep"] == "cs"]
    assert cs == pytest.approx([c * 1e12 for c in na.CS_VALUES])


def test_filter_enbw():
    # second order low-pass with fc about 5 kHz
    assert 5000 < na.filter_enbw() < 6500


def test_noise_parts_add_up():
    for r in load_noise():
        total = math.sqrt(sum(float(r[k]) ** 2 for k in ("rf_part_nV", "en_part_nV", "in_part_nV")))
        assert total == pytest.approx(float(r["noise_o1_nV"]), rel=0.01)


def test_noise_resolution_trends():
    rows = load_noise()
    en_rows = [r for r in rows if r["sweep"] == "en" and float(r["in_pA"]) < 0.01]
    res = [float(r["res_o1_square_fF"]) for r in en_rows]
    assert res == sorted(res)
    # with 50 pF of stray capacitance and en of 5 nV/sqrt(Hz) the en part dominates
    nominal = [r for r in rows if r["sweep"] == "cs" and float(r["cs_pF"]) == 50][0]
    assert float(nominal["en_part_nV"]) > 5 * float(nominal["rf_part_nV"])
    cs = [float(r["res_o1_square_fF"]) for r in rows if r["sweep"] == "cs"]
    assert cs == sorted(cs)
    # the gain stage adds noise; the square wave reference adds the harmonics
    for r in rows:
        assert float(r["res_o2_square_fF"]) > float(r["res_o1_square_fF"])
        assert float(r["res_o1_square_fF"]) >= float(r["res_o1_sine_fF"])


@needs_ngspice
def test_noise_matches_hand_calculation():
    r = na.run_noise()
    hand = na.analytic_o1(r["f"], 1e-12, na.CS_NOMINAL, na.EN_NOMINAL, na.IN_NOMINAL)
    assert np.max(np.abs(hand / r["o1"] - 1)) < 0.01
    # Rf alone at low frequency: sqrt(4 k T Rf)
    rf_low = r["o1_parts"]["Rf"][0]
    assert rf_low == pytest.approx(math.sqrt(4 * na.K_B * na.T_NOISE * na.RF), rel=0.01)
    # en alone at low frequency, where the noise gain is 1
    assert r["o1_parts"]["en"][0] == pytest.approx(na.EN_NOMINAL, rel=0.08)


@needs_ngspice
def test_rerun_noise():
    row = [r for r in load_noise() if r["sweep"] == "cs" and float(r["cs_pF"]) == 50][0]
    c = na.case(1e-12, na.CS_NOMINAL, na.EN_NOMINAL, na.IN_NOMINAL, na.filter_enbw())
    assert c["noise_o1_nV"] == pytest.approx(float(row["noise_o1_nV"]), rel=0.001)
    assert c["res_o2_square_fF"] == pytest.approx(float(row["res_o2_square_fF"]), rel=0.001)


def load_ci():
    with open(ELECTRONICS / "results_charge_injection.csv", newline="") as f:
        return list(csv.DictReader(f))


def ci_rows(test):
    return [r for r in load_ci() if r["test"] == test]


def test_charge_injection_results_layout():
    rows = load_ci()
    assert list(rows[0].keys()) == ci.FIELDS
    assert [float(r["q3_pC"]) for r in ci_rows("mismatch")] == pytest.approx(ci.MISMATCH_Q3)
    assert [float(r["cx_pF"]) for r in ci_rows("cx")] == pytest.approx([c * 1e12 for c in ci.CX_SWEEP])
    assert [float(r["cs_pF"]) for r in ci_rows("stray")] == pytest.approx([c * 1e12 for c in ci.CS_SWEEP])
    for r in rows:
        offset = float(r["vo_V"]) - float(r["vo_base_V"])
        assert offset * 1e3 == pytest.approx(float(r["offset_mV"]), rel=1e-3, abs=1e-3)


def test_charge_injection_detector_switches_cancel():
    s3 = float(ci_rows("single_s3")[0]["offset_fF"])
    s4 = float(ci_rows("single_s4")[0]["offset_fF"])
    # each detector switch alone gives a large offset, of opposite sign
    assert s3 > 50 and s4 < -50
    assert s3 == pytest.approx(-s4, rel=0.02)
    # the source side switches hardly matter
    for name in ("single_s1", "single_s2"):
        assert abs(float(ci_rows(name)[0]["offset_fF"])) < 1
    # matched detector switches cancel to below 1 fF
    for r in ci_rows("matched") + ci_rows("matched_all"):
        assert abs(float(r["offset_fF"])) < 1


def test_charge_injection_mismatch_is_linear():
    rows = ci_rows("mismatch")
    dq = np.array([float(r["q3_pC"]) - float(r["q4_pC"]) for r in rows])
    off = np.array([float(r["offset_fF"]) for r in rows])
    slope, icpt = np.polyfit(dq, off, 1)
    assert np.max(np.abs(off - (slope * dq + icpt))) < 0.5
    assert slope == pytest.approx(float(ci_rows("single_s3")[0]["offset_fF"]), rel=0.05)


def test_charge_injection_offset_against_cx_and_calibration():
    rows = ci_rows("cx")
    off = [float(r["offset_mV"]) for r in rows]
    small = [o for r, o in zip(rows, off) if float(r["cx_pF"]) <= 1]
    assert max(small) / min(small) < 1.05
    err = ci.two_point_error(rows)
    assert err["vo_V"] < 0.5 and err["vo_base_V"] < 0.5


@needs_ngspice
def test_rerun_charge_injection():
    row = [r for r in ci_rows("mismatch") if float(r["q3_pC"]) == ci.Q3_MIS][0]
    means = ci.simulate(ci.CX_NOM, ci.CS_NOM, (0, 0, ci.Q3_MIS, ci.Q4_REF))
    base = ci.simulate(ci.CX_NOM, ci.CS_NOM)[2]
    assert means[2] == pytest.approx(float(row["vo_V"]), rel=1e-4)
    assert (means[2] - base) * 1e3 == pytest.approx(float(row["offset_mV"]), rel=0.01)
