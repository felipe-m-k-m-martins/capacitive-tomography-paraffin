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

import pytest

ROOT = Path(__file__).resolve().parents[1]
ELECTRONICS = ROOT / "electronics"
sys.path.insert(0, str(ELECTRONICS))

import run_simulations as sims  # noqa: E402
import run_pga as pga  # noqa: E402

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
    for name in ("ac_based_chain.cir", "charge_discharge.cir", "ac_chain_pga.cir"):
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
