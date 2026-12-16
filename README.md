# Capacitive Tomography for Paraffin Gelation Monitoring

![CAD model of the 12-electrode ECT sensor](images/sensor-cad.png)

Undergraduate research at the Research Center for Rheology and Non-Newtonian Fluids (CERNN), UTFPR, in partnership with Petrobras (June 2025 to July 2026). The goal is a non-intrusive way to follow paraffin gelation inside oil pipelines with electrical capacitance tomography (ECT).

## What I worked on

- **Sensor design in SolidWorks.** 12 electrodes evenly spaced around the pipe, 100 mm long, with dielectric insulation, radial and axial grounding and one BNC connector per electrode. The STEP export is in [`cad/`](cad/).
- **Electromagnetic analysis in Ansys Maxwell.** The SolidWorks model was imported to check the field between electrode pairs, the effect of the grounding and the insulation thickness.
- **Switching and acquisition hardware.** Analog switches select the transmitter and receiver pair; the displacement current is converted to a voltage, rectified with a precision op amp rectifier, filtered and digitized.
- **Image reconstruction in MATLAB.** I adapted the scripts of the open-source ECTsim toolbox to the geometry of this sensor and used them to test the Landweber iterative reconstruction on simulated capacitance data.

What was done in practice: the switching and acquisition electronics were built and bench-tested, and the Landweber image reconstruction was tested in simulation. The sensor itself was designed in CAD and analyzed in Ansys Maxwell but not built, and tests with paraffin under pipeline conditions were not part of this work.

The research period ended in July 2026. The ngspice simulations of the acquisition front ends (November 2026) and every section marked December 2026 were added after it, as a follow-up study. They are simulations and software only: none of them was measured, built or tested on hardware, and the results of the research period are unchanged.

## Contents

- Research period: [sensor model](#sensor-model), [electromagnetic model](#electromagnetic-model-ansys-maxwell) and [reconstruction tests in ECTsim](#reconstruction-tests-simulation)
- Follow-up study, front end simulations: [acquisition electronics](#acquisition-electronics-simulation), [programmable gain](#ac-based-chain-with-programmable-gain-december-2026), [synchronous demodulation](#ac-based-chain-with-synchronous-demodulation-december-2026), [noise](#noise-of-the-transimpedance-stage-december-2026), [switch charge injection](#switch-charge-injection-in-the-chargedischarge-circuit-december-2026) and [frame rate](#frame-rate-and-time-budget-december-2026)
- Follow-up study, Python pipeline: [overview and run order](#python-pipeline), [finite element model](#finite-element-model-of-the-sensor-december-2026), [full pipe](#full-pipe-and-normalized-capacitance-december-2026), [sensitivity maps](#sensitivity-maps-december-2026), [LBP and Landweber](#lbp-and-landweber-reconstruction-in-python-december-2026), [relaxation factor](#landweber-relaxation-factor-december-2026), [Tikhonov](#tikhonov-regularization-and-l-curve-december-2026), [error against SNR](#image-error-against-snr-december-2026) and [wall deposit and gas bubble](#wall-deposit-and-gas-bubble-december-2026)
- Follow-up study, tests: [front end tests](#automated-tests-december-2026) and [analysis tests](#tests-of-the-analysis-scripts-december-2026)
- [Timeline](#timeline), [publication](#publication) and [repository contents](#repository-contents)

## Sensor model

The sensor was modeled in SolidWorks: a pipe section with dielectric insulation, 12 electrodes evenly spaced around it, shields for radial and axial grounding, an outer shield and one BNC connector per electrode.

![Exploded view of the sensor assembly](images/sensor-exploded.gif)

| Top view | Exploded view: electrodes, shields and connectors |
|---|---|
| ![Top view of the sensor](images/sensor-cad-top.png) | ![Exploded view of the sensor](images/sensor-exploded.png) |

## Electromagnetic model (Ansys Maxwell)

The SolidWorks assembly was imported into Ansys Maxwell to look at the field between electrode pairs, the effect of the grounding and the insulation thickness.

| Side view | Top view |
|---|---|
| ![Maxwell model of the sensor](images/maxwell-model.png) | ![Maxwell model, top view](images/maxwell-top.png) |

## Reconstruction tests (simulation)

[`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m) builds the 12-electrode sensor in ECTsim, places three small test objects inside the field of view, solves the forward problem, adds 40 dB of noise to the simulated measurements and reconstructs the image with LBP, pseudoinverse, Landweber (1000 iterations) and a semi-linear Levenberg-Marquardt method on a 64 x 64 grid.

| Model of the sensor and test objects | Simulated capacitance for each electrode pair |
|---|---|
| ![ECTsim model](images/ectsim-sensor-model.png) | ![Simulated capacitance](images/simulated-capacitance.png) |

Reference permittivity map and three of the reconstructions from the same simulated measurements:

![Reference distribution and reconstructions](images/reconstruction-comparison.png)

Normalized permittivity error over the iterations. The Levenberg-Marquardt error goes down to about 0.75; with the relaxation factor used in the script the Landweber error stays at 1, so that setting still needs tuning.

![Normalized permittivity error per iteration](images/reconstruction-error.png)

To run it, place the file next to the `fwdp/`, `invp/` and `visualization/` folders of [ECTsim](https://ectsim.ire.pw.edu.pl/).

## Acquisition electronics (simulation)

These simulations were done in November 2026, after the research period, as a follow-up study. The SEI-SICITE presentation shows the two usual ECT front ends: a charge/discharge circuit and an AC-based chain (transimpedance stage, gain stage, precision full-wave rectifier and low-pass filter). Both topologies come from the ECT literature (Huang et al., 1992; Yang and York, 1999). [`electronics/`](electronics/) has ngspice netlists of both, with component values sized for this sensor: in the ECTsim model the electrode-pair capacitance goes from about 20 fF (opposite electrodes, empty pipe) to about 6 pF (adjacent electrodes).

| Circuit | Main values |
|---|---|
| AC-based | 8 V, 500 kHz excitation; transimpedance stage Cf = 10 pF, Rf = 1 MΩ; gain stage x2; precision full-wave rectifier; Sallen-Key Butterworth low-pass at about 5 kHz |
| Charge/discharge | Vc = 10 V, 250 kHz non-overlapping clocks; charge and discharge detectors with Rf = 150 kΩ and Cf = 1 nF; difference amplifier, output 2·f·Vc·Rf·Cx |

The op amp model has 10 MHz gain-bandwidth and 40 V/µs slew rate. `python electronics/run_simulations.py` runs all cases and writes [`results.csv`](electronics/results.csv) and the figures below.

![AC-based chain waveforms for Cx = 1 pF](images/ac-chain-waveforms.png)

![Comparison of the two front ends](images/front-end-comparison.png)

What the simulations show:

- **Charge/discharge:** 0.75 V/pF over the whole range, linear within 0.02%, and the output changes by less than 0.5% with up to 200 pF of stray capacitance on each electrode.
- **AC-based:** 0.89 V/pF at 1 pF, but with a fixed gain the precision rectifier loses small signals at 500 kHz: the gain falls by 25% at 0.2 pF and the 20 fF pairs are not resolved. It needs more gain before the rectifier for the opposite pairs (programmable gain) or synchronous demodulation. A large stray capacitance on the detector electrode also lowers the output (32% with 200 pF) because of the finite op amp bandwidth.
- **Diodes:** the presentation drawing uses 1N4007 diodes in the rectifier. Their reverse recovery (a few µs) is longer than the 2 µs period at 500 kHz, and the rectifier does not work with them. A fast diode such as the 1N4148 is needed.

Noise, switch charge injection and temperature drift are not modeled, so these results compare the topologies and size the components; they do not predict the final resolution.

## Python pipeline

Added in December 2026, after the research period, as a summary of the follow-up study. Simulation only: the sensor was not built, so every number in the follow-up sections comes from simulated data, not from measurements. The follow-up study replaces the MATLAB and ECTsim chain with Python scripts that go from the geometry of the sensor to the images, plus ngspice studies of the acquisition front ends. The geometry, materials and test objects are always the ones of [`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m): 12 electrodes of 26 degrees, 23.5 mm outer radius, 2 mm thick, 100 mm high, PVC wall and the three PVC test objects.

How the scripts depend on each other (all results in [`analysis/results/`](analysis/results/) and [`electronics/`](electronics/), all figures in [`images/`](images/)):

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Empty pipe capacitance | [`analysis/fem_sensor.py`](analysis/fem_sensor.py) | geometry only | `fem_empty_pipe.csv` |
| 2. Full pipe and test objects | [`analysis/fem_full_pipe.py`](analysis/fem_full_pipe.py) | geometry only | `fem_full_pipe.csv`, `fem_normalized_capacitance.csv` |
| 3. Sensitivity maps | [`analysis/sensitivity.py`](analysis/sensitivity.py) | `fem_normalized_capacitance.csv` | `sensitivity_64.npz` |
| 4. Reconstruction | [`analysis/reconstruct.py`](analysis/reconstruct.py) | `sensitivity_64.npz` | `reconstruction.csv` |
| 5. Studies of the reconstruction | [`landweber_relaxation.py`](analysis/landweber_relaxation.py), [`tikhonov.py`](analysis/tikhonov.py), [`noise_study.py`](analysis/noise_study.py), [`wall_deposit.py`](analysis/wall_deposit.py) | `sensitivity_64.npz` | one CSV file each |
| 6. Front ends | [`electronics/run_simulations.py`](electronics/run_simulations.py), then [`run_pga.py`](electronics/run_pga.py), [`run_sync_demod.py`](electronics/run_sync_demod.py), [`noise_analysis.py`](electronics/noise_analysis.py), [`run_charge_injection.py`](electronics/run_charge_injection.py) | ngspice netlists; `run_sync_demod.py` also reads `results.csv` and `results_pga.csv` | `results*.csv` in `electronics/` |
| 7. Frame rate | [`analysis/frame_rate.py`](analysis/frame_rate.py) | ngspice netlists, `results_pga.csv` | `frame_rate.csv` |

Steps 1 to 5 need only Python; steps 6 and 7 also need ngspice. Running everything in this order from a clean clone rebuilds every result file and figure of the follow-up study:

```
pip install numpy scipy matplotlib scikit-fem triangle pytest
python analysis/fem_sensor.py
python analysis/fem_full_pipe.py
python analysis/sensitivity.py
python analysis/reconstruct.py
python analysis/landweber_relaxation.py
python analysis/tikhonov.py
python analysis/noise_study.py
python analysis/wall_deposit.py          # steps 1 to 5: about 2 min
python electronics/run_simulations.py
python electronics/run_pga.py
python electronics/run_sync_demod.py
python electronics/noise_analysis.py
python electronics/run_charge_injection.py
python analysis/frame_rate.py            # steps 6 and 7: about 6 min, needs ngspice
pytest tests                             # front end and analysis tests
```

In a full rerun in December 2026 (Python 3.13, ngspice 42) every CSV file and figure came out identical to the files stored in the repository.

Summary of the follow-up study (each line links to its section, where the method and the limits are described):

| Study | Main result (simulation only) |
|---|---|
| [Finite element model](#finite-element-model-of-the-sensor-december-2026) | empty pipe from 19.6 fF (opposite pairs) to 5.76 pF (adjacent pairs), the same range as the ECTsim model |
| [Full pipe](#full-pipe-and-normalized-capacitance-december-2026) | full to empty ratio of 3.97 for the opposite pairs and 1.06 for the adjacent pairs; the test objects give a normalized capacitance between -0.013 and 0.080 |
| [Sensitivity maps](#sensitivity-maps-december-2026) | the linear prediction of the test objects follows the FEM values with a correlation of 0.9999 but is about 2.4 times larger |
| [LBP and Landweber](#lbp-and-landweber-reconstruction-in-python-december-2026) | Landweber separates the three objects (image error 0.82, correlation 0.75); LBP finds only the 4 mm object (0.96) |
| [Relaxation factor](#landweber-relaxation-factor-december-2026) | α = 1.9 / \|\|S\|\|² needs 960 iterations instead of 1824 to reach an error of 0.80; a flat error of 1, as in the ECTsim run, agrees with a step far too small |
| [Tikhonov](#tikhonov-regularization-and-l-curve-december-2026) | best error of about 0.88 with the FEM data; the L-curve corner lands close to the best μ |
| [Error against SNR](#image-error-against-snr-december-2026) | with the FEM data, from 40 dB up the noise hardly matters; without regularization the image breaks down below about 40 dB |
| [Wall deposit and gas bubble](#wall-deposit-and-gas-bubble-december-2026) | the thickness from the Landweber profile reads 0.7 to 1.0 mm low from 5 to 10 mm; the bubble size from Landweber images is 5 to 8 mm too large |
| [Programmable gain](#ac-based-chain-with-programmable-gain-december-2026) | capacitance within 0.2% from 20 fF to 6 pF, against up to 54% with the fixed gain |
| [Synchronous demodulation](#ac-based-chain-with-synchronous-demodulation-december-2026) | no dead zone down to 20 fF; sensitive to the stray capacitance (output at 60% with 200 pF and the delayed reference) |
| [Noise](#noise-of-the-transimpedance-stage-december-2026) | 0.0043 fF rms with en = 5 nV/√Hz and 50 pF of stray capacitance, set by the op amp voltage noise |
| [Switch charge injection](#switch-charge-injection-in-the-chargedischarge-circuit-december-2026) | under 1 fF with matched detector switches, 11 fF with a 10% mismatch, removed by the empty and full pipe calibration |
| [Frame rate](#frame-rate-and-time-budget-december-2026) | 8.7 frames per second for the charge/discharge circuit with one front end, 30 for the AC chains with the 5 kHz filter |
| [Tests](#tests-of-the-analysis-scripts-december-2026) | the scripts and stored results are checked on every push in GitHub Actions |

## Automated tests (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. This is a software check of the simulations only; it is not a hardware test. [`tests/test_electronics.py`](tests/test_electronics.py) checks that [`results.csv`](electronics/results.csv) has every case and the expected behavior (charge/discharge gain of 0.75 V/pF within 1%, linear within 0.1% and almost insensitive to stray capacitance; AC-based output growing with Cx) and reruns a few cases of each netlist with ngspice to confirm they still give the values in the file. The GitHub Actions workflow in [`.github/workflows/tests.yml`](.github/workflows/tests.yml) installs ngspice and runs the tests on every push.

```
pip install numpy matplotlib pytest
pytest tests              # quick mode, a few cases per netlist (about 15 s)
ECT_FULL=1 pytest tests   # reruns every case of results.csv (about 1 min)
```

## Finite element model of the sensor (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these values were not measured. [`analysis/fem_sensor.py`](analysis/fem_sensor.py) is a 2D finite element model of the sensor cross-section in Python (scikit-fem with quadratic elements, mesh made with Triangle). The geometry and materials are the ones of [`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m): 12 electrodes of 26 degrees, 2 mm thick, with 23.5 mm outer radius; PVC (relative permittivity 4) between 19 mm and 23.5 mm; air in the field of view (r < 19 mm) for the empty pipe; grounded screen outside 23.5 mm. Each electrode is driven at 1 V in turn with all the others at 0 V, the charge on each electrode comes from the reactions of the stiffness matrix, and the capacitance per unit length is multiplied by the 100 mm electrode height. The full 12 x 12 matrix is written to [`analysis/results/fem_empty_pipe.csv`](analysis/results/fem_empty_pipe.csv).

![FEM potential and mutual capacitance for the empty pipe](images/fem-empty-pipe.png)

Mutual capacitance of the empty pipe, mean over the 12 pairs of each separation:

| Electrode separation | FEM (this model) | ECTsim (same sensor) |
|---|---|---|
| 1 (adjacent) | 5.76 pF | about 6 pF |
| 2 | 102 fF | |
| 3 | 42 fF | |
| 4 | 27 fF | |
| 5 | 21 fF | |
| 6 (opposite) | 19.6 fF | about 20 fF |

The FEM matrix covers the same range as the ECTsim model, from about 20 fF for opposite electrodes to about 6 pF for adjacent ones. The matrix is symmetric to machine precision. With `--refine` the script repeats the solution on meshes of about 6,000, 16,000 and 52,000 triangles: the separations 2 to 6 change by less than 0.1%, and the adjacent pair by 0.4%, because of the field singularity at the electrode corners where the electrode meets the screen. Like the ECTsim model, this is a 2D model, so the end effects of the 100 mm electrodes are not included.

```
pip install numpy scipy matplotlib scikit-fem triangle
python analysis/fem_sensor.py            # matrix, CSV and figure (about 10 s)
python analysis/fem_sensor.py --refine   # adds the mesh convergence check
```

## Full pipe and normalized capacitance (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these values were not measured. [`analysis/fem_full_pipe.py`](analysis/fem_full_pipe.py) uses the same geometry, materials and solver as the empty pipe model above and adds the two other fillings of [`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m): the full pipe of `modelMax` (field of view filled with PVC, relative permittivity 4) and the three PVC test objects of `modelObj` in air (diameters 2, 3 and 4 mm at (0, 6), (0, -9) and (15, 0) mm). The three cases are solved on one mesh with the object boundaries built in, so they differ only in the permittivity. For each of the 66 independent pairs the normalized capacitance is (C - C_empty) / (C_full - C_empty), which is 0 for the empty pipe and 1 for the full pipe. The script writes the full pipe matrix to [`analysis/results/fem_full_pipe.csv`](analysis/results/fem_full_pipe.csv) and the empty, full, test object and normalized values of every pair to [`analysis/results/fem_normalized_capacitance.csv`](analysis/results/fem_normalized_capacitance.csv).

![FEM potential for the full pipe, empty and full capacitance and normalized capacitance with the test objects](images/fem-full-pipe.png)

Mutual capacitance, mean over the 12 pairs of each separation:

| Electrode separation | Empty pipe | Full pipe | Full / empty |
|---|---|---|---|
| 1 (adjacent) | 5.76 pF | 6.12 pF | 1.06 |
| 2 | 102 fF | 350 fF | 3.44 |
| 3 | 42 fF | 161 fF | 3.85 |
| 4 | 27 fF | 105 fF | 3.93 |
| 5 | 21 fF | 84 fF | 3.96 |
| 6 (opposite) | 19.6 fF | 77.8 fF | 3.97 |

What the model shows:

- The pairs that look across the pipe change almost in proportion to the filling (close to the permittivity ratio of 4), while the adjacent pairs change by only 6%, because most of their field stays in the PVC wall and in the gap between the electrodes. The adjacent pairs have the largest capacitance but the smallest change, so the measurement range that matters for imaging is the difference between the two cases, from about 58 fF (opposite) to about 360 fF (adjacent).
- The three test objects fill about 2% of the field of view, and the normalized capacitance stays between -0.013 and 0.080. The largest values are on the pairs next to the 4 mm object at (15, 0) mm (pair 1-2: 0.080) and on the pairs around the other two objects. Some pairs give small negative values: an object close to an electrode can pull field lines away from a pair that does not cross it, which is the negative region of the sensitivity maps.
- On a finer mesh (about 42,000 triangles instead of 18,000) the normalized capacitance changes by less than 1e-4, so these small values are not mesh noise.

```
python analysis/fem_full_pipe.py   # full pipe, test objects, CSV files and figure (about 15 s)
```

## Sensitivity maps (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these maps were not measured. [`analysis/sensitivity.py`](analysis/sensitivity.py) computes the sensitivity map of each of the 66 pairs from the empty pipe fields of the finite element model above (same geometry, materials and solver). For electrodes i and j, the first order change of the mutual capacitance when the permittivity of a small area changes is proportional to the product of the two fields, -grad(phi_i) . grad(phi_j), where phi_i is the potential with electrode i at 1 V and everything else at 0 V. The product is integrated over a 64 x 64 grid on the square around the field of view (pixel 0.59 mm, 3228 pixels inside r = 19 mm), the same image size as the ECTsim reconstructions. The script writes three matrices to `analysis/results/sensitivity_64.npz` for the reconstruction step: the raw sensitivity in farad per pixel for a permittivity step of 3 (air to PVC), the same divided by C_full - C_empty of each pair (so that the normalized capacitance is approximately S_norm g, with g the normalized permittivity of each pixel), and the usual row normalized version where every row sums to 1.

![Sensitivity maps of four pairs and linear prediction for the test objects](images/sensitivity-maps.png)

What the maps show:

- The adjacent pair 1-2 is sensitive only in a small region next to the gap between the two electrodes; its normalized sensitivity per pixel peaks about ten times higher than that of the opposite pair. The opposite pair 1-7 has a band of positive sensitivity across the pipe, widest near the two electrodes and narrowest in the centre, with negative regions near the other electrodes.
- Part of every map is negative: about 21% of the absolute sensitivity for the adjacent pairs and about 32% for the opposite pairs. A higher permittivity in those regions pulls field lines away from the receiver and lowers the capacitance, which is the origin of the small negative normalized values of the test objects.
- The sum of S_norm over the whole field of view is the linear estimate of the full pipe, whose exact value is 1. It is 1.01 for the opposite pairs, 1.04 for separation 3 and 1.60 for the adjacent pairs: filling the pipe changes the field of the adjacent pairs much more than the linear model assumes.
- For the three test objects, the linear prediction S_norm g follows the finite element normalized capacitance of all 66 pairs with a correlation of 0.9999, but it is about 2.4 times larger (least squares slope 0.42). This is the expected behaviour of a small dielectric cylinder in a nearly uniform field: the field inside it drops by the factor 2 eps_air / (eps_air + eps_PVC) = 0.4, which the first order model ignores. With these maps, linear reconstruction gives the shape and position of objects well, but it underestimates their permittivity.
- On a mesh three times finer the totals and the test object prediction change by less than 0.5%. Single pixels next to the electrodes change by up to 7%, because the field is singular at the electrode corners.

```
python analysis/sensitivity.py   # sensitivity matrices and figure (about 10 s, needs results/fem_normalized_capacitance.csv)
```

## LBP and Landweber reconstruction in Python (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these images come from simulated data. [`analysis/reconstruct.py`](analysis/reconstruct.py) reconstructs the three test objects of [`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m) in numpy, with the normalized sensitivity matrix of the section above (64 x 64 grid, 3228 pixels) and two reconstruction methods:

- linear back projection (LBP): g = S^T λ / S^T 1, pixel by pixel;
- projected Landweber: g = P(g + α S^T (λ - S g)), started from the LBP image, with P the projection on [0, 1] and α = 1 / ||S||², where ||S|| is the largest singular value of S; 1000 iterations, the number used in the ECTsim script.

Two sets of measurements are used: the finite element normalized capacitance of the test objects ("FEM data", from `fem_full_pipe.py`) and the values that the linear model itself gives for the reference image, S g_ref ("linear data"), which separates the error of the method from the error of the linear model. Each set is also run with 40 dB of white Gaussian noise added to λ (the SNR of the ECTsim script; in this script the noise standard deviation is the rms value of λ divided by 100, the same for every pair). The image error is ||g - g_ref|| / ||g_ref||, the normalized permittivity error plotted by ECTsim. The results are written to [`analysis/results/reconstruction.csv`](analysis/results/reconstruction.csv).

![Reference image and LBP and Landweber reconstructions of the three test objects, with the image error over the iterations](images/python-reconstruction.png)

| Data | Method | Image error | Correlation with the reference | Peak in the 2, 3 and 4 mm objects |
|---|---|---|---|---|
| FEM data | LBP | 0.96 | 0.31 | 0.01, 0.01, 0.08 |
| FEM data | Landweber | 0.82 | 0.75 | 0.04, 0.09, 0.33 |
| Linear data | LBP | 0.94 | 0.31 | 0.02, 0.03, 0.20 |
| Linear data | Landweber | 0.67 | 0.75 | 0.09, 0.21, 0.78 |

What the reconstruction shows:

- LBP only finds the largest object, the 4 mm one at (15, 0) mm, as a wide blur towards the wall; the two smaller objects are not visible. Its values are also far below 1, as expected from a back projection without iteration.
- Landweber separates the three objects at the right positions, with a correlation of 0.75 with the reference image. The 4 mm object is the clearest; the 2 and 3 mm objects in the centre of the pipe, where every pair has the lowest sensitivity, come out as weak and elongated spots.
- With the FEM data the Landweber peaks are about 2.4 times lower than with the linear data, which is the factor found for the sensitivity maps: a small PVC object changes the capacitance less than the first order model predicts, so the linear reconstruction underestimates its permittivity.
- The error is still going down after 1000 iterations (0.82 and 0.67), so with α = 1 / ||S||² the iteration converges slowly; the relaxation factor is not tuned here.
- At 40 dB the noise changes the image error by less than 0.01, so for these three objects the error comes from the method and the linear model, not from the noise.

```
python analysis/reconstruct.py   # LBP and Landweber images, CSV and figure (about 2 s, needs results/sensitivity_64.npz)
```

## Landweber relaxation factor (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these results come from simulated data. [`analysis/landweber_relaxation.py`](analysis/landweber_relaxation.py) uses the normalized sensitivity matrix S and the finite element data of the three test objects of the section above to study the relaxation factor α of the Landweber iteration g = g + α S^T (λ - S g). Each singular component of the error is multiplied by (1 - α σ_i²) at every iteration, with σ_i the singular values of S, so the iteration is stable only for 0 < α < 2 / ||S||², and a component with a small σ_i needs about 1 / (α σ_i²) iterations. The relaxation factor is written as α = m / ||S||², with m from 0.5 to 3. The results are written to [`analysis/results/landweber_relaxation.csv`](analysis/results/landweber_relaxation.csv).

![Image error over the iterations for several relaxation factors, singular values of S and error after 1000 iterations against the relaxation factor](images/landweber-relaxation.png)

Image error of the FEM data, started from the LBP image:

| m (α = m / \|\|S\|\|²) | Projection on [0, 1] | 100 iterations | 1000 iterations | 20000 iterations | Iterations to reach 0.80 |
|---|---|---|---|---|---|
| 0.5 | yes | 0.917 | 0.850 | 0.737 | 3649 |
| 1 | yes | 0.900 | 0.824 | 0.716 | 1824 |
| 1.5 | yes | 0.889 | 0.808 | 0.704 | 1216 |
| 1.9 | yes | 0.882 | 0.798 | 0.697 | 960 |
| 2.1 | yes | 0.879 | 0.795 | 0.694 | 868 |
| 3 | yes | 0.925 | 0.933 | 0.973 | not reached |
| 1 | no | 0.916 | 0.893 | 0.879 | not reached |
| 2.1 | no | 26.7 | diverges | diverges | not reached |

What the study shows:

- ||S|| = σ_1 = 0.263 and the smallest singular value is 1.6e-4, a ratio of about 1650. With α = 1 / ||S||², 100 iterations reduce 31 of the 66 singular components by 90%, 1000 iterations 42 and 20000 iterations 55; the last 11 components would need millions of iterations. This is why the error was still going down after 1000 iterations in the section above.
- Raising m from 1 to 1.9 halves the number of iterations for the same error (960 instead of 1824 to reach 0.80). Above 2 the plain iteration diverges. The projection on [0, 1] keeps the image bounded, so m = 2.1 still behaves like m = 1.9, but at m = 3 the image oscillates between the bounds and the error goes up again.
- The projection matters more than the relaxation factor: without it every stable m stops at an error of about 0.88, because the image takes negative values and values above 1 to fit the data; with it the error keeps going down to about 0.70 after 20000 iterations.

Why the ECTsim run stayed at an error of 1: ECTsim plots ||g_k - g_ref||² / ||g_0 - g_ref||², the error relative to the starting image, so a value of exactly 1 over all the 1000 iterations means that the image practically did not move from its starting point. The script reproduces that error from g_0 = 0 for a sweep of α ||S||² over many decades. A relaxation factor that is too large does not give a flat 1: above α ||S||² = 2 the error grows without limit. The error stays within 0.001 of 1 after 1000 iterations only when α ||S||² is below about 2e-5, that is when the step is far too small. The ECTsim script calls `Landweber(modelInvp, 1000, 1e+4)` with a fixed α = 1e4, and whether that is too small or too large depends on the units of the sensitivity matrix inside the toolbox. With the sensitivity of this model in farad per pixel (||S|| = 8.8e-14 F), α = 1e4 gives α ||S||² = 8e-23, which leaves the image unchanged; with the normalized or the row normalized matrices of this model it would give 689 or 347, and the iteration would diverge instead. A flat curve at 1 therefore points to the first case: the fixed α was far below 1 / ||S||² of the matrix that the toolbox iterates with. The ECTsim run itself was not repeated here, so this is the explanation that agrees with the curve, not a check of the toolbox code. The fix is to set α from the matrix, for example α = 1.9 / ||S||², as done in this script.

```
python analysis/landweber_relaxation.py   # relaxation study, CSV and figure (about 30 s, needs results/sensitivity_64.npz)
```

## Tikhonov regularization and L-curve (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so these results come from simulated data. [`analysis/tikhonov.py`](analysis/tikhonov.py) reconstructs the three test objects with Tikhonov regularization, using the normalized sensitivity matrix S and the data of the two sections above. The image is the minimizer of ||S g - λ||² + μ ||g||², that is g = (S^T S + μ I)^-1 S^T λ. With the singular value decomposition of S this is a pseudoinverse whose components are multiplied by σ_i² / (σ_i² + μ), so the whole sweep of μ (from 1e-10 to 10 times ||S||² = 0.0689) comes from one decomposition. For each μ the script computes the residual norm ||S g - λ||, the solution norm ||g|| and the image error. The L-curve is log ||g|| against log ||S g - λ||, and its corner, the point of largest curvature, is the usual choice of μ when the true image is not known. For the noisy data the script also gives the μ of the discrepancy principle (the largest μ whose residual is still below the norm of the added noise). Five data sets are used: FEM and linear data without noise, the same with 40 dB of noise (same noise model and seed as the reconstruction section) and the FEM data with 20 dB. The results are written to [`analysis/results/tikhonov.csv`](analysis/results/tikhonov.csv).

![L-curves, image error against the regularization parameter and Tikhonov image of the test objects at the L-curve corner](images/tikhonov-lcurve.png)

| Data | μ / \|\|S\|\|² at the L-curve corner | Error at the corner | Best μ / \|\|S\|\|² | Best error | Discrepancy principle μ / \|\|S\|\|² (error) |
|---|---|---|---|---|---|
| FEM data | no corner | | 4.5e-6 | 0.877 | |
| Linear data | no corner | | 1e-10 | 0.790 | |
| FEM data, 40 dB | 2.0e-6 | 0.881 | 1.0e-5 | 0.879 | 1.3e-4 (0.884) |
| Linear data, 40 dB | 1.8e-6 | 0.822 | 4.5e-5 | 0.813 | 1.8e-4 (0.816) |
| FEM data, 20 dB | 1.6e-4 | 0.893 | 2.0e-4 | 0.893 | 5.6e-3 (0.917) |

What the study shows:

- With 66 measurements and 3228 pixels the problem is underdetermined, so even without regularization the pseudoinverse gives the smallest image that fits the data. Without noise its norm stays small (about 2 for the FEM data) and the L-curve is flat with no corner: there is nothing to regularize. At 40 dB the norm hardly grows (2.06), and at 20 dB it reaches 18 and the image error goes up to 2.6, so regularization only becomes necessary at low SNR.
- Where the L-curve has a corner, it lands close to the best μ for these objects: the error at the corner is within 0.01 of the smallest error at 40 dB and equal to it at 20 dB. The discrepancy principle picks a larger μ and a smoother image, with an error higher than the best by 0.003 to 0.024.
- At its best, Tikhonov gives an error of about 0.88 with the FEM data, about the same as Landweber without the projection (0.88 in the relaxation study) and above the projected Landweber (0.82 after 1000 iterations, 0.70 after 20000). Both are linear filters of the same singular components, so they reach the same limit. Clipping the Tikhonov image to [0, 1] after the solution improves the FEM data error by only 0.005, while the projection applied at every Landweber iteration changes which image fits the data. At the corner with 40 dB, the image shows the 4 mm object clearly (peak 0.22) and the two small ones only as weak spots (0.04 and 0.08), with a correlation of 0.55 with the reference against 0.75 for the projected Landweber.
- So for these three small objects the limit is again the linear model and the missing constraint on the permittivity range, not the choice of μ. Tikhonov is still useful for its speed: one solution instead of hundreds of iterations, with μ chosen from the data by the L-curve.

```
python analysis/tikhonov.py   # Tikhonov sweep, L-curves, CSV and figure (about 2 s, needs results/sensitivity_64.npz)
```

## Image error against SNR (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built, so the noise here is added to simulated data and is not a measured noise. [`analysis/noise_study.py`](analysis/noise_study.py) adds white Gaussian noise to the normalized capacitance of the three test objects at SNR values from 20 dB to 60 dB in steps of 5 dB, with 20 independent noise realizations at each level (fixed seed), and reconstructs every realization with four methods: LBP, projected Landweber (1000 iterations, α = 1 / ||S||², as in the reconstruction section), Tikhonov with μ at the L-curve corner of each realization, and the unregularized pseudoinverse (Tikhonov with μ / ||S||² = 1e-10) as a reference for what happens with no regularization at all. The noise model is the one of the sections above: the standard deviation is the rms value of λ divided by 10^(SNR / 20), the same for every pair. The FEM data and the linear data S g_ref are both used. The results are written to [`analysis/results/noise_study.csv`](analysis/results/noise_study.csv).

![Mean image error and correlation against the SNR for the four methods, and Landweber images of the FEM data at 20, 30, 40 and 60 dB](images/noise-study.png)

Mean image error of the FEM data over the 20 realizations (standard deviation in brackets):

| Method | No noise | 20 dB | 30 dB | 40 dB | 50 dB | 60 dB | Lowest SNR within 0.05 of the noise free error |
|---|---|---|---|---|---|---|---|
| LBP | 0.959 | 0.959 (0.000) | 0.959 (0.000) | 0.959 (0.000) | 0.959 (0.000) | 0.959 (0.000) | 20 dB |
| Projected Landweber | 0.824 | 0.825 (0.008) | 0.824 (0.003) | 0.824 (0.001) | 0.824 (0.000) | 0.824 (0.000) | 20 dB |
| Tikhonov, L-curve corner | 0.880 | 0.896 (0.008) | 0.885 (0.007) | 0.879 (0.003) | 0.879 (0.004) | 0.880 (0.003) | 20 dB |
| Pseudoinverse | 0.880 | 2.84 (0.71) | 1.22 (0.20) | 0.915 (0.040) | 0.884 (0.007) | 0.880 (0.003) | 40 dB |

With the linear data the same thresholds are 20 dB for LBP and Landweber, 35 dB for Tikhonov at the L-curve corner and 50 dB for the pseudoinverse.

What the study shows:

- With the FEM data, from 40 dB up the noise hardly matters for these objects: every method stays within 0.04 of its noise free error, so the error comes from the method and the linear model, as found in the sections above. The pseudoinverse of the linear data is the exception and needs 50 dB.
- Without regularization the image breaks down below about 40 dB: at 30 dB the pseudoinverse error is 1.22 and at 20 dB it is 2.8, with a correlation with the reference below 0.1. This is the amplification of the noise by the small singular values of S (ratio of about 1650 between the largest and the smallest).
- The projected Landweber with 1000 iterations hardly feels the noise, even at 20 dB (0.825 against 0.824). With α = 1 / ||S||² the components with small singular values are barely reached in 1000 iterations, and the projection on [0, 1] removes the negative values that the noise would create, so the iteration count and the projection act as the regularization. The 20 dB image in the figure shows the same three spots as the noise free one, with only faint extra spots near the wall.
- Tikhonov at the L-curve corner keeps the error within 0.02 of its noise free value with the FEM data down to 20 dB. With the linear data, which fit the linear model exactly and so leave less room for the regularization to hide the noise, it needs 35 dB.
- LBP does not change with the noise at all, because it is a single back projection of the 66 values; its error stays at 0.96.

What these SNR values mean for the electronics: the three small test objects give a normalized capacitance far below 1 (rms value of λ of 0.020), so an SNR of x dB relative to their signal is x + 34 dB below the full scale (λ = 1, full pipe). With C_full - C_empty of each pair from the full pipe section (58 fF for the opposite pairs, 358 fF for the adjacent pairs), 40 dB on these objects is a noise of 0.012 fF on the opposite pairs and 0.071 fF on the adjacent ones, and 20 dB is 0.12 fF and 0.71 fF. These are the capacitance resolutions the front end would need to reach those SNR values for objects this small; they are targets from the simulation, not measured values.

```
python analysis/noise_study.py   # error against SNR, CSV and figure (about 20 s, needs results/sensitivity_64.npz)
```

## Wall deposit and gas bubble (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: the sensor was not built and no paraffin was tested, so these results come from simulated data. [`analysis/wall_deposit.py`](analysis/wall_deposit.py) uses the geometry, PVC wall and solver of the finite element model above with two scenarios closer to the goal of the project:

- **wall deposit:** an annular layer of paraffin wax on the inner wall, from 1 mm to 10 mm thick, with gas in the core;
- **gas bubble:** a void of gas inside a pipe full of gelled wax, centred bubbles of 4, 8 and 12 mm diameter and an 8 mm bubble at (11, 0) mm.

Relative permittivities used:

| Material | Value | Source |
|---|---|---|
| Paraffin wax | 2.2 (also 1.9 and 2.5 for the 5 mm deposit) | middle and ends of the range 1.9 to 2.5 given for wax by N. Li, K. Liu, X. Yang and M. Cao, "Research on Application of Wax Deposition Detection in the Nonmetallic Pipeline Based on Electrical Capacitance Tomography", *Journal of Sensors*, 2016, article 7390470, [doi:10.1155/2016/7390470](https://doi.org/10.1155/2016/7390470) |
| Gas | 1 | air, as in [`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m) and in A. Shafquet, I. Ismail and A. Jaafar, "Thermal Effect on Void Formation of Waxy Crude Oil Using Electrical Capacitance Tomography", *Jurnal Teknologi*, 63(1), 2013, pp. 105 to 113, [doi:10.11113/jt.v63.1509](https://doi.org/10.11113/jt.v63.1509) |

Crude oil is not modelled, because I did not find a permittivity value for it with a source to cite; the core of the deposit cases is gas. All the deposits are solved on one mesh with a circle at every deposit radius, and the bubbles on a second mesh, so that each case and its two calibrations differ only in the permittivity. The capacitance of the 66 pairs is normalized with a pipe full of gas (0) and a pipe full of wax (1). The images are reconstructed with the normalized sensitivity matrix of the sensitivity section (built for the air to PVC step, so its use for gas and wax is an approximation) by LBP and by projected Landweber with 1000 iterations and α = 1.9 / ||S||², the value suggested by the relaxation study. Every case is also run with 40 dB of noise, with the noise model of the reconstruction section. The deposit thickness is estimated from the image in two ways: from the area, t = R - sqrt(R² - A / π) with A the sum of the image times the pixel area and R = 19 mm, and from the profile, the radius where the mean of the image over the angle crosses 0.5. For the bubbles, the equivalent diameter comes from the void area, the sum of 1 - g times the pixel area. The results are written to [`analysis/results/wall_deposit.csv`](analysis/results/wall_deposit.csv).

![Landweber images of wall deposits of 2, 5 and 8 mm and of an 8 mm gas bubble, thickness estimated from the image against the true thickness, and radial profiles](images/wall-deposit.png)

Deposit thickness estimated from the image, without noise (wax 2.2):

| True thickness | Mean normalized capacitance | LBP, area | Landweber, area | Landweber, profile |
|---|---|---|---|---|
| 1 mm | 0.136 | 1.10 mm | 0.67 mm | 0.58 mm |
| 2 mm | 0.240 | 2.03 mm | 1.38 mm | 1.80 mm |
| 3 mm | 0.324 | 2.88 mm | 2.11 mm | 2.62 mm |
| 4 mm | 0.398 | 3.70 mm | 2.84 mm | 3.49 mm |
| 5 mm | 0.465 | 4.52 mm | 3.60 mm | 4.28 mm |
| 6 mm | 0.528 | 5.37 mm | 4.40 mm | 5.22 mm |
| 7 mm | 0.588 | 6.24 mm | 5.23 mm | 6.06 mm |
| 8 mm | 0.645 | 7.16 mm | 6.12 mm | 7.07 mm |
| 9 mm | 0.700 | 8.11 mm | 6.99 mm | 8.03 mm |
| 10 mm | 0.752 | 9.10 mm | 7.86 mm | 9.07 mm |

Gas bubble in wax, equivalent diameter from the void area, without noise:

| Bubble | Mean normalized capacitance | LBP | Landweber | Landweber correlation of the void with the reference |
|---|---|---|---|---|
| 4 mm at the centre | 0.987 | 4.6 mm | 11.6 mm | 0.21 |
| 8 mm at the centre | 0.947 | 9.2 mm | 14.0 mm | 0.72 |
| 12 mm at the centre | 0.884 | 13.6 mm | 17.2 mm | 0.83 |
| 8 mm at (11, 0) mm | 0.950 | 8.8 mm | 13.9 mm | 0.74 |

What the study shows:

- A wall deposit is a large object for this sensor: a 1 mm layer already gives a mean normalized capacitance of 0.14, and 10 mm gives 0.75. The Landweber image shows the ring at the right radius, with a correlation of 0.80 to 0.97 with the reference.
- The thickness from the Landweber profile follows the true value but reads low: 0.2 mm low at 2 mm, 0.4 mm at 3 mm and 0.7 to 1.0 mm from 5 mm to 10 mm. The area method with Landweber is lower still (up to 2.1 mm low at 10 mm) because the outermost ring of pixels, next to the wall, comes out close to 0 in the image. LBP with the area method is the closest without any correction (within 0.15 mm up to 3 mm, 0.9 mm low at 10 mm), but this is partly a compensation of errors, since its image is a smooth blur and not a sharp ring. Since the offset changes smoothly with the thickness, a correction curve built from cases like these would bring the estimate closer, but that was not done here.
- At 40 dB the estimates change by less than 0.03 mm, and with the wax permittivity at 1.9 or 2.5 instead of 2.2 the 5 mm estimates change by less than 0.1 mm, because the normalization with a pipe full of wax removes most of the effect of the permittivity value. This assumes a calibration with the same wax, which would need a sample of the real deposit.
- The bubbles are harder. LBP gives an equivalent diameter close to the true one (within 1.7 mm), but its void is a wide blur. Landweber puts the void at the right place (correlation 0.72 to 0.83 for the 8 and 12 mm bubbles), but it also lowers the outermost ring of pixels next to the wall, and that false void enters the area: the equivalent diameter is 5 to 8 mm too large, and the 4 mm bubble is not separated from this artefact (correlation 0.21). Reading the bubble size from Landweber images would need the edge ring to be excluded or the sensitivity near the wall to be improved.

```
python analysis/wall_deposit.py   # deposit and bubble cases, CSV and figure (about 40 s, needs results/sensitivity_64.npz)
```

## AC-based chain with programmable gain (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: this programmable gain chain is a design study in ngspice; it was not built and not tested on hardware. The section on the acquisition electronics above showed that the AC-based chain with a fixed x2 gain loses the small signals in the precision rectifier, so the 20 fF pairs are not resolved. [`electronics/ac_chain_pga.cir`](electronics/ac_chain_pga.cir) keeps the same excitation (8 V, 500 kHz), transimpedance stage, rectifier, filter and op amp model as [`ac_based_chain.cir`](electronics/ac_based_chain.cir) and replaces the x2 stage with two inverting stages whose feedback resistors are switched by analog switches (model `SWA` of [`models.lib`](electronics/models.lib), 50 Ω on). The total nominal gain before the rectifier is x2, x20 or x100:

| Setting | Stage A | Stage B | Used for pairs with Cx up to | Calibration capacitances |
|---|---|---|---|---|
| x100 | x10 | x10 | 0.2 pF | 0.02 and 0.2 pF |
| x20 | x10 | x2 | 0.8 pF | 0.2 and 0.8 pF |
| x2 | x2 | x1 | 6 pF | 0.8 and 6 pF |

The gain is chosen once for each pair from its largest expected capacitance (pipe full), as the highest setting that keeps the gain stage output below about 12 V, away from the 13.5 V output limit of the op amp model. In a scan the setting would change only when the switches select a new pair. Each range is calibrated with a straight line through two known capacitances at its ends, and the fixed gain chain is calibrated the same way with one line through 0.02 and 6 pF. [`electronics/run_pga.py`](electronics/run_pga.py) runs every setting from 20 fF to 6 pF with 50 pF of stray capacitance on the detector electrode, as in the fixed gain results, and writes [`electronics/results_pga.csv`](electronics/results_pga.csv) and the figure below.

![Output of the programmable gain chain for each setting, error of the estimated capacitance after calibration and absolute error, compared with the fixed gain chain](images/ac-chain-pga.png)

What the simulation shows:

- With the gain chosen per pair, the capacitance estimated from the output is within 0.2% of the true value from 20 fF to 6 pF. The largest absolute error away from the calibration points is 5 fF, at 4 pF (0.12%); below 1 pF it is under 0.2 fF.
- The fixed gain chain with one calibration line has errors of up to 54% (at 50 fF) and about 40 fF between 0.2 and 1 pF, because the rectifier output is not a straight line through zero for small inputs.
- The sensitivity is 37 V/pF on the x100 range, 8.4 V/pF on x20 and 0.95 V/pF on x2. With x100 the 20 fF pair gives 0.67 V at the filter output instead of 0.09 mV.
- The gain stages give less than their nominal gain at 500 kHz because of the 10 MHz gain-bandwidth of the op amp model (the x100 setting gives about x74), and each range keeps a small offset from the rectifier (about 66 mV on x100). Both are constant for a given setting and are removed by the two-point calibration of each range.
- The x2 setting gives the same output as the fixed gain chain within 0.1% from 0.1 pF up (0.2% below), so the switches add almost nothing to that path.

As in the section above, noise, switch charge injection and temperature drift are not modeled, so these results show the linearity of the topology and do not predict the final resolution.

```
python electronics/run_pga.py   # every gain setting from 20 fF to 6 pF, CSV and figure (about 90 s, needs ngspice)
```

[`tests/test_electronics.py`](tests/test_electronics.py) also checks [`results_pga.csv`](electronics/results_pga.csv) (gain chosen by the rule above, gain stage below 12.5 V, error under 0.5% with the programmable gain) and reruns two of its cases with ngspice in the quick mode, so the continuous integration covers this netlist as well.

## AC-based chain with synchronous demodulation (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: this synchronous demodulation chain is a design study in ngspice; it was not built and not tested on hardware. [`electronics/ac_chain_sync_demod.cir`](electronics/ac_chain_sync_demod.cir) keeps the excitation (8 V, 500 kHz), transimpedance stage, fixed x2 gain stage, filter and op amp model of [`ac_based_chain.cir`](electronics/ac_based_chain.cir) and replaces the precision rectifier with a switching demodulator: a unity gain inverter gives the inverted gain stage output, and two analog switches (model `SWA` of [`models.lib`](electronics/models.lib), 50 Ω on) driven by a 500 kHz square reference and its complement pass the gain stage output while the reference is high and the inverted output while it is low. The low-pass filter then keeps the mean, which is proportional to the component of the signal in phase with the reference.

The op amps add a phase lag, so two references are compared: one in phase with the excitation, and one delayed by 133 ns, the phase lag of the gain stage output (23.9 degrees) measured in the simulation with 50 pF of stray capacitance. [`electronics/run_sync_demod.py`](electronics/run_sync_demod.py) runs both from 20 fF to 6 pF with 50 pF of stray capacitance and with Cx = 1 pF and 0 to 200 pF of stray capacitance, as in the earlier results, and writes [`electronics/results_sync_demod.csv`](electronics/results_sync_demod.csv) and the figure below. The linearity is checked with the same calibrations as the other chains: one straight line through 0.02 and 6 pF, and a line per range through the calibration capacitances of the programmable gain chain.

![Output of the synchronous demodulation chain, error of the estimated capacitance after calibration and effect of the stray capacitance, compared with the rectifier chains and the charge/discharge circuit](images/ac-chain-sync-demod.png)

| Chain (Cs = 50 pF) | Sensitivity at 20 fF / at 1 pF | Largest error, one line through 0.02 and 6 pF | Largest error, line per range |
|---|---|---|---|
| Rectifier, fixed x2 | 0.004 / 0.89 V/pF | 54% (at 50 fF) | |
| Rectifier, programmable gain | | | 0.2%, 5 fF (at 4 pF) |
| Synchronous demodulation, reference at 0 degrees | 0.87 / 0.86 V/pF | 2.0% (at 0.3 pF), 34 fF (at 3 pF) | 0.9% (at 2 pF), 25 fF (at 3 pF) |
| Synchronous demodulation, delayed reference | 0.97 / 0.97 V/pF | 0.9% (at 0.3 pF), 15 fF (at 3 pF) | 0.4% (at 2 pF), 11 fF (at 3 pF) |

What the simulation shows:

- The demodulator has no dead zone: with the same x2 gain as the fixed chain, the output stays proportional to Cx down to 20 fF (19 mV at 20 fF with the delayed reference, against 0.09 mV with the rectifier), so the opposite pairs are resolved without extra gain in this noise free model.
- The remaining error after calibration is a smooth curvature, not a dead zone. Cx itself adds to the capacitance at the inverting input of the transimpedance stage, so the closed loop bandwidth of that stage falls a little as Cx grows: from 0.1 to 6 pF its gain drops by 0.8% and the phase lag of the gain stage output grows by 1.6 degrees. A demodulator measures the in-phase part of the signal, so both effects reach the output. With the delayed reference the phase change matters less, and the largest error with one calibration line falls from 2.0% to 0.9%.
- Below 0.8 pF the curvature is negligible: with a line per range the error is under 0.03% (0.13 fF) with the delayed reference. In the 0.8 to 6 pF range the programmable gain chain is better (0.2% against 0.4%), because there the rectifier sees large signals and the phase does not matter to it.
- The stray capacitance is the weak point of this topology. It raises the noise gain of the transimpedance stage and changes the phase lag, and the demodulator is sensitive to phase as well as amplitude. With the reference in phase with the excitation the output at 200 pF falls to 39% of the value at 0 pF (68% for the rectifier chain). With the reference delayed for 50 pF the output changes by less than 2% from 0 to 50 pF, but still falls to 60% at 200 pF. The reference phase therefore has to be set for the stray capacitance of the real electrodes and cables, while the charge/discharge circuit stays within 0.5% up to 200 pF.

Noise, switch charge injection, op amp offset and temperature drift are not modeled, as in the sections above, so these results compare the topologies and do not predict the final resolution.

```
python electronics/run_sync_demod.py   # both references, transfer and stray capacitance, CSV and figure (about 30 s, needs ngspice)
```

[`tests/test_electronics.py`](tests/test_electronics.py) also checks [`results_sync_demod.csv`](electronics/results_sync_demod.csv) (output proportional to Cx down to 20 fF, error under 1% with one line and under 0.1% below 0.8 pF with a line per range, output within 2% up to 50 pF of stray capacitance with the delayed reference) and reruns two of its cases with ngspice in the quick mode.

## Noise of the transimpedance stage (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: this is an ngspice noise analysis of the front end design; it was not measured and not tested on hardware. The sections above leave out noise, so they show the linearity of each chain but not its resolution. [`electronics/tia_noise.cir`](electronics/tia_noise.cir) takes the transimpedance stage of [`ac_based_chain.cir`](electronics/ac_based_chain.cir) (Rf = 1 MΩ, Cf = 10 pF, op amp model of [`models.lib`](electronics/models.lib)) and the x2 gain stage after it, and runs the ngspice `.noise` analysis from 1 kHz to 20 MHz. The noise sources are the thermal noise of the resistors and the voltage noise en and current noise in of each op amp, added outside the op amp model with controlled sources (the resistors inside the model are set noiseless). The op amp of the acquisition board is not part of the model, so en and in are swept over assumed values (en from 1 to 20 nV/√Hz, in of 1 fA/√Hz and 1 pA/√Hz) instead of taken from a datasheet. For a given op amp, its datasheet values can be put in the script.

[`electronics/noise_analysis.py`](electronics/noise_analysis.py) turns the output noise into a capacitance resolution. The signal at the transimpedance output is a 500 kHz sine whose amplitude is proportional to Cx (0.77 V/pF with 50 pF of stray capacitance, slightly less than 8 V / Cf because of the finite gain-bandwidth). A synchronous demodulator followed by the 5 kHz Sallen-Key filter of the chain (equivalent noise bandwidth 5.68 kHz, computed from its component values) keeps only the noise around 500 kHz, so the rms noise of the measured amplitude is sqrt(2 S(f0) ENBW), with S(f0) the output noise density at 500 kHz. A square wave reference, as in the demodulator of the section above, also picks up the noise around the odd harmonics, weighted by 1/n²; the script adds the harmonics up to 9.5 MHz. Dividing by the sensitivity gives the rms capacitance noise. The ngspice result agrees within 0.2% with a hand calculation of the same stage from its small signal equations. The results are written to [`electronics/results_noise.csv`](electronics/results_noise.csv).

![Output noise density of the transimpedance stage with the part of each source, capacitance resolution against the op amp voltage noise and effect of the stray capacitance](images/tia-noise.png)

rms capacitance noise with Cx = 1 pF and Cs = 50 pF, after demodulation with a square wave reference:

| en (assumed) | in (assumed) | Noise density at 500 kHz | Transimpedance stage | With the x2 gain stage |
|---|---|---|---|---|
| 1 nV/√Hz | 1 fA/√Hz | 7.1 nV/√Hz | 0.0010 fF | 0.0025 fF |
| 5 nV/√Hz | 1 fA/√Hz | 29.6 nV/√Hz | 0.0043 fF | 0.0050 fF |
| 10 nV/√Hz | 1 fA/√Hz | 58.9 nV/√Hz | 0.0085 fF | 0.0090 fF |
| 20 nV/√Hz | 1 fA/√Hz | 118 nV/√Hz | 0.017 fF | 0.018 fF |
| 5 nV/√Hz | 1 pA/√Hz | 42.6 nV/√Hz | 0.0060 fF | 0.0067 fF |

What the analysis shows:

- At 500 kHz the voltage noise of the op amp dominates. The stray capacitance and Cx at the inverting input make the noise gain of en about 1 + (Cs + Cx) / Cf, close to 6 with 50 pF, while the thermal noise of Rf is filtered by Cf (3.95 nV/√Hz at the output, against 29.4 nV/√Hz from en = 5 nV/√Hz). A current noise of 1 fA/√Hz adds nothing; 1 pA/√Hz adds 30.7 nV/√Hz, as much as en = 5 nV/√Hz.
- The stray capacitance sets the resolution. With en = 5 nV/√Hz the rms noise goes from 0.97 aF with no stray capacitance to 4.3 aF with 50 pF and 14 aF with 200 pF, because the noise gain grows and the sensitivity falls (0.80 V/pF at 0 pF, 0.56 V/pF at 200 pF).
- The noise hardly depends on Cx: from 20 fF to 6 pF the resolution changes by less than 10%, so in this model the same front end resolves the small opposite pair signals as well as the adjacent ones.
- The x2 gain stage adds the noise of its 10 kΩ and 20 kΩ resistors and of its op amp. It matters only with a very quiet first stage (0.0025 fF instead of 0.0010 fF at en = 1 nV/√Hz); with en of 5 nV/√Hz or more the first stage dominates.
- The noise study of the image reconstruction gave the capacitance noise for 40 dB SNR on the three small test objects: 0.012 fF on the opposite pairs and 0.071 fF on the adjacent pairs. With 50 pF of stray capacitance this stage stays below the opposite pair target for en up to about 10 nV/√Hz and goes above it at 20 nV/√Hz. Relative to the full scale of an opposite pair (58 fF between empty and full pipe), 0.0043 fF is an SNR of about 82 dB.

Limits of the analysis: this is the noise of the analog stages only. The excitation source noise and phase noise, the noise of the switches, demodulator, filter and ADC, 1/f noise, switch charge injection and drift are not included, and the result applies to a linear synchronous demodulator. The precision rectifier of the original chain is not linear for small signals (the dead zone of the section on the acquisition electronics), so for small capacitances its resolution is limited by that and not by this noise. The values are a lower bound set by the transimpedance stage for an ideal detector, not a predicted resolution of the built electronics.

```
python electronics/noise_analysis.py   # noise sweeps, CSV and figure (about 2 s, needs ngspice)
```

[`tests/test_electronics.py`](tests/test_electronics.py) also checks [`results_noise.csv`](electronics/results_noise.csv) (contributions adding up to the total, resolution growing with en and with the stray capacitance, gain stage and harmonics only adding noise), compares the ngspice noise with the hand calculation and reruns the nominal case.

## Switch charge injection in the charge/discharge circuit (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: this is an ngspice study of the charge/discharge design; it was not measured and not tested on hardware. The sections above leave out the charge that the analog switches inject into the circuit when they open and close. [`electronics/charge_injection.cir`](electronics/charge_injection.cir) is the charge/discharge circuit of [`charge_discharge.cir`](electronics/charge_discharge.cir) with the same values (Vc = 10 V, 250 kHz clocks with 5 ns edges, Rf = 150 kΩ, Cf = 1 nF, op amp and `SWA` switch of [`models.lib`](electronics/models.lib)), with a capacitance added from the control input of each switch to each of its two terminals. A 0 to 5 V clock edge then injects a charge q = 5 V · Cinj into each terminal, positive on the rising edge and negative on the falling edge. The switch of the acquisition board is not part of the model, so q is swept over assumed values (0.5 to 5 pC) instead of taken from a datasheet; the charge injection of a given switch can be put in the script. S1 and S2 connect the source electrode to Vc and to ground, S3 and S4 connect the detector electrode to the charge detector and to the discharge detector.

[`electronics/run_charge_injection.py`](electronics/run_charge_injection.py) runs each switch alone, matched detector switches, a mismatch between S3 and S4, and the mismatch case against Cx (20 fF to 6 pF) and against the stray capacitance (0 to 200 pF). The offset is the change of the output against the same case without injection, and it is also given as the capacitance that would give the same output (0.75 V/pF). The results are written to [`electronics/results_charge_injection.csv`](electronics/results_charge_injection.csv). The offsets do not change when the time step of the simulation goes from 10 ns to 2 ns and 0.5 ns.

![Detector electrode voltage with and without charge injection, offset against the mismatch of the detector switches, against Cx and against the stray capacitance](images/charge-injection.png)

Offset with Cx = 1 pF and 100 pF of stray capacitance:

| Charge per edge (assumed) | Offset | Equivalent capacitance |
|---|---|---|
| S1 alone, 1 pC | -0.16 mV | -0.22 fF |
| S2 alone, 1 pC | -0.14 mV | -0.19 fF |
| S3 alone, 1 pC | 86.5 mV | 115 fF |
| S4 alone, 1 pC | -86.9 mV | -116 fF |
| S3 = S4, 0.5 to 5 pC | -0.28 to -0.54 mV | -0.37 to -0.71 fF |
| all four, 1 pC each | -0.39 mV | -0.52 fF |
| S3 = 1.05 pC, S4 = 1 pC | 3.8 mV | 5.0 fF |
| S3 = 1.1 pC, S4 = 1 pC | 8.3 mV | 11.1 fF |
| S3 = 1.2 pC, S4 = 1 pC | 17.0 mV | 22.6 fF |

What the simulation shows:

- The detector switches set the offset. When S3 opens at the end of the charge phase, the charge it injects into the detector electrode is trapped there and goes to the discharge detector when S4 closes; S4 does the same in the other direction. The switch on resistance (50 Ω) and the capacitance of the electrode node (100 pF of stray capacitance plus Cx) have a time constant of about 5 ns, as long as the clock edge, so almost all the charge injected during the falling edge stays on the electrode. One detector switch alone with 1 pC gives an offset of 115 fF, more than the 58 fF full scale of an opposite pair between empty and full pipe.
- The two detectors and the difference amplifier make the circuit cancel most of it: with S3 and S4 matched, their offsets have opposite signs and the remaining offset stays under 1 fF from 0.5 to 5 pC. The source side switches hardly matter (about 0.2 fF for 1 pC), because the electrode they drive is held by Vc or by ground.
- What is left is set by the mismatch between S3 and S4: about 1.1 fF for each 0.01 pC of difference, linear in the mismatch. A 10% mismatch of 1 pC switches gives 11 fF, half of the 20 fF of an opposite pair in the empty pipe.
- The offset hardly depends on Cx: 11.5 fF at 20 fF and 11.1 fF at 1 pF, falling to 8.8 fF at 6 pF because Cx adds to the capacitance of the electrode node. It is therefore removed by the usual calibration with the empty and the full pipe for each pair: a calibration line through the lowest and highest Cx of the sweep leaves an error under 0.12 fF with the injection, the same as without it.
- The stray capacitance changes the offset because it sets the time constant of the electrode node: 3.6 fF with no stray capacitance, where most of the injected charge flows to the detector before the switch opens, and 10.4 to 11.3 fF from 50 to 200 pF.

Limits of the study: the injected charge is modeled as a fixed capacitance from the control input to each terminal, so it does not depend on the signal voltage or on temperature, and the switch has no channel charge model. In a real switch the charge injection changes with temperature and supply voltage, so the offset can drift after the calibration; this drift is not simulated. The values compare design choices (matched switches, both detectors, calibration with the empty and full pipe) and do not predict the offset of the built electronics.

```
python electronics/run_charge_injection.py   # all cases, CSV and figure (about 80 s, needs ngspice)
```

[`tests/test_electronics.py`](tests/test_electronics.py) also checks [`results_charge_injection.csv`](electronics/results_charge_injection.csv) (opposite offsets of S3 and S4, cancellation below 1 fF with matched switches, offset linear in the mismatch, offset almost constant in Cx up to 1 pF and removed by the two point calibration) and reruns the 10% mismatch case in the quick mode.

## Frame rate and time budget (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. Simulation only: these settling times come from the ngspice netlists of this repository; they were not measured and not tested on hardware. A frame needs the 66 independent pairs of the 12 electrodes. Each time the switches select a new pair, the output of the front end has to settle before it can be read, and this settling is what limits the frame rate. [`analysis/frame_rate.py`](analysis/frame_rate.py) models the change of pair as an instant change of Cx (two capacitors, each in series with an ideal switch, swapped at one instant) in three front ends with the values of the sections above:

- the charge/discharge circuit of [`charge_discharge.cir`](electronics/charge_discharge.cir) (detector time constant Rf Cf = 150 µs);
- the synchronous demodulation chain of [`ac_chain_sync_demod.cir`](electronics/ac_chain_sync_demod.cir) with the reference delayed by 133 ns (5 kHz Sallen-Key filter);
- the programmable gain rectifier chain of [`ac_chain_pga.cir`](electronics/ac_chain_pga.cir), with the gain switched at the same instant as the pair (x2 for 6 pF, x100 for 20 fF).

The worst step of the sensor is used in both directions: from an adjacent pair (6 pF) to an opposite pair in the empty pipe (20 fF), and back. The output is averaged over one period of the excitation (2 µs) or of the clocks (4 µs), which is what an ADC synchronized with the excitation would see, and the settling time is the time until this average stays within a tolerance of its final value. The tolerance is a capacitance error, 1% or 0.1% of the 58 fF full scale of an opposite pair between empty and full pipe (0.58 fF and 0.058 fF), converted to volts with the sensitivity of each chain (0.75 V/pF for charge/discharge, 0.97 V/pF for the synchronous demodulator, and the slope of the x2 or x100 range from [`results_pga.csv`](electronics/results_pga.csv)). To see how much faster the front ends can be made, the charge/discharge circuit is also run with Cf divided by k (Rf Cf of 60 and 30 µs, same gain) and the synchronous demodulator with the filter capacitors divided by k (cutoff 12.5 and 25 kHz), for k = 2.5 and 5. The results are written to [`analysis/results/frame_rate.csv`](analysis/results/frame_rate.csv).

![Error after a change of pair from 6 pF to 20 fF, settling time against the filter speed and frame rate of each front end](images/frame-rate.png)

Settling time per pair (worst of the two step directions) and frame rate for the 66 pairs:

| Front end | Settling to 1% / 0.1% of 58 fF | Frames per second, one front end, 66 pairs in turn (0.1%) | Frames per second, one front end per electrode, 11 excitation patterns (0.1%) |
|---|---|---|---|
| Charge/discharge, Rf Cf = 150 µs | 1389 / 1735 µs | 8.7 | 52 |
| Charge/discharge, Rf Cf = 60 µs (k = 2.5) | 558 / 696 µs | 22 | 131 |
| Charge/discharge, Rf Cf = 30 µs (k = 5) | 281 / 350 µs | 43 | 260 |
| Synchronous demodulation, 5 kHz filter | 451 / 506 µs | 30 | 180 |
| Synchronous demodulation, 12.5 kHz filter (k = 2.5) | 181 / 203 µs | 75 | 447 |
| Synchronous demodulation, 25 kHz filter (k = 5) | 91 / 102 µs | 148 | 889 |
| Programmable gain rectifier, 5 kHz filter | 444 / 504 µs | 30 | 181 |

The frame rate is 1 / (66 t) with one front end and the pairs selected in turn by the switches, as in the switching scheme described at the top, and 1 / (11 t) with one front end per electrode, where each of the 11 excitation patterns measures all its receivers at once. The time of the switches and of the ADC conversion is not included, so these are upper limits set by the settling alone.

What the simulation shows:

- The output filter sets the time budget. The charge/discharge circuit settles as a first order system with τ = Rf Cf = 150 µs, and reaching 0.058 fF after a 6 pF step takes about 11.5 τ, so the nominal design gives under 9 frames per second with one front end. The two AC chains with the 5 kHz filter settle in about 0.5 ms and give about 30 frames per second.
- The settling time scales with the filter time constant: dividing Cf or the filter capacitors by 5 divides the settling time by 5 in both chains. For the synchronous demodulator the price is noise: its bandwidth grows by k, so the resolution of the noise section (0.0043 fF with en = 5 nV/√Hz and 50 pF of stray capacitance) grows by √k, to about 0.0068 fF at k = 2.5 and 0.0096 fF at k = 5, still below the 0.012 fF target of the opposite pairs. With the 25 kHz filter one front end reaches about 150 frames per second.
- The charge/discharge output has a ripple at the clock frequency, because each charge packet steps the detector output: at 6 pF it is 85 mV peak to peak (113 fF) with Rf Cf = 150 µs and 287 mV with Rf Cf = 30 µs, where the gain also moves by 0.3%. The output therefore has to be averaged over whole clock periods or sampled at the same phase of the clock; read at a random instant it would not reach the 1% tolerance. The ripple of the AC chains after the filter is below 12 mV at 6 pF and below 1 mV at 20 fF.
- In the programmable gain chain the change from x100 to x2 is the slow direction (504 µs against 364 µs), because the gain stages and the rectifier start from a large signal on the x100 range.
- One front end per electrode gives six times the frame rate of a single switched front end with the same filter, at the cost of 12 front ends instead of one.

Limits: the change of pair is modelled as an instant change of Cx with ideal switches, so the transient of the real switches, their charge injection, the settling of the excitation source and the stray capacitance of other electrodes that change role between patterns are not included. The tolerances refer to the opposite pairs, the hardest case; the adjacent pairs, with a larger full scale, settle to the same relative error sooner. The frame rates are a time budget for the design, not a measured performance of the built electronics.

```
python analysis/frame_rate.py           # all chains and filter speeds, CSV and figure (about 40 s, needs ngspice)
python analysis/frame_rate.py --quick   # nominal filters, one step direction, no files written (about 10 s)
```

## Tests of the analysis scripts (December 2026)

Added in December 2026, after the research period, as part of the follow-up study. This is a software check of the Python simulation scripts only; it is not a hardware test, and the sensor was not built. [`tests/test_analysis.py`](tests/test_analysis.py) tests the scripts of [`analysis/`](analysis/) on cases with a known answer and checks that their stored results agree with each other:

- **Finite element model:** geometry of the ECTsim script (12 electrodes of 26 degrees, 23.5 mm outer radius, 2 mm thick, 100 mm high), length of each electrode boundary, symmetric matrix with positive mutual terms, same matrix after a rotation by one electrode, capacitance proportional to a uniform permittivity, and a coarse mesh within 3% of [`fem_empty_pipe.csv`](analysis/results/fem_empty_pipe.csv) for every separation and within 2% of the full to empty ratio of the opposite pairs.
- **Stored results:** range of about 20 fF to 6 pF, full pipe above empty pipe for every pair, the normalized capacitance file consistent with the two matrices, the three sensitivity matrices consistent with each other and with C_full - C_empty, and the linear prediction of the test objects with a correlation above 0.999 and a slope of 0.42.
- **Reconstruction:** LBP and projected Landweber on a small overdetermined problem (Landweber recovers the true image, the projection keeps it in [0, 1]), the batch Landweber of the noise study equal to single runs, the noise model, and a rerun of the LBP and Landweber cases of [`reconstruction.csv`](analysis/results/reconstruction.csv).
- **Relaxation factor and Tikhonov:** the plain iteration stable at α = 1.9 / ||S||² and diverging at 2.1 / ||S||², the Tikhonov solution from the singular value decomposition equal to the normal equations, the L-curve corner of a synthetic L-shaped curve, and a rerun of the corner of the FEM data at 40 dB.
- **Wall deposit and bubble:** the thickness and diameter estimates return the true value for ideal images of a deposit (within 0.1 mm from the area and one pixel from the profile) and of each bubble.
- **Frame rate:** the settling time of a first order step equal to τ ln(1 / tolerance) plus half a period of averaging, the frames per second of [`frame_rate.csv`](analysis/results/frame_rate.csv) equal to 1 / (66 t) and 1 / (11 t), and an ngspice rerun of the charge/discharge case with Rf Cf = 30 µs.

The GitHub Actions workflow in [`.github/workflows/tests.yml`](.github/workflows/tests.yml) now installs the Python packages of the analysis scripts and runs these tests together with the front end tests on every push.

```
pip install numpy scipy matplotlib scikit-fem triangle pytest
pytest tests/test_analysis.py              # about 10 s
ECT_FULL=1 pytest tests/test_analysis.py   # also reruns the finite element model on the mesh of the script
```

## Timeline

- June 2025: start of the project; sensor concept and electrode layout.
- August 2025: abstract submitted to SEI-SICITE 2025.
- September 2025: SolidWorks assembly of the sensor, Ansys Maxwell model and first ECTsim reconstruction tests.
- January 2026: book chapter published and progress presentation to the group (sensor design done; electromagnetic analysis, reconstruction, acquisition electronics and integration in progress).
- 2026, after the progress presentation: switching and acquisition electronics built and bench-tested.
- November 2026, after the research period: ngspice simulations of the two acquisition front ends (see below).
- December 2026, after the research period: automated tests and continuous integration for the front end simulations.
- December 2026, after the research period: 2D finite element model of the sensor cross-section in Python, empty pipe (simulation only).
- December 2026, after the research period: finite element model of the full pipe and normalized capacitance with the test objects (simulation only).
- December 2026, after the research period: sensitivity maps of the 66 electrode pairs on a 64 x 64 grid (simulation only).
- December 2026, after the research period: LBP and Landweber reconstruction of the three test objects in Python (simulation only).
- December 2026, after the research period: study of the Landweber relaxation factor and convergence (simulation only).
- December 2026, after the research period: Tikhonov regularization with an L-curve sweep of its parameter (simulation only).
- December 2026, after the research period: image error against the SNR of the measurements, from 20 dB to 60 dB (simulation only).
- December 2026, after the research period: wax deposit on the wall and gas bubble in gelled wax, with the deposit thickness estimated from the image (simulation only).
- December 2026, after the research period: AC-based chain with a programmable gain stage before the rectifier, linearity from 20 fF to 6 pF (simulation only).
- December 2026, after the research period: AC-based chain with synchronous demodulation, linearity and effect of the stray capacitance compared with the rectifier chains (simulation only).
- December 2026, after the research period: ngspice noise analysis of the transimpedance stage and capacitance resolution after demodulation (simulation only).
- December 2026, after the research period: charge injection of the analog switches in the charge/discharge circuit and the offset it causes (simulation only).
- December 2026, after the research period: time budget of a frame, settling of each front end after a change of pair and the frame rate it allows (simulation only).
- December 2026, after the research period: unit tests of the analysis scripts, added to the continuous integration.
- December 2026, after the research period: README consolidated with a contents list and a summary of the Python pipeline, its run order and its results (simulation only).

## Publication

F. M. K. M. Martins, "Aplicação da eletrotomografia capacitiva no monitoramento da gelificação de parafina em tubulações de petróleo", chapter 2 of *Ensino, Pesquisa e Extensão: Uma Abordagem Pluralista*, Vol. XXXIX, Editora Conhecimento Livre, 2026. ISBN 978-65-5367-746-3. DOI: [10.37423/260110613](https://doi.org/10.37423/260110613)

The work was also presented at SEI-SICITE 2025 (UTFPR).

## Repository contents

```
cad/ect-sensor-assembly.step              sensor assembly exported from SolidWorks
simulation/ect_sensor_12_electrodes.m     ECTsim model of the sensor and reconstruction tests
simulation/LICENSE-ECTsim                 Apache License 2.0 of ECTsim
electronics/                              ngspice netlists of the two front ends, the programmable gain and synchronous demodulation chains, the noise analysis, the switch charge injection study and the scripts that run them
analysis/                                 Python finite element models of the sensor cross-section, sensitivity maps, image reconstruction, frame rate study and their results
tests/                                    automated tests of the front end simulations and of the analysis scripts (run in GitHub Actions)
images/                                   figures used in this README
```

## Credits

- Supervisor: Prof. Cezar Otaviano Ribeiro Negrão (UTFPR).
- Gabriel Goetten de Lima (PPGEM, UTFPR), co-author of the SEI-SICITE 2025 abstract.
- ECTsim by D. Wanta, W. T. Smolik, J. Kryszyn and contributors, Warsaw University of Technology, Apache License 2.0.

## Attribution and usage

This repository is shared for portfolio and educational purposes. No license is granted for reuse or redistribution of the CAD model and images. The ECTsim-based script keeps the Apache License 2.0 of the original toolbox. For other uses, contact me through [LinkedIn](https://www.linkedin.com/in/felipe-m-k-m-martins).

## Author

Felipe Martins, Mechatronics Engineering student at UTFPR, double degree at ENSTA.
