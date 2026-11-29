# Capacitive Tomography for Paraffin Gelation Monitoring

![CAD model of the 12-electrode ECT sensor](images/sensor-cad.png)

Undergraduate research at the Research Center for Rheology and Non-Newtonian Fluids (CERNN), UTFPR, in partnership with Petrobras (June 2025 to July 2026). The goal is a non-intrusive way to follow paraffin gelation inside oil pipelines with electrical capacitance tomography (ECT).

## What I worked on

- **Sensor design in SolidWorks.** 12 electrodes evenly spaced around the pipe, 100 mm long, with dielectric insulation, radial and axial grounding and one BNC connector per electrode. The STEP export is in [`cad/`](cad/).
- **Electromagnetic analysis in Ansys Maxwell.** The SolidWorks model was imported to check the field between electrode pairs, the effect of the grounding and the insulation thickness.
- **Switching and acquisition hardware.** Analog switches select the transmitter and receiver pair; the displacement current is converted to a voltage, rectified with a precision op amp rectifier, filtered and digitized.
- **Image reconstruction in MATLAB.** The sensor geometry was modeled in the open-source ECTsim toolbox and used to test the Landweber iterative reconstruction.

What was done in practice: bench tests of the acquisition hardware and tests of the Landweber image reconstruction. Tests with paraffin under pipeline conditions were not part of this work.

## Sensor model

| CAD, top view | Ansys Maxwell model |
|---|---|
| ![Top view of the sensor](images/sensor-cad-top.png) | ![Maxwell model of the sensor](images/maxwell-model.png) |

## Reconstruction tests (simulation)

[`simulation/ect_sensor_12_electrodes.m`](simulation/ect_sensor_12_electrodes.m) builds the 12-electrode sensor in ECTsim, places three small test objects inside the field of view, solves the forward problem and reconstructs the image with LBP, pseudoinverse, Landweber (1000 iterations) and a semi-linear Levenberg-Marquardt method.

| Model of the sensor and test objects | Simulated capacitance for each electrode pair |
|---|---|
| ![ECTsim model](images/ectsim-sensor-model.png) | ![Simulated capacitance](images/simulated-capacitance.png) |

To run it, place the file next to the `fwdp/`, `invp/` and `visualization/` folders of [ECTsim](https://ectsim.ire.pw.edu.pl/).

## Publication

F. M. K. M. Martins, "Aplicação da eletrotomografia capacitiva no monitoramento da gelificação de parafina em tubulações de petróleo", chapter 2 of *Ensino, Pesquisa e Extensão: Uma Abordagem Pluralista*, Vol. XXXIX, Editora Conhecimento Livre, 2026. ISBN 978-65-5367-746-3. DOI: [10.37423/260110613](https://doi.org/10.37423/260110613)

The work was also presented at SEI-SICITE 2025 (UTFPR).

## Repository contents

```
cad/ect-sensor-assembly.step              sensor assembly exported from SolidWorks
simulation/ect_sensor_12_electrodes.m     ECTsim model of the sensor and reconstruction tests
simulation/LICENSE-ECTsim                 Apache License 2.0 of ECTsim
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
