# Project_Supercapacitor_SoC_and_SoD

Simulation, system identification, and state estimation for a supercapacitor bank: State of Charge (SoC) and State of Duration / discharge time (SoD). The repository combines a Python RC circuit + Kalman filter simulator with MATLAB/Simulink RC parameter fitting and machine-learning voltage models.

## Python simulator

| File | Purpose |
| --- | --- |
| `circuit/Circuit.py`, `circuit/CircuitBranch.py` | N-order parallel RC model: each branch has a series resistor and capacitor; integrates capacitor voltages, computes terminal voltage, SoC percentage (`calculateSocPercent`) and discharge duration (`calculateSod`). |
| `KalmanFilter.py` | `LinearKalmanFilter` for the same circuit. States are the branch capacitor voltages, input is the current out of the bank, and the measurement is the terminal voltage. Can use measured current (`sc_a`) or estimate current from power with a fitted converter efficiency/standby power. Tuning flags (`USE_MEASURED_CURRENT`, `FIT_RC`, `SHOW_WINDOW`, etc.) are at the top of the file. |
| `csvInterface.py` | Reads CSV columns by name with support for several historical column-naming conventions (`sc_v`, `V_sc_V`, `grid_v`, `sc_a_signed`, `P_grid_W`, ...). |
| `fixCsvData.py` | Bundles raw per-tag Zeno CSV exports into `<name>_processed_full.csv` and `<name>_processed_short.csv` at a common sampling time `DT = 0.05` s. |
| `SOCsim.py` | Runs both the Kalman filter and an open-loop `Circuit` simulation over the labelled test datasets; writes comparison plots to `output/SOCsim/`. |
| `SODsim.py`, `SODprofile.py` | SoD / discharge-time simulations from test power profiles, including constant-power profiles (`5`, `10`, `20` kW); outputs in `output/SODprofile/`. |
| `Specific_plots/` | One-off scripts for plotting individual datasets. |

## MATLAB / Simulink

- `RC model/`: Simulink RC model (`RC_model.slx`, `RC_model_elc_lib.slx`, `RCModel.prj`) with scripts for initialization (`initialization.m`), nonlinear least-squares parameter fitting (`Parameter_fitting_with_saving.m`), and fixed-parameter simulation (`Simulating_with_fixed_parameters.m`), plus generated model reports.
- `ML model_matlab/`: compares an ideal capacitor model, a physics-based model (voltage-dependent capacitance, leakage and ESR), Random Forest, and SVR for terminal-voltage prediction (`compare_models_8files.m`, `train_rf_svm.m`), and estimates SoC/SoD (`soc_sod_estimation.m`, where `SoC = (VÂ² - VminÂ²) / (VmaxÂ² - VminÂ²)`). Requires the Statistics and Machine Learning Toolbox.
- `docs/`: circuit and simulation diagrams (`CircuitBranch.png`, `capVoltages.png`, `terminalVoltage.png`), Umlet `.uxf` diagram sources (see `docs/diagram_sourcecode/readme.txt`), and `docs/readme.docx` with notes on the earlier Python GUI and the RC equations.

## Output examples

Pre-generated result plots are checked in under `output/SOCsim/` (datasets Aâ€“F) and `output/SODprofile/` (Aâ€“D).

## Local setup notes

The Python scripts import `parameters` (circuit constants, `RC_ORDER`, `R`, `C`, `DT`, `DATA_FILEPATH`, voltage/current limits) and `plot_main` (used by `SODsim.py`), and reference CSV datasets under `assets/`. These files are **not committed** to this repository, so they must be supplied locally before running the Python scripts; several scripts also pin `FILEPATH`/`DATASETS` to specific `assets/...` filenames. The MATLAB scripts likewise expect their CSV test files in a local data folder (`dataFolder = ''` means the same folder as the script).

Dependencies: Python 3 with `numpy`, `pandas`, `matplotlib`; MATLAB with Simulink and the Statistics and Machine Learning Toolbox for the MATLAB models.

---

> [!NOTE]
> **AI-generated documentation:** This README was drafted with AI assistance from the repository's source files. It describes the current scripts, but the Python simulator requires local `parameters.py`, `plot_main.py` and `assets/` data to run; verify against your local copy.
>
> Generated: 2026-12-28

<!-- ai-generated-documentation: true -->