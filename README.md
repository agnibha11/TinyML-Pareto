<div align="center">

# TrueJoule

### Verified, Leakage-Free TinyML for Self-Calibrating Bearing Fault Monitoring

**Which bearing-fault model should run on a battery-powered sensor, and can its accuracy and energy be trusted
before it is installed?**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)
![TensorFlow 2.18](https://img.shields.io/badge/TensorFlow-2.18-FF6F00.svg)
![Board: Arduino Nano 33 BLE](https://img.shields.io/badge/Board-Arduino%20Nano%2033%20BLE-00979D.svg)

[**Model selector**](https://agnibha11.github.io/TinyML-Pareto/) ·
[**Paper**](paper/latex/) ·
[**Energy rig**](hardware/energy_rig/) ·
[**Results**](results/) ·
[**Interface contract**](CONTRACT.md)

</div>

---

## Overview

Battery-powered vibration sensors that diagnose bearing faults on their own microcontroller could bring predictive
maintenance to machines that will never be wired to a server. Whether such a sensor can be trusted rests on two
quantities that deployments rarely establish: its **accuracy on bearings it has never seen**, and the **energy its
board actually draws**.

**TrueJoule** is a verified-deployment framework for TinyML condition monitors. It admits a number into a design
decision only if three things hold:

- the number was **measured on the board**;
- it comes from outputs **verified bit for bit against the host**;
- it was **confirmed on the strictest evaluation protocol**.

We applied it to tree, random-forest, MLP and fp32/int8 CNN classifiers on an **Arduino Nano 33 BLE**
(nRF52840, Cortex-M4F at 64 MHz), using the **CWRU** and **Paderborn** bearing datasets. We then used it to build a
self-calibrating detect-then-diagnose monitor.

This repository holds the complete study:
- data preparation and leakage-controlled splits;
- training and export of 88 model configurations;
- the benchmark firmware;
- the open INA219/ESP32 energy rig (KiCad);
- every raw measurement;
- the scripts that generate each number, figure and table in the paper.

## Key results

| Finding | CWRU | Paderborn |
|---|---|---|
| Models deployed and measured on the board | 80 | 80 |
| Energy windows recorded (62 sessions, 3 repeats on different days) | 15,108 in total | |
| Median repeat-to-repeat spread of end-to-end energy | 0.17 % | 0.14 % |
| Kendall τ of the model ranking, leaky (P1) vs. bearing-disjoint (P3) | −0.21 | 0.15 |
| P1 Pareto-front models still on the P3 front | 2 of 9 | 6 of 15 |
| Best model on unseen bearings (P3) | `rf-r4-t25d6-fp32`, F1 0.742 at 90.1 µJ | `mlp-r4-h32-fp32`, F1 0.599 at 93.3 µJ |
| Share of a decision's energy spent in the feature front end (trees / forests / MLPs) | 99.8 % / 98.3 % / 82.3 % | |
| Chip-level estimate vs. measured energy | 0.31–5.35× off (rank order kept, ρ = 0.997) | |
| Front-end saving from a float-only `log10` (R3 features) | 3.17× (157 → 49.3 µJ) | 3.14× |
| Self-calibrating gate: false-alarm rate at an unseen load | 1.00 → 0.023 (from 1.4 s of healthy data) | |
| Energy per window of the full monitor vs. diagnosis model alone | 4.7× lower | 1.7× lower (gate chosen after the study) |

**The main lessons:**

1. **Leaky evaluation picks the wrong model.**
   - Random window splits favour a CNN (F1 1.000 on CWRU P1).
   - On unseen bearings, a random forest on envelope features wins, using 44 to 4,729 times less energy than the
     CNNs.
2. **The front end, not the classifier, is where the energy goes.**
   - The front end takes 98–99.8 % of the energy of a tree or forest decision.
   - Replacing newlib's double-precision `log10f` (1,343 cycles) with a single-precision version (100 cycles) cut
     the R3 front end threefold and R3 MLPs' end-to-end energy by up to 59 %.
3. **Verification catches what measurement cannot.**
   - An int8 kernel fault in the Arduino TFLM port failed board verification for 29 of 29 int8 models on CWRU and
     28 of 29 on Paderborn, with class agreement as low as 63 %, while every energy reading looked normal.
   - A two-file patch ([`firmware/patches/`](firmware/patches/)) makes the board match TensorFlow bit for bit.
4. **Estimates rank models but don't predict their energy.**
   - The pre-hardware estimate kept the measured rank order (Spearman 0.997) but was off by up to 5.35×.
   - Rebuilding the firmware image alone can move an unchanged front end by up to 20 %.
5. **A wake-up gate must calibrate on the installed machine.**
   - Factory gates raised an alarm on every healthy window at an unseen load.
   - The on-device re-fit makes the two-stage monitor 4.7× cheaper than running the diagnosis model on every window.

<div align="center">
<img src="paper/latex/figs/fig_pareto.svg" width="88%" alt="Macro-F1 against measured end-to-end energy on the leaky (P1) and bearing-disjoint (P3) protocols">
<br><sub><b>Figure 1.</b> Macro-F1 against measured end-to-end energy for the 80 deployed CWRU models on the leaky
(P1) and bearing-disjoint (P3) protocols. Large markers form the Pareto front. No CNN is Pareto-optimal on either
protocol.</sub>
</div>

## The TrueJoule framework

| Stage | What it does |
|---|---|
| **1. Evaluation ladder** | Protocols of increasing strictness. **P1** splits windows at random (leaky). **P2** holds out whole recordings (a load or operating condition). **P3** holds out whole bearings. **P4** (Paderborn) trains on artificial damage and tests on real damage. Every protocol uses 5 seeds, and P2–P4 test sets use non-overlapping windows only. A conclusion counts only if it survives the ladder, which is checked by Kendall τ, Pareto-front survival and per-family hypervolume. |
| **2. Design space** | Five input representations: **R0** raw window (CNN input), **R1** ten time-domain statistics, **R2** R1 plus 14 log FFT band energies, **R3** 256-bin log spectrum, **R4** R1 statistics (without the mean) plus a 32-bin envelope spectrum of the 2–5 kHz band. 88 model IDs: decision trees and random forests ([emlearn](https://github.com/emlearn/emlearn)), MLPs, and 1-D CNNs in fp32, post-training int8 and quantization-aware int8 (TFLM with CMSIS-NN). |
| **3. Verified deployment** | Before any energy window, the board runs 100 test vectors per model and must match the host: fp32 within 10⁻⁴, int8 within one quantization step with identical classes. Models that fail are not measured. |
| **4. Energy measurement** | Energy per call E = (P̄ − P̄<sub>idle</sub>) · t / N, measured in three modes: **FRONT** (feature extraction), **RUN** (classifier) and **E2E** (both). Each mode covers N calls in a window of at least 10 s, framed by a GPIO sync pin and timed by the logger. |
| **5. Self-calibrating monitor** | An integer stage-1 gate (Mahalanobis distance on R1 features) runs on every window and wakes the stage-2 diagnosis model only on an alarm. After installation it re-fits its healthy-state model on the device from healthy vibration alone. The hypotheses and analysis were [pre-registered](docs/cascade_preregistration.md) before the first window was measured. |

## Hardware

<div align="center">
<img src="hardware/energy_rig/preview/tinyml_energy_rig_preview.png" width="80%" alt="Schematic of the INA219/ESP32 energy rig">
<br><sub><b>Figure 2.</b> Schematic of the energy rig as built. The Nano's USB VBUS line passes the INA219 shunt, and an ESP32 logs power at
about 1 kHz over windows framed by the Nano's D2 pin.</sub>
</div>

| Component | Role |
|---|---|
| Arduino Nano 33 BLE (nRF52840, Cortex-M4F, 64 MHz, crystal clock) | device under test; runs `firmware/bench` |
| INA219 module, on-board R100 shunt (calibrated effective 0.1139 Ω) | bus voltage and current at the 5 V USB input |
| ESP32 NodeMCU-32S | logger: integrates power per window (`logger/`) |
| 100 Ω / 100 kΩ resistors | sync line from Nano D2 to ESP32 IO4 |
| 1 kΩ and 100 Ω ±1 % resistors | shunt calibration loads |

KiCad project, bill of materials, wiring and bring-up notes:
- [`hardware/energy_rig/`](hardware/energy_rig/)
- [`docs/energy_rig_bringup.md`](docs/energy_rig_bringup.md)

Energies are board-level, measured at the USB input, so they include the regulator and the clock tree.

## Datasets

| Dataset | Content | Classes | Protocols |
|---|---|---|---|
| [CWRU](https://engineering.case.edu/bearingdatacenter) | 40 drive-end recordings; normal, inner-race, ball and outer-race faults of three sizes, at four loads | 10 | P1, P2 (hold out a load), P3 (hold out a fault size, i.e. the physical bearing) |
| [Paderborn KAt](https://mb.uni-paderborn.de/kat/datacenter) | 32 bearings (6 healthy, 12 artificial damage, 14 real damage) under four operating conditions | 3 | P1, P2 (hold out a condition), P3 (hold out bearings), P4 (artificial → real damage) |

Preprocessing is the same for both datasets:
- resample to 12 kHz;
- one zero-phase 5 kHz low-pass FIR filter;
- cut into 1024-sample windows (85.3 ms).

The common filter matters. Without it, a recorder artefact above 5.5 kHz that appears only in the CWRU fault files
separates normal from faulty data on its own.

The datasets are not redistributed here. The scripts below download them and rebuild identical windows and splits.

## Repository structure

```
TinyML-Pareto/
├── ml/                 data preparation, splits, features, training, export, statistics, cascade
├── configs/            one YAML per model configuration
├── models/             registry.csv and the exported models (.tflite, emlearn headers)
├── handoff/            class map, feature spec, normalisation constants, test vectors (ML -> firmware)
├── splits/             split definitions per protocol (README.md lists sizes)
├── firmware/
│   ├── bench/          benchmark firmware for the Nano 33 BLE (serial protocol, front ends, TFLM, emlearn)
│   ├── patches/        Chirale TFLM int8 patch (per-channel FULLY_CONNECTED, MEAN)
│   └── VERSIONS.md     pinned toolchain; every byte and microsecond was measured with these versions
├── logger/             ESP32 INA219 logger firmware
├── hardware/energy_rig KiCad project, BOM and wiring of the energy rig
├── tools/              board wrapper (dut.py), campaign runner (measure.py), bundling and flashing,
│                       rig pre-flight, virtual Cortex-M4 (vmcu/), fixed-point front ends (fxfe/), Paderborn runner (pu/)
├── results/            script-written outputs only: cwru/, pu/ (same layout), vmcu/, vrig/, figs/
├── paper/latex/        the paper (IEEEtran); scripts/make_numbers.py and make_figs.py generate every number and figure
├── docs/               website (model selector), pre-registration, rig bring-up, related-work notes
├── tests/              host-side tests (pytest), including the firmware core compiled for the PC
└── CONTRACT.md         interfaces between workstreams: formats, serial protocol, sync pin
```

The index of every result file is [`results/README.md`](results/README.md).

## Getting started

### 1. Environment

TensorFlow 2.18 supports Python 3.9–3.12. [uv](https://docs.astral.sh/uv/) provides Python 3.11 even where the system
Python is newer.

```bash
git clone https://github.com/agnibha11/TinyML-Pareto.git && cd TinyML-Pareto
curl -LsSf https://astral.sh/uv/install.sh | sh                  # once, then open a new terminal
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt                          # exact environment (requirements.txt: direct deps)
export TF_USE_LEGACY_KERAS=1                                      # needed for quantization-aware training

python ml/env_smoke_test.py                                       # ~1 min; must end with "ENV OK"
python -m pytest tests/                                           # host tools against a simulated board
```

### 2. Data and model training (host only, no hardware)

```bash
python ml/prepare_data.py                 # downloads the 40 CWRU files, writes data/processed/
python ml/prepare_data.py --check         # verifies counts against results/cwru/data/data_counts.csv
python ml/splits.py                       # P1-P3 splits with leakage assertions
python ml/features.py                     # R1-R4 for every window
python ml/train.py --families dt rf --seeds 0 1 2 3 4
python ml/train.py --families mlp cnn --seeds 0 1 2 3 4 --shard 0/2 &   # two shards, one per core
python ml/train.py --families mlp cnn --seeds 0 1 2 3 4 --shard 1/2
python ml/export.py                       # models/, registry.csv, handoff/ constants and test vectors
python ml/stats.py                        # summaries, Pareto fronts, hypervolume, Kendall tau, figures
```

Neural-network scores come from the exported `.tflite` files run in the TFLite interpreter. Random-forest scores use
the deployed emlearn rule (hard majority vote). Host accuracy is therefore exactly what the board computes.

If the CWRU server blocks the download, place the 40 `.mat` files in `data/raw/` by hand (`97.mat` … `237.mat`).
Alternatively, use the `srigas/cwru_bearing_numpy` repackaging:
`python ml/prepare_data.py --source npz --npz-dir <clone>/Data`.

**Paderborn.** One command downloads the 32 archives (5.4 GB), prepares the data and trains every model. It resumes
after interruption and uses an NVIDIA GPU for the CNNs when one is available:

```bash
sudo apt install libarchive-tools          # RAR extractor
python tools/pu/run_pu.py                  # download -> prepare -> features -> splits -> train
python tools/pu/run_pu.py --status         # progress, from another terminal
```

For an NVIDIA GPU, only the driver is needed (`nvidia-smi` must list the card), plus
`uv pip install "tensorflow[and-cuda]==2.18.1"`. TensorFlow then brings its own CUDA 12 and cuDNN 9. Without a GPU,
the CNNs train on the CPU, several times slower. See [`tools/pu/README.md`](tools/pu/README.md) for a 10-minute trial
run and the output layout. The same
code serves both datasets, selected with `TINYML_DATASET=cwru|pu`.

### 3. Firmware and on-board measurement

The toolchain is pinned in [`firmware/VERSIONS.md`](firmware/VERSIONS.md):
- arduino-cli 1.1.1;
- cores `arduino:mbed_nano@4.6.0` and `esp32:esp32@3.3.12`;
- libraries Chirale_TensorFlowLite 2.0.0 (with the int8 patch), Arduino_CMSIS-DSP 5.7.0 and emlearn 0.23.2.

```bash
python tools/chirale_lib.py apply           # apply the int8 patch to the installed TFLM library
python tools/build_flash.py <bundle> --port /dev/ttyACM0   # build and flash one model bundle (git-hash stamped)
python tools/dut.py /dev/ttyACM0 PING       # board check
python tools/measure.py --dry-run           # full campaign against a simulated board and logger
```

A campaign runs VERIFY before any energy window. It rejects and repeats a window if:
- the logger and board durations differ by more than 0.1 %;
- the INA219 overflows;
- the record is incomplete.

Rows are appended to `results/<dataset>/hardware/hw_measurements.csv`, and no row is ever edited by hand.

### 4. Virtual Cortex-M4 (optional)

[`tools/vmcu/`](tools/vmcu/) compiles the deployable code for Cortex-M4F and runs it in QEMU with an
instruction-counting plugin and a cycle model. It gives pre-hardware latency, memory and feature-parity checks.

### 5. Regenerate the paper and the website

```bash
python paper/latex/scripts/make_numbers.py  # every \Num macro in numbers.tex, from results/
python paper/latex/scripts/make_figs.py     # figure data and figures
python tools/make_selector.py               # docs/index.html (the model selector)
```

The paper in [`paper/latex/`](paper/latex/) compiles on Overleaf; upload the folder as is. No number in `main.tex` is
typed by hand.

## Model selector

The [**interactive model selector**](https://agnibha11.github.io/TinyML-Pareto/) turns the measurements into a
deployment decision:
1. Pick a dataset and the evaluation protocol to trust.
2. Give a RAM and flash budget, an inference rate, a battery and a target lifetime.

It removes every model that cannot meet the budget and recommends the most accurate one left. It also shows where a
window's energy goes, the Pareto front, what the pre-hardware estimate would have chosen, and the self-calibrating
gate. You can share a setup as a link and download the table as CSV.

## Reproducibility

- **Every number is script-generated.** `results/` holds only script-written files, and the paper reads all of its
  numbers from `numbers.tex`, which `make_numbers.py` generates from `results/`.
- **Pinned environment.**
  - `requirements-lock.txt` fixes the Python environment.
  - `firmware/VERSIONS.md` fixes the compiler, cores and libraries.
  - Each firmware image reports its git hash, and every measurement row stores it.
- **Raw data released.** All energy windows, rejected ones included, are in `results/*/hardware/`, together with the
  session logs, firmware build records and board verification results.
- **Pre-registration.** The monitor evaluation followed a protocol committed before measurement. Two of its prediction
  tests failed, and both stay reported in the paper.

**Limitations.**
- Energies are measured at the 5 V USB input of a single board.
- The shunt was calibrated without a precision multimeter.
- CWRU has one bearing per class, so its P3 normal class is split by load.
- Costs come from one deployed instance per architecture.

## Team

Course project for **EEE G513**, BITS Pilani, K K Birla Goa Campus. The work was split into three workstreams; their
interfaces are fixed in [`CONTRACT.md`](CONTRACT.md).

| Member | Workstream |
|---|---|
| **Agnibha Sarkar** | Machine learning and data: datasets, splits, features, training, export, host statistics |
| **Abhinav Yadaram** | Embedded firmware: benchmark firmware, serial protocol, bundling and flashing |
| **Hridayesh Kundu** | Measurement and paper: energy rig, ESP32 logger, measurement campaign, analysis, paper |

## Citation

If you use the framework, the energy rig or the measurements, please cite:

```bibtex
@misc{truejoule2026,
  title        = {{TrueJoule}: Verified, Leakage-Free {TinyML} for Self-Calibrating Bearing Fault Monitoring},
  author       = {Sarkar, Agnibha and Yadaram, Abhinav and Kundu, Hridayesh},
  year         = {2026},
  howpublished = {\url{https://github.com/agnibha11/TinyML-Pareto}}
}
```

## Acknowledgements

We thank the Case Western Reserve University Bearing Data Center and the KAt-DataCenter of Paderborn University
(Lessmeier et al., PHM Europe 2016) for making their datasets available. The board software builds on
[TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro), [CMSIS-NN and CMSIS-DSP](https://github.com/ARM-software),
[emlearn](https://github.com/emlearn/emlearn) and the
[Chirale_TensorFlowLite](https://github.com/spaziochirale/Chirale_TensorFlowLite) Arduino port.

## License

Released under the [MIT License](LICENSE).
