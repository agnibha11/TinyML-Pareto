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
[**Results**](results/)

**Agnibha Sarkar · Abhinav Yadaram · Hridayesh Kundu**

<sub>A manuscript describing this work is in preparation. The code, rig design and all measurement data are
released here.</sub>

</div>

---

## Abstract

Battery-powered vibration sensors that diagnose bearing faults on their own microcontroller could bring predictive
maintenance to machines that will never be wired to a server. Whether such a sensor can be trusted rests on two
quantities that deployments rarely establish: its accuracy on bearings it has never seen, and the energy its board
actually draws. **TrueJoule** is a verified-deployment framework for TinyML condition monitors. It couples a
leakage-controlled evaluation ladder, bit-exact verification of the board against the host and a low-cost
GPIO-framed energy rig, and uses them to build a self-calibrating detect-then-diagnose monitor.

We applied TrueJoule to 80 deployable tree, forest, MLP and fp32/int8 CNN classifiers per dataset on an Arduino Nano
33 BLE, with the CWRU and Paderborn bearing datasets, and recorded 15,108 energy windows over three repeats with a
median repeat-to-repeat spread of 0.17 %. The main findings:
- Holding out whole bearings reverses the model ranking (Kendall τ = −0.21 on CWRU), and only 2 of the 9 models on
  the leaky Pareto front remain on the bearing-disjoint front.
- The feature front end, not the classifier, accounts for 99.8 % of a decision tree's energy.
- Chip-level energy estimates are off by 0.31–5.35× even though they rank the models almost perfectly.
- Board verification exposed a silent int8 kernel fault that no energy reading reveals.
- The monitor re-fits its wake-up gate on the device from 1.4 s of healthy vibration. In a pre-registered
  evaluation, this cut false alarms at an unseen load from 1.00 to 0.023 and the energy per window 4.7×.

---

## Contents

1. [Overview](#overview)
2. [Background and motivation](#background-and-motivation)
3. [Research questions](#research-questions)
4. [Contributions](#contributions)
5. [Key results](#key-results)
6. [The TrueJoule framework](#the-truejoule-framework)
7. [Results in detail](#results-in-detail)
8. [Related work](#related-work)
9. [Hardware and firmware](#hardware-and-firmware)
10. [Datasets](#datasets)
11. [Repository structure](#repository-structure)
12. [Getting started](#getting-started)
13. [Model selector](#model-selector)
14. [Reproducibility and limitations](#reproducibility-and-limitations)
15. [Future work](#future-work)
16. [Glossary](#glossary)
17. [Team](#team) · [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

## Overview

**TrueJoule** is a verified-deployment framework for TinyML condition monitors. Its rule is simple: a number may
inform a design decision only if three things hold:

- it was **measured on the board**;
- it comes from outputs **verified bit for bit against the host**;
- it was **confirmed on the strictest evaluation protocol**.

The framework has four parts:
- a leakage-controlled **evaluation ladder**;
- a bit-exact **board verification gate**;
- a low-cost, GPIO-framed **INA219/ESP32 energy rig**;
- a **self-calibrating detect-then-diagnose monitor**, designed only from numbers that passed the first three.

We applied it to tree, random-forest, MLP and fp32/int8 CNN classifiers on an **Arduino Nano 33 BLE** (nRF52840,
Cortex-M4F at 64 MHz). The models were trained on two public bearing datasets, **CWRU** and **Paderborn**. The rule
changed the design at every step:
- the best model differs between evaluation protocols;
- most of the energy sits in a different place than expected;
- a silent firmware fault appeared that no energy reading reveals;
- the wake-up gate only works once it calibrates itself on the installed machine.

This repository contains the complete study:
- data preparation and leakage-controlled splits;
- training and export of 88 model configurations;
- the benchmark firmware and the logger firmware;
- the KiCad design of the energy rig;
- every raw measurement window;
- the scripts that generate each number, figure and table in the paper and on the website.

## Background and motivation

**Why bearings.** Rolling-element bearings are among the most common causes of failure in rotating machines. Their
damage shows up in the vibration spectrum weeks before a breakdown: a crack on the inner race, the outer race or a
rolling ball produces impacts at characteristic frequencies that depend on the bearing geometry and the shaft speed.
Vibration analysis is therefore the standard way to catch bearing faults early.

**Why on the sensor.** The machines that would gain most from this, the pumps, fans and conveyors of small plants,
are rarely instrumented, because cabling and cloud analytics cost more than the machine. A vibration sensor that
diagnoses faults on its own microcontroller and runs for years on a battery changes that equation. TinyML, machine
learning on microcontrollers with kilobytes of memory and milliwatts of power, has made such sensors technically
feasible. What it has not yet made them is *predictable*.

**Why that is hard.** A maintenance engineer can rely on an unattended monitor only if its behaviour after
installation can be predicted before it is mounted. Four properties decide that, and common practice establishes
none of them:

| Property | What it requires | What deployments usually do |
|---|---|---|
| **Generalization** | Accuracy holds on a bearing the model has never seen | Random window splits. Overlapping windows of one recording land in both training and test sets: on CWRU, 98.1 % of random-split test windows share samples with a training window. |
| **Energy** | The battery budget rests on what the board draws | Datasheet current × estimated latency |
| **Fidelity** | The board computes what the host computed | Host-side accuracy only, so the deployed firmware is never checked |
| **Adaptation** | The node adjusts to its machine without labelled fault data | A gate trained once at the factory |

As a result, the choice between a tree, an MLP and a CNN, and the decision to add a wake-up stage, are usually made
on numbers that do not describe the node that is finally installed. TrueJoule turns each of the four properties into a
measured quantity before it may influence a design choice.

## Research questions

The study is organised around four questions, one per property:

| | Question | Where it is answered |
|---|---|---|
| **RQ1** | Does the accuracy–energy–memory Pareto front, and the choice of model family, survive when evaluation leakage is removed step by step? | [Which models survive the evaluation ladder](#which-models-survive-the-evaluation-ladder) |
| **RQ2** | Where does the energy of one on-device decision actually go: the feature front end or the classifier? | [Where the energy of a decision goes](#where-the-energy-of-a-decision-goes) |
| **RQ3** | How well do chip-level estimates (cycle model × datasheet power) predict measured energy, and do they place models correctly on the Pareto front? | [Why the energy must be measured](#why-the-energy-must-be-measured) |
| **RQ4** | Can a cheap wake-up gate adapt to the installed machine without fault data, and does the resulting two-stage monitor save energy on the board? | [The self-calibrating monitor on the board](#the-self-calibrating-monitor-on-the-board) |

Board verification runs through all four: none of these questions has a meaningful answer if the board does not
compute what the host computed.

## Contributions

1. **The TrueJoule framework.** A leakage-controlled evaluation ladder with a rank- and hypervolume-based test of
   whether a design decision survives it, a bit-exact board verification gate, and an open INA219/ESP32 energy rig
   that separates front-end and inference energy at a median repeat spread of 0.17 %.
2. **A self-calibrating detect-then-diagnose monitor.** Its integer wake-up gate re-fits its model of the healthy
   machine on the device from 1.4 s of vibration. It was evaluated on the board under a pre-registered protocol on two
   datasets.
3. **A measured accuracy–energy–memory frontier** of decision-tree, random-forest, MLP and fp32/int8 CNN models on
   CWRU and Paderborn. It shows which conclusions survive bearing-disjoint evaluation, where the energy of a decision
   is spent, and why chip-level estimates misplace models on the front.
4. **Deployment faults that only verification or measurement revealed**, including an int8 kernel fault in the
   Arduino TensorFlow Lite Micro port and its fix, condensed into five design guidelines.
5. **An open release**: firmware, rig design, all 15,108 raw energy windows and the scripts that regenerate every
   number and figure, plus an interactive [model selector](https://agnibha11.github.io/TinyML-Pareto/).

## Key results

| Finding | CWRU | Paderborn |
|---|---|---|
| Models deployed, verified and measured on the board | 80 | 80 |
| Energy windows recorded (62 sessions, 3 repeats on different days) | 15,108 in total, 13 rejected and re-measured | |
| Median repeat-to-repeat spread of end-to-end energy | 0.17 % | 0.14 % |
| Kendall τ of the model ranking, leaky (P1) vs. bearing-disjoint (P3) | −0.21 | 0.15 |
| P1 Pareto-front models still on the P3 front | 2 of 9 | 6 of 15 |
| Best model on unseen bearings (P3) | `rf-r4-t25d6-fp32`: F1 0.742 at 90.1 µJ | `mlp-r4-h32-fp32`: F1 0.599 at 93.3 µJ |
| Share of a decision's energy in the feature front end (trees / forests / MLPs) | 99.8 % / 98.3 % / 82.3 % | |
| Chip-level estimate vs. measured energy | 0.31–5.35× off (rank order kept, ρ = 0.997) | |
| Front-end saving from a float-only `log10` (R3 features) | 3.17× (157 → 49.3 µJ) | 3.14× |
| Self-calibrating gate: false-alarm rate at an unseen load | 1.00 → 0.023 (from 1.4 s of healthy data) | |
| Energy per window: full monitor vs. diagnosis model alone | 4.7× lower | 1.7× lower (gate chosen after the study) |

**The five lessons:**

1. **Leaky evaluation picks the wrong model.**
   - Random window splits favour a CNN (F1 1.000 on CWRU P1).
   - On unseen bearings, a random forest on envelope features wins, using 44 to 4,729 times less energy than the
     CNNs.
2. **The front end, not the classifier, holds the energy.**
   - The front end takes 98–99.8 % of the energy of a tree or forest decision.
   - Replacing newlib's double-precision `log10f` (1,343 cycles) with a single-precision version (100 cycles) cut
     the R3 front end threefold and R3 MLPs' end-to-end energy by up to 59 %.
3. **Verification catches what measurement cannot.**
   - An int8 kernel fault in the Arduino TFLM port failed board verification for 29 of 29 int8 models on CWRU and
     28 of 29 on Paderborn, while every energy reading looked normal.
4. **Estimates rank models but don't predict their energy.**
   - The pre-hardware estimate kept the measured rank order (Spearman 0.997) but was off by up to 5.35×.
   - Rebuilding the firmware image alone can move an unchanged front end by up to 20 %.
5. **A wake-up gate must calibrate on the installed machine.**
   - Factory gates raised an alarm on every healthy window at an unseen load.
   - The on-device re-fit makes the two-stage monitor 4.7× cheaper than running the diagnosis model on every window.

<div align="center">
<img src="paper/latex/figs/fig_pareto.svg" width="88%" alt="Macro-F1 against measured end-to-end energy on the leaky (P1) and bearing-disjoint (P3) protocols">
<br><sub><b>Figure 1.</b> Macro-F1 against measured end-to-end energy for the 80 deployed CWRU models, on the leaky
(P1) and bearing-disjoint (P3) protocols. Large markers and the step line form the Pareto front, and faint markers are
dominated models. No CNN is Pareto-optimal on either protocol.</sub>
</div>

## The TrueJoule framework

The pipeline has five stages:
1. Data enter the evaluation ladder.
2. Every candidate in the design space is trained and exported.
3. Each candidate is deployed and verified on the board.
4. Each verified candidate is measured.
5. The monitor is designed only from measured Pareto fronts that survive the ladder.

### 1. Evaluation ladder

Each dataset is evaluated on protocols of increasing strictness. Every protocol runs with five seeds, and the P2–P4
test sets contain only non-overlapping windows.

| Rung | Holds out | CWRU | Paderborn |
|---|---|---|---|
| **P1** | nothing: random window split (leaky) | ✓ | ✓ |
| **P2** | whole recordings | one load (4 folds) | one operating condition (4 folds) |
| **P3** | whole physical bearings | one fault size (3 folds), the only way to hold out a bearing on CWRU | a quarter of the bearings of each class (4 folds) |
| **P4** | damage type | — | train on artificial damage, test on real damage |

A design conclusion is accepted only if it survives the ladder. This is tested in three ways:
- **Rank agreement:** Kendall τ of the models' macro-F1 between rungs.
- **Front survival:** whether Pareto-optimal models stay Pareto-optimal from P1 to P3.
- **Family hypervolume:** the hypervolume of each model family on (1 − F1, log₁₀ energy, log₁₀ flash), normalized per
  protocol.

### 2. Design space

**Input representations.** Five representations cover the designs used in TinyML condition monitoring. All of them
are computed on the board from a 1024-sample window:

| ID | Representation | Size |
|---|---|---|
| **R0** | normalized raw window (CNN input) | 1024 |
| **R1** | time-domain statistics (RMS, kurtosis, crest factor, …) | 10 |
| **R2** | R1 + log band energies of a Hann-windowed 1024-point FFT (0–5.25 kHz) | 24 |
| **R3** | log magnitude spectrum | 256 |
| **R4** | R1 without its mean + log envelope spectrum of the demodulated 2–5 kHz band, which carries the bearing defect frequencies | 41 |

Removing the mean from R4 is a leakage decision. The mean is the accelerometer's DC offset, and it fingerprints the
recording: one held-out file sits 16.6 σ outside the training range. With the mean, R4 MLPs reach macro-F1 0.339 on
P2; without it, 0.899.

**Model families.** There are 88 model IDs, of which 80 fit the board's 1 MB flash and 256 KB RAM:

| Family | Inputs | Sizes | Precision | Runtime on the board |
|---|---|---|---|---|
| Decision tree (`dt`) | R1, R2, R4 | depth 4, 6, 8, 12 | fp32 | emlearn (C, inline) |
| Random forest (`rf`) | R1, R2, R4 | 5, 10, 25 trees × depth 6, 10 | fp32 | emlearn, hard majority vote |
| MLP (`mlp`) | R2, R3, R4 | 16–128 units, one or two hidden layers | fp32, PTQ int8, QAT int8 | TFLM + CMSIS-NN |
| 1-D CNN (`cnn`) | R0 | 4 widths (×0.25 to ×2) × 2 or 4 blocks | fp32, PTQ int8, QAT int8 | TFLM + CMSIS-NN |

A model ID encodes everything, e.g. `rf-r4-t25d6-fp32` (random forest, R4, 25 trees of depth 6, fp32) or
`cnn-r0-w050d4-int8qat`. Accuracy is the host macro-F1 averaged over folds and seeds:
- neural-network scores come from the exported `.tflite` file run in the TFLite interpreter;
- forest scores use the deployed emlearn rule (hard majority vote, not scikit-learn's probability averaging).

The host therefore scores exactly the function the board computes.

### 3. Verified deployment

Host accuracy describes the board only if the board computes the same function. Before any energy window, the
**VERIFY** gate does the following:
1. It sends 100 test vectors (10 per class) to the board.
2. It compares the board's outputs with the host reference: fp32 must agree within 10⁻⁴; int8 must agree within one
   quantization step and give identical classes.
3. Models that fail are not measured until they are fixed.

The int8 reference is the TFLite reference-kernel output, which TFLM must reproduce bit for bit.

### 4. Energy measurement

Energy is measured in three modes:
- **FRONT:** the feature front end only;
- **RUN:** the classifier on stored features;
- **E2E:** both together.

Each mode covers N calls in a window of at least 10 s, preceded by an IDLE window. The firmware raises its D2 pin for
exactly the measured interval, so the board and the logger time the same window. The dynamic energy per call is

<div align="center">

E = (P̄ − P̄<sub>idle</sub>) · t / N

</div>

with t timed by the logger. A window is rejected and repeated (up to three times) if any of these happens:
- the logger and board durations differ by more than 0.1 %;
- the INA219 overflows;
- the record is incomplete;
- t < 10 s.

Five stored inputs are measured per mode. The whole campaign was repeated three times on different days.

### 5. Self-calibrating detect-then-diagnose monitor

Faults are rare, so the monitor runs a cheap **stage-1 gate** on every window and wakes the **stage-2 diagnosis
model** only on an alarm. For fault prevalence π, the expected energy per window is

<div align="center">

E(π) = E₁ + [π · TPR + (1 − π) · FPR] · E₂

</div>

The gate pays off only if its false-alarm rate is low **on the installed machine**, where no fault data will ever
exist. The TrueJoule gate therefore keeps one factory constant (the ratio of its threshold to the median healthy
distance) and learns the rest on the device:

1. **Calibrate once, at installation.**
   - Read n healthy windows; n = 16 is 1.4 s of vibration.
   - Compute the R1 statistics in exact integer arithmetic on the raw int16 samples.
   - Update the mean and covariance with Welford's algorithm, then store a Cholesky factor of the inverse covariance.
   - Set the threshold to the factory ratio × the median healthy Mahalanobis distance.
2. **Monitor every window.**
   - Score the Mahalanobis distance to the healthy state.
   - If it exceeds the threshold, run the stage-2 model on the window, reusing the gate's R1 features.

The hypotheses, gates, thresholds and analysis of the monitor study were fixed in a
[pre-registered protocol](docs/cascade_preregistration.md), committed before the first cascade window was measured.

## Results in detail

### Which models survive the evaluation ladder

On P1, the most accurate CWRU model is a CNN (`cnn-r0-w050d4-fp32`, F1 1.000 at 5,856 µJ). A forest
(`rf-r2-t5d10-fp32`) comes within 0.01 F1 of it for 103× less energy.

On P3, the best model is a random forest on envelope features (`rf-r4-t25d6-fp32`, F1 0.742 at 90.1 µJ), against
0.594 for the best CNN. The ladder is not a uniform discount, because it reorders the models:
- Only 2 of the 9 CWRU P1-front models remain on the P3 front (6 of 15 on Paderborn).
- Kendall τ between the P1 and P3 rankings is −0.21 on CWRU and 0.15 on Paderborn (−0.07 between P1 and P4).
- The median macro-F1 loss from P1 to P3 is 0.407 on CWRU: smallest for trees (0.281) and largest for CNNs (0.424).

Rankings also don't carry across datasets. τ between the CWRU and Paderborn P3 rankings is 0.09, and the best CWRU P3
model ranks 49th of 80 on Paderborn. Paderborn's family hypervolume ranking moves from DT > MLP > RF > CNN on P1 to
MLP > RF > DT > CNN on P3, where the envelope-feature MLP `mlp-r4-h32-fp32` leads.

**A monitor must therefore be selected on the strictest rung of its own machine's data.** Selecting on P1 would have
shipped a CNN that costs 44–4,729× the cheapest tree.

### Where the energy of a decision goes

Measured cost per family on CWRU (Paderborn energies agree within a few per cent). F1 is the best macro-F1 on P1 / P3:

| Family | Models | E2E energy (µJ) | Latency (ms) | Flash (KB) | F1 CWRU | F1 Paderborn |
|---|---|---|---|---|---|---|
| Decision tree | 12 | 13.7 – 88.8 | 0.64 – 3.9 | 0.24 – 2.1 | 0.989 / 0.719 | 0.921 / 0.519 |
| Random forest | 18 | 14.3 – 90.4 | 0.65 – 4.0 | 2.4 – 48 | 0.997 / 0.742 | 0.939 / 0.573 |
| MLP | 26 | 59.4 – 307 | 2.7 – 14 | 3.2 – 135 | 1.000 / 0.653 | 0.967 / 0.599 |
| CNN | 24 | 607 – 64,757 | 28 – 2,619 | 4.0 – 324 | 1.000 / 0.594 | 0.965 / 0.520 |

For trees and forests the classifier is almost free:
- A tree inference costs 0.089–0.11 µJ and a forest 0.21–1.3 µJ.
- The front end therefore accounts for 99.8 % and 98.3 % of their energy.
- The representation alone sets the energy tier: R1 13.6 µJ, R2 55.9 µJ, R4 86.4 µJ, R3 157 µJ.

MLPs spend 82.3 % of their energy in the front end. CNNs (0.61–65 mJ) spend almost all of theirs in inference.

<div align="center">
<img src="paper/latex/figs/fig_energy.svg" width="70%" alt="Front-end share of energy and front-end energy per representation">
<br><sub><b>Figure 2.</b> (a) Front-end share of measured E2E energy against E2E energy (CWRU). (b) Measured
front-end energy per representation with the newlib <code>log10f</code> and with a float-only logarithm.</sub>
</div>

**One library call made the front end three times more expensive.** The R3 cost traced to the GCC 7 newlib `log10f`,
which computes in double precision in software on the single-precision FPU (1,343 cycles per call). A float-only
logarithm takes 100 cycles, with an error below 5 × 10⁻⁷. The firmware enables it with `FE_FLOAT_LOG`
(`tools/build_flash.py --float-log`). Its effect:

| Front end | Logarithms per window | Energy saved |
|---|---|---|
| R2 | 14 | 11 % |
| R4 | 32 | 17 % |
| R3 | 256 | 68 % (3.17×); up to 59 % of R3 MLPs' end-to-end energy |

The measured time saved matches the cycle count to within about 2 %. R0 and R1 contain no logarithm, yet a single R0
or R1 front end moves by up to 20 % between firmware builds: rebuilding the image changes where code sits in flash,
and with it the time and power of unchanged code. TrueJoule treats the firmware image as a systematic and reports
both builds.

### Why the energy must be measured

Before the board was available, every model had been costed in the usual way: an instruction-accurate emulator, a
Cortex-M4 cycle model and datasheet power ([`tools/vmcu/`](tools/vmcu/)). Against the board, that estimate:
- **orders** the models well (Spearman ρ = 0.997);
- **misses** their energy by 0.31–5.35× (median 2.83×), and the error depends on the family: trees and forests are at
  2.53–3.15×, int8 networks above that, and fp32 CNNs below 1×;
- **misses latency** by 0.13–2.48×. The largest CNN was predicted at 20.9 s per inference and takes 2.62 s.
- **changes the front:** with estimated energy, 3 models change Pareto status on the CWRU P3 front and 9 on the
  Paderborn P3 front. No single correction factor repairs this.

<div align="center">
<img src="paper/latex/figs/fig_est.svg" width="70%" alt="Measured against estimated energy, and the ratio per family">
<br><sub><b>Figure 3.</b> (a) Measured against chip-level estimated E2E energy (CWRU). (b) Measured/estimated ratio
per family for energy and latency.</sub>
</div>

### What verification caught

| Pitfall | Effect | Found by |
|---|---|---|
| Per-channel int8 dense layers handled with one multiplier in the Arduino TFLM port | wrong int8 outputs, class agreement as low as 63 %, energy unchanged | VERIFY |
| int8 MEAN (global average pooling) rounding | 1 LSB off in 3–6 % of pooled values | layer-wise VERIFY |
| newlib `log10f` in double precision | R3 front end 3.17× too costly | estimate audit |
| Firmware image layout | same front end moves up to ±20 % | repeated builds |
| Random-forest soft vs. hard voting | host and board predictions differ | emulator VERIFY |

The most consequential fault is silent. On the unpatched library, VERIFY passed every fp32 network and tree, but it
failed 29 of 29 int8 models on CWRU and 28 of 29 on Paderborn. The energy campaign could never have noticed. Patched
and unpatched int8 energies differ by a factor of only 0.972–1.014, because the fault changes the arithmetic, not
the amount of work.

A two-file patch ([`firmware/patches/`](firmware/patches/), applied with `tools/chirale_lib.py`) fixes both int8
issues. After it, 50 of 50 TFLM models pass on both datasets with bit-exact int8 outputs. Without the VERIFY gate, a
measurement study would have reported correct costs for incorrect models.

### The self-calibrating monitor on the board

We compared six stage-1 gates, all on integer R1 features and over three repeats per dataset:

| Gate | Design |
|---|---|
| G1 | depth-limited decision tree |
| G2, G3 | factory-fitted, healthy-only Mahalanobis gates |
| G4 | G1 or G2, alarm only if confirmed on two consecutive windows |
| **G5** | **self-calibrating Mahalanobis gate (TrueJoule)** |
| G6 | G5 on R1 plus band features (chosen after the study, reported as such) |

**Fidelity.**
- All 1,046 CWRU and 1,342 Paderborn board alarms agreed with the host, including after on-device calibration.
- A gate decision costs 7.7–9.8 µJ per window.

**CWRU.**
- At the unseen load of the deployed split, the factory healthy-only gates raise an alarm on every healthy window
  (FPR 1.00), and the tree gate on 42 % of them.
- After re-fitting on 1.4 s of healthy vibration, G5 reaches FPR 0.023 at TPR 0.999. Across all P2 folds, FPR falls
  from 0.26 to 0.075.
- At 1 % fault prevalence, the monitor spends 12.3 µJ per window against 58.0 µJ for the diagnosis model alone, a
  4.7× reduction.
- The one-time calibration is repaid after about 8 windows.

**Paderborn.**
- The pre-registered gate selection failed: every candidate with TPR ≥ 0.98 had FPR 1.0. The cascade therefore cost
  102 µJ against 93 µJ for the model alone.
- G6 gives FPR 0.012 on P3 and 0.016 on the held-out P4, at 54.2 µJ per window (1.7× lower).

**Failed predictions.** Two pre-registered prediction tests failed, and both stay reported in the paper:
- the additivity of gate and model energy;
- the prediction of stream energy within 3 %.

The additivity failures and the CWRU stream failures trace to the firmware-image systematic described above. The
remaining Paderborn stream overhead is attributed, untested, to reading stream windows from flash.

**Lifetime.** Duty-cycled at one window per second, monitoring adds only 0.066 J/h (CWRU) and 0.244 J/h (Paderborn)
to a board that idles at about 68 J/h. With this monitor, the node's lifetime is set by its sleep power, not by
diagnosis.

<div align="center">
<img src="paper/latex/figs/fig_cascade.svg" width="70%" alt="Gate energy and false-alarm rate, and monitor energy per window">
<br><sub><b>Figure 4.</b> (a) Measured stage-1 energy and false-alarm rate at the unseen load for the CWRU gates. (b)
Energy per window at 1 % fault prevalence; dashed line: stage-2 model alone.</sub>
</div>

### Design guidelines

1. **Select on the strictest rung of the ladder for the target dataset.** On unseen bearings, a forest on R2/R4
   features (CWRU, 90.1 µJ per decision) or an envelope-feature MLP (Paderborn, 93.3 µJ) dominates.
2. **Optimize the front end before the classifier.** It holds most of the energy, and one C-library call changed it
   threefold.
3. **Verify outputs on the board before measuring**, especially for int8 models.
4. **Treat estimates as rankings, not budgets**, and treat the firmware image as a systematic.
5. **Calibrate the wake-up gate on the installed machine.** A factory gate can cost more than no gate at all.

## Related work

TrueJoule draws on four strands of prior work.

- **Leakage-aware evaluation in vibration diagnosis.** Hendriks et al. (2022) showed that CWRU accuracy falls from
  about 95 % to about 53 % for the best CNN when fault sizes, rather than loads, are held out. Vieira et al. (2026)
  proposed bearing-wise splits for four datasets and found that random forests beat CNNs on CWRU but not on
  Paderborn. These studies run on workstations and do not consider what a model costs on a sensor.
- **TinyML condition monitoring.** Deployed systems typically build one network for one board, evaluate it on random
  or file-level splits, and cost it from a datasheet or a single power measurement. Reviews of the field name
  energy-aware model selection as an open problem for maintenance applications.
- **Energy measurement on microcontrollers.** MLPerf Tiny fixed the measurement-window rules that TrueJoule follows.
  Jain et al. (2025) built measured Pareto fronts across Cortex-M cores, and Bartoli et al. (2025) showed that
  pre-processing dominates keyword spotting. Both work on image and audio neural networks; neither covers vibration,
  trees or leakage-free splits.
- **Adaptive and cascaded inference.** Hierarchical inference and early-exit networks reduce average cost by running
  a cheap stage first, and on-device learning adapts models after deployment. TrueJoule's monitor combines these
  ideas in a narrow form: a gate whose only adaptation is a closed-form re-fit of its healthy-state statistics, cheap
  enough to run once at installation, measured on the board together with the diagnosis stage it wakes.

How TrueJoule compares with the closest systems (✓ present, ◐ partial, ✗ absent or not reported; FE = front-end
energy reported separately; Gate = detect-then-diagnose stage measured on the device):

| Work | Data | Platform | Split protocol | Energy | FE | Families | Board check | Gate |
|---|---|---|---|---|---|---|---|---|
| Hendriks et al. 2022 | CWRU | GPU | fault-size disjoint | ✗ | ✗ | CNN | ✗ | ✗ |
| Vieira et al. 2026 | CWRU, PU, +2 | GPU | bearing-wise | ✗ | ✗ | RF, SVM, CNN | ✗ | ✗ |
| WhisperNet (Shoba et al. 2026) | CWRU | STM32H7 | not stated | Joulescope, 1 model | ✗ | CNN | ✗ | ✗ |
| Banerjee et al. 2026 | own motor | ESP32-C3 | file-contiguous | datasheet | ✗ | CNN | ✗ | ✗ |
| El Boughardini et al. 2026 | 6 public | Teensy 4.1 | run-level group CV | Joulescope, 1 model | ✗ | CNN | ✗ | ✗ |
| Gupta et al. 2026 | CWRU | ESP32-S3 | n/a (dataset) | INA219, NNs | ✗ | MLP, CNN | ✗ | ✗ |
| LOPdM (Chen et al. 2023) | own rig | ESP32 | 5-fold CV | oscilloscope | ◐ | NN | ✗ | ✗ |
| Muthumala et al. 2024 | acoustic emission | Nano 33 BLE | random | datasheet | ✓ | MLP | ✗ | ✗ |
| Jain et al. 2025 | MLPerf Tiny | M0+/M4/M7 | benchmark | PPK | ✗ | NN | ✗ | ✗ |
| **TrueJoule** | **CWRU, PU** | **Nano 33 BLE** | **window / recording / bearing** | **INA219, 80 models** | **✓** | **DT, RF, MLP, CNN** | **bit-exact** | **measured** |

Full references are in [`paper/latex/references.bib`](paper/latex/references.bib).

## Hardware and firmware

### Energy rig

<div align="center">
<img src="hardware/energy_rig/preview/tinyml_energy_rig_preview.png" width="85%" alt="Schematic of the INA219/ESP32 energy rig">
<br><sub><b>Figure 5.</b> Schematic of the energy rig as built (KiCad). The Nano's USB VBUS line passes the INA219
shunt, and the ESP32 logs power over windows framed by the Nano's D2 pin.</sub>
</div>

| Component | Role |
|---|---|
| Arduino Nano 33 BLE (nRF52840, Cortex-M4F, 64 MHz) | device under test; runs `firmware/bench`; clocked from its crystal, because the default RC oscillator ran 0.77 % fast |
| INA219 module, on-board R100 shunt | bus voltage and shunt current at the Nano's 5 V USB input, read at about 1 kHz over I²C |
| ESP32 NodeMCU-32S | logger (`logger/`): integrates power over each window and timestamps it |
| 100 Ω + 100 kΩ | sync line: Nano D2 → 100 Ω → ESP32 IO4 with a 100 kΩ pull-down and a 100 ms glitch filter |
| 1 kΩ and 100 Ω, ±1 % | calibration loads for the shunt |

**How the measurement works.**
- **Power path:** the laptop powers the Nano through a USB cable whose VBUS wire is cut and routed through the shunt.
  The data lines carry the commands and the VERIFY transfers.
- **Calibration:** the shunt was calibrated against the ±1 % resistors to an effective 0.1139 Ω. The residual ±1.2 %
  uncertainty scales every energy equally, so it leaves every comparison unchanged.
- **Idle power:** 18.78 mW, with a 5th–95th percentile range of 18.55–18.88 mW.
- **What is included:** energy is measured at the USB input, so it includes the board's regulator and clock tree.
  That is the energy a board-level designer pays.

More detail:
- [`hardware/energy_rig/`](hardware/energy_rig/): KiCad project, bill of materials and wiring;
- [`docs/energy_rig_bringup.md`](docs/energy_rig_bringup.md): the bring-up and calibration log.

### Benchmark firmware

The bench firmware (`firmware/bench/`) holds a **bundle** of models, chosen at build time by `tools/build_flash.py`.
It contains:
- the C front ends (R0–R4) on CMSIS-DSP;
- emlearn trees and forests;
- a TFLM runtime with an explicit five-operator resolver (`CONV_2D`, `FULLY_CONNECTED`, `MAX_POOL_2D`, `MEAN`,
  `SOFTMAX`).

Every image reports the git hash it was built from, and every measurement row stores that hash.

The host drives the board over a line-based serial protocol. The board never prints unless it is replying:

| Command | Action |
|---|---|
| `PING` | report the firmware hash and the number of models |
| `LIST`, `SEL <k>` | list the models in the bundle; set up model k |
| `INPUT <j>` | select one of five stored input windows |
| `IDLE <ms>` | idle window with D2 high (the idle-power reference) |
| `FRONT <N>`, `RUN <N>`, `E2E <N>` | N front-end calls, inferences, or both, inside one D2-framed window |
| `LAT [reps]` | cycle-accurate latency with the DWT counter |
| `VERIFY` | receive 100 test vectors and return the outputs for comparison with the host |

The firmware core also compiles for the PC (`firmware/tests/host_sim`), so the host tools and the protocol are tested
without a board.

## Datasets

| Dataset | Content | Classes | Protocols |
|---|---|---|---|
| [CWRU](https://engineering.case.edu/bearingdatacenter) | 40 drive-end recordings: normal, inner-race, ball and outer-race faults of three sizes at four loads, one physical bearing per class | 10 | P1, P2, P3 |
| [Paderborn KAt](https://mb.uni-paderborn.de/kat/datacenter) | 32 bearings (6 healthy, 12 with artificial and 14 with real damage from accelerated lifetime tests) under four operating conditions | 3 (healthy, inner race, outer race) | P1, P2, P3, P4 |

Preprocessing is the same for both datasets:
- resample to 12 kHz;
- apply one zero-phase 5 kHz low-pass FIR filter;
- cut into 1024-sample windows (85.3 ms).

The common filter matters. Without it, energy above 5.5 kHz that appears only in the CWRU fault files (an artefact of
the recorder's anti-alias roll-off) separates normal from faulty data on its own.

The deployed instances were trained on CWRU P2 fold 0 and Paderborn P3 fold 0. The datasets are not redistributed
here; the scripts below download them and rebuild identical windows and splits.

## Repository structure

```
TinyML-Pareto/
├── ml/                 data preparation, splits, features, training, export, statistics, cascade design
├── configs/            one YAML per model configuration
├── models/             registry.csv and the exported models (.tflite, emlearn headers)
├── handoff/            frozen artefacts shared by training and firmware: class map, feature specification,
│                       normalization constants, gate parameters and verification test vectors
├── splits/             split definitions per protocol (README.md lists the sizes)
├── firmware/
│   ├── bench/          benchmark firmware for the Nano 33 BLE: serial protocol, front ends, TFLM, emlearn, cascade
│   ├── patches/        int8 patch for the Chirale TFLM library (per-channel FULLY_CONNECTED, MEAN)
│   ├── tests/          PC build of the firmware core for host-side tests
│   └── VERSIONS.md     pinned toolchain: every byte and microsecond was measured with these versions
├── logger/             ESP32 INA219 logger firmware
├── hardware/energy_rig KiCad project, BOM and wiring of the energy rig
├── tools/              board wrapper (dut.py), campaign runner (measure.py), board verification, bundling and
│                       flashing, rig pre-flight, virtual Cortex-M4 (vmcu/), fixed-point front ends (fxfe/),
│                       Paderborn runner (pu/), website builder (make_selector.py)
├── results/            script-written outputs only: cwru/ and pu/ (same layout), vmcu/, vrig/, figs/
├── paper/latex/        the paper (IEEEtran); scripts/ generate every number and figure from results/
├── docs/               website (model selector), monitor pre-registration, energy-rig bring-up log
└── tests/              host-side tests (pytest)
```

[`results/README.md`](results/README.md) indexes every result file and the script that writes it.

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

### 2. Data and model training (host only, no hardware needed)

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
python ml/cascade.py                      # detect-then-diagnose gate design on the host
```

If the CWRU server blocks the download, place the 40 `.mat` files in `data/raw/` by hand (`97.mat` … `237.mat`).
Alternatively, use the `srigas/cwru_bearing_numpy` repackaging:
`python ml/prepare_data.py --source npz --npz-dir <clone>/Data`.

**Paderborn.** One command downloads the 32 archives (5.4 GB), prepares the data and trains every model. If it is
interrupted, it resumes where it stopped.

```bash
sudo apt install libarchive-tools          # RAR extractor
python tools/pu/run_pu.py                  # download -> prepare -> features -> splits -> train
python tools/pu/run_pu.py --status         # progress, from another terminal
```

For an NVIDIA GPU, only the driver is needed (`nvidia-smi` must list the card), plus
`uv pip install "tensorflow[and-cuda]==2.18.1"`. TensorFlow then brings its own CUDA 12 and cuDNN 9. Without a GPU,
the CNNs train on the CPU, several times slower. See [`tools/pu/README.md`](tools/pu/README.md) for a 10-minute trial
run and the output layout. The same code serves both datasets, selected with `TINYML_DATASET=cwru|pu`.

### 3. Firmware and on-board measurement

The toolchain is pinned in [`firmware/VERSIONS.md`](firmware/VERSIONS.md):
- arduino-cli 1.1.1;
- cores `arduino:mbed_nano@4.6.0` and `esp32:esp32@3.3.12`;
- libraries Chirale_TensorFlowLite 2.0.0 (with the int8 patch), Arduino_CMSIS-DSP 5.7.0 and emlearn 0.23.2.

```bash
python tools/chirale_lib.py apply                         # apply the int8 patch to the installed TFLM library
python tools/build_flash.py <bundle> --port /dev/ttyACM0  # build and flash one model bundle (git-hash stamped)
python tools/dut.py /dev/ttyACM0 PING                     # board check
python tools/measure.py --dry-run                         # full campaign against a simulated board and logger
```

A campaign runs VERIFY before any energy window. It appends every window to
`results/<dataset>/hardware/hw_measurements.csv`, rejected windows included, and no row is ever edited by hand.

### 4. Virtual Cortex-M4 (optional)

[`tools/vmcu/`](tools/vmcu/) compiles the deployable code for Cortex-M4F and runs it in QEMU with an
instruction-counting plugin and a cycle model. It provides pre-hardware latency, memory and feature-parity checks.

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
1. Pick a dataset and the evaluation protocol you trust.
2. Give a RAM and flash budget, an inference rate, a battery and a target lifetime.

It removes every model that cannot meet the budget and recommends the most accurate one left. It also shows:
- where a window's energy goes (gate, front end, classifier);
- the Pareto front;
- what the pre-hardware estimate would have chosen;
- the float-only `log10` build;
- the measured self-calibrating gate.

You can share a setup as a link and download the table as CSV.

## Reproducibility and limitations

**Reproducibility.**
- **Every number is script-generated.** `results/` holds only script-written files, and the paper reads all of its
  numbers from `numbers.tex`, which `make_numbers.py` generates from `results/`.
- **Pinned environment.**
  - `requirements-lock.txt` fixes the Python environment.
  - `firmware/VERSIONS.md` fixes the compiler, cores and libraries.
  - Each firmware image reports its git hash, and every measurement row stores it.
- **Raw data released.** All 15,108 energy windows are in `results/*/hardware/`, together with the session logs,
  firmware build records and board verification results.
- **Repeatability.** The median repeat-to-repeat CV of E2E energy is 0.17 % (worst 0.91 %), so differences above
  about 1 % are real. E2E equals FRONT + RUN within a median of 0.13 %.
- **Pre-registration.** The monitor evaluation followed a protocol committed before measurement. Its failed
  prediction tests are reported.

**Limitations.**
- Energies are board-level, at the 5 V USB input of one board; core-rail energies are lower.
- The shunt was calibrated without a precision multimeter.
- CWRU has one bearing per class, so its P3 normal class is split by load. CWRU gate choices also used test-split
  host scores, so the detection claims rest on Paderborn's held-out P4.
- Costs come from one deployed instance per architecture.
- The fp32 CNN energies of the first three repeats carry a ±2 % library-layout systematic.
- The Paderborn G6 gate was chosen after the study.

## Team

| Member | Contribution |
|---|---|
| **Agnibha Sarkar** | Machine learning and data: datasets, leakage-controlled splits, features, training, export, host statistics |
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
