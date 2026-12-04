# Pneumophonic Pipeline — Notebook Guide

This guide documents the Jupyter-notebook edition of the **Pneumophonic Analysis Pipeline**. Every
standalone script and core module is split into a runnable, self-documenting notebook under
[`notebooks/`](notebooks/), and **at least one example of every plot type the pipeline produces** is
embedded so you can see how the data is processed end-to-end without running anything.

> **TL;DR** — for the results, open [`notebooks/results_summary.ipynb`](notebooks/results_summary.ipynb);
> for the method, open [`notebooks/00_overview_and_config.ipynb`](notebooks/00_overview_and_config.ipynb)
> and read downward. The notebooks already contain their output figures and an **Observations** block
> under every plot, so you can read them like an illustrated report.

> **Status (2026-12-02).** All notebooks were re-executed on the **version-4 corpus**: the analysis
> windows now cover the whole phonation (the timing sheets count from the `sync_signal.wav` falling edge,
> 1.5 s before render time, so every window of versions 1 to 3 closed about 1.45 s early; notebook n°10 §8),
> with the version-3 alignment of the OEP on the sync pulse inside each render and the version-2 changes
> kept (MFCCs re-aligned, signal level `level_db`, %RC as defined by Zocco `rc_contrib`, spectral centroid
> in Hz). A file-by-file physical synchronisation audit sets 13 of the 555 extracted files aside (notebook
> n°10 §7; four recordings come from newer timing sheets, two of them from a 40th subject, S40), so the
> analyses use **542 recordings from 40 subjects**. They include the timing controls (shuffled FRC
> crossings, time-only reference, detrended CCA) and, in notebook n°11, the in-task FRC reference and mixed
> models. Numbers quoted below come from those runs (version-3 outputs kept as `<name>_v3_540`).

---

## 1. What is in the pipeline

The pipeline jointly analyses **Optoelectronic Plethysmography (OEP)** chest-wall kinematics and
**acoustic voice** signals to study respiratory–phonatory coupling (continuation of the Zocco 2025
thesis). It runs in milestones:

| Milestone | Meaning |
|-----------|---------|
| **M1** | Paired feature extraction — build time-aligned `[audio \| OEP]` matrices (HDF5) |
| **M2** | Exploratory correlation — does the voice covary with the breathing signal? |
| **M3** | Modelling — can audio *predict* respiratory state (%RC / FRC state)? |

Plus an audio-only acoustic/task layer, an operatic-singer feature extension, and diagnostics.

**Two words used everywhere:**

* **signal level** (`level_db`, from `rms_audio`): frame RMS in dB of a peak-normalised file. No
  calibration tone was recorded, so it is relative to each file: it shows how the level evolves, not
  how loud the voice is (it is never called "loudness").
* **rib-cage volume share** `pct_rc` = Vrc/Vcw (absolute volumes) versus **%RC as defined by Zocco**
  `rc_contrib` (share of the expired air coming from the rib cage). The share rises during any exhale
  by geometry; the %RC does not.

---

## 2. Quick start

### Environment
```bash
python -m venv venv && source venv/bin/activate     # or conda
pip install -r requirements.txt
pip install -e .                                     # installs the pneumophonic_analysis package
```
Core dependencies: `numpy, scipy, pandas, librosa, soundfile, noisereduce, praat-parselmouth,
matplotlib, seaborn, openpyxl, h5py, scikit-learn` (the last is needed for the M3 notebooks 05, 06, 08).

### Running
Open any notebook and **Run All**. They are ordered `00 → 10` (plus `results_summary`) and each is
self-contained.

```bash
jupyter lab            # or: jupyter notebook
```

To re-execute headlessly and re-embed the figures:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_M2_correlation_analysis.ipynb
```

### ⚠️ Kernel note
The notebooks declare the generic `python3` kernel. Make sure the kernel you select is the **Python
environment where you installed the dependencies** (e.g. your Anaconda env). If your global Jupyter's
`python3` kernel points at a bare interpreter without the packages, register the right one:

```bash
python -m ipykernel install --user --name pneumo --display-name "Python (pneumophonic)"
```
then pick **Python (pneumophonic)** in Jupyter. (These notebooks were executed with exactly such a
kernel.)

---

## 3. Data requirements

| Data | Location | Committed? | Used by |
|------|----------|-----------|---------|
| Paired HDF5 corpus (M1 output, 542 recordings, 40 subjects, feature version 4; 13 more in `paired_excluded_sync/`) | `data_target/healthy_subjects/paired/*.h5` | no (local, RGPD) | 01–06, 08, 10, 11, results_summary |
| Subject metadata | `data_root/healthy_subjects/subjects_metadata.csv` | no (local) | 03–06, 08, 10, results_summary |
| Raw audio `.wav` / OEP `.csv` / sync / Excel | `data_root/<batch>/<subject>/…` | **no** | the *real* M1 extraction; otherwise synthetic |

Because raw `.wav`/`.csv` recordings are **not** committed:

* Notebooks **01, 07, 09** that need raw audio use **synthetic but physiologically plausible signals**
  (sustained vowel, vibrato vowel, vocal glide, alveolar trill, singing voices, synthetic OEP). The
  *exact same calls* work on real audio via `DataLoader(subject_folder).load_audio("a.wav")`.
* Every other notebook (02–06, 08, 10, 11, results_summary) runs on the **real** 542-recording HDF5 corpus.
  The paired HDF5 files also store the STFT / mel / MFCC matrices, so spectrograms come from real data
  too.

### Extracting new datasets via a file browser
The raw datasets no longer have to live inside `data_root/`. The extraction entry points open a
**native folder browser** so you can point the pipeline at wherever the subject folders are stored
(e.g. an external drive):

* `python scripts/batch_extract.py` — pick **one or more** subject folders (the dialog reopens after
  each pick; press **Cancel** when done), then type a batch label. Outputs go to
  `data_target/<label>/paired/`. If you accidentally pick a *parent* folder that contains subject
  subfolders, it is expanded automatically.
* `python scripts/test_paired.py` — pick **one** subject folder, then extract a single task.
* `python MAIN_UX.py` — menu options **1** / **2** launch the two scripts above.
* **Notebook 01** has a guarded *"Run M1 on your data"* cell: set `RUN_EXTRACTION = True` and run it to
  open the same browser from within Jupyter.

A *subject folder* is one containing `renders/`, `csv/`, `sync_signal.wav`, and `<ID>_audio.xlsx`.
The picker is implemented in `pneumophonic_analysis.io_utils.select_subject_folders_gui`
(stdlib `tkinter`; falls back to typed paths if no GUI/display is available).

For singers, pass the voice type so the pitch range fits the voice:
`PairedFeatureExtractor.extract(..., voice_type='soprano')` (220–1500 Hz; mezzo-soprano 150–1100 Hz).

---

## 4. Notebook catalogue

| # | Notebook | Covers (scripts / modules) | Data | Figures |
|---|----------|----------------------------|------|---------|
| 00 | [overview_and_config](notebooks/00_overview_and_config.ipynb) | orientation, `config.py`, layout, task map | real | 1 |
| 01 | [M1_paired_feature_extraction](notebooks/01_M1_paired_feature_extraction.ipynb) | `paired_features.py`, `test_paired.py`, `batch_extract.py` | synthetic OEP + real HDF5 | 3 |
| 02 | [paired_feature_visualization](notebooks/02_paired_feature_visualization.ipynb) | `plot_paired_features.py`, `batch_plot_paired.py`, `visualization.py` | real | 10 |
| 03 | [M2_correlation_analysis](notebooks/03_M2_correlation_analysis.ipynb) | `m2_correlation.py` (7 levels) | real | 15 |
| 04 | [M2_L3_stratified_effect_sizes](notebooks/04_M2_L3_stratified_effect_sizes.ipynb) | `analyze_l3_stratified.py`, `effect_size.py`, `make_m2_summary_plots.py`, `analyze_stratified_crossdomain.py` | real | 10 |
| 05 | [M3_compartmental_regression](notebooks/05_M3_compartmental_regression.ipynb) | `analyze_compartmental_regression.py`, `diagnose_compartmental_signal.py` | real | 6 |
| 06 | [M3_frc_classification](notebooks/06_M3_frc_classification.ipynb) | `analyze_frc_classification.py`, `analyze_frc_window_sweep.py` | real | 4 |
| 07 | [acoustic_features_and_tasks](notebooks/07_acoustic_features_and_tasks.ipynb) | `acoustic_features.py`, `segmentation.py`, `task_analyzers.py`, `visualization.py`, `analyze_single_subject.py`, `analyze_trill_modulation.py` | synthetic | 11 |
| 08 | [M3_multivariate_coupling](notebooks/08_M3_multivariate_coupling.ipynb) | `analyze_multivariate_coupling.py` (CCA, PLS) + colleague `robust_pca_cca_pipeline.py`, `robust_predictive_dpls_pipeline.py` | real | 5 |
| 09 | [singer_acoustic_features](notebooks/09_singer_acoustic_features.ipynb) | `singer_acoustc_features.py` | synthetic | 9 |
| 10 | [diagnostics_and_inspection](notebooks/10_diagnostics_and_inspection.ipynb) | `tools.py`, `count_check.py`, `tool_h5_id_match.py`, `repair_corpus_v2.py`, `reextract_corpus.py`, `audit_sync_physical.py`, `audit_cohort_timing.py` | real | 9 |
| 11 | [robustness_checks](notebooks/11_robustness_checks.ipynb) | `add_in_task_frc.py`, `analyze_l3_stratified.py` (in-task FRC, excess shift), `effect_size.mixed_intercept_test` | real (+ raw OEP on M:) | 6 |
| 12 | [speech_breathing](notebooks/12_speech_breathing.ipynb) | `speech_breathing.py` (breath groups, sentences, vital capacity), `effect_size.mixed_effects_table` | real | 7 |
| 13 | [glide_compartments](notebooks/13_glide_compartments.ipynb) | `glide.py` (Zocco's split, Praat F0 60-1000 Hz, part summaries), `analyze_glide.py` | real (+ renders and respiratory archive on M:) | 5 |
| 14 | [soft_vowel](notebooks/14_soft_vowel.ipynb) | `analyze_soft_vowel.py` (segments at the same lung volume or expired volume, Praat HNR, gain check), `glide.part_summary` | real (+ renders on M:) | 4 |
| — | [results_summary](notebooks/results_summary.ipynb) | the capstone: one section per result, with its control | real | 9 |

There is also [`notebooks/operatic_acoustic_analysis.ipynb`](notebooks/operatic_acoustic_analysis.ipynb),
a **template** for the real-data operatic study (never run in this repository): it expects singer
recordings under `data_root/singer_subjects/` and the task labels of the older
[`OPERATIC_COHORT_PROTOCOL.md`](OPERATIC_COHORT_PROTOCOL.md) draft. The analysis of the two pre-cohort
singers (GiCa, mezzo-soprano; BaFr, soprano) lives outside the repo in
`M:\A_THESIS_POLIMI_M2\CANTO\02_operatic_acoustic_analysis.ipynb`, with the current protocol
(`CANTO\OPERATIC_COHORT_PROTOCOL.md`, 2026-05-26). Notebook 09 is the runnable, synthetic-data twin.

---

## 5. Per-notebook detail

### 00 — Overview & configuration
Package version, the centralized `config.py` parameters (sample rate, hop, mel/MFCC, OEP rate, F0
range, per-voice F0 ranges), the data layout, the OEP two-compartment column model with both rib-cage
measures, the vocal-task protocol, and the script→notebook map. Ends with one aligned audio⊕OEP
recording (signal level against volume).

### 01 — M1: Paired feature extraction
The fusion step. Demonstrates `compute_oep_features_native` (volumes → LP-filtered flows ×k=0.916 →
compartmental ratios, volume share vs %RC) and `interpolate_oep_to_audio_frames` (50/100 Hz →
~66.7 fps) on a synthetic OEP recording, the `batch_extract.py` task map, then loads a **real**
extracted HDF5 to show the final aligned matrix and the `Vrc+Vab=Vcw` sanity check. Ends with a
**guarded file-browser cell** (`RUN_EXTRACTION`) for extracting your own folders from within Jupyter.
*To run on real data:* `python scripts/test_paired.py` or `python scripts/batch_extract.py` — both
open a folder browser.

### 02 — Paired-feature visualization
Everything the per-recording plotting scripts produce, on a real recording: signal level vs volume,
F0 vs flow, the two rib-cage measures (volume share and %RC), a three-subject comparison, voiced-frame
correlation matrix, STFT spectrogram, mel-spectrogram, MFCC heatmap (all three read from the HDF5),
plus the package `Visualizer` F0 trace and chest-wall volume with FRC zones.

### 03 — M2: Correlation analysis (7 levels)
Reproduces `m2_correlation.py` end-to-end on the full corpus, importing the script's own helpers:
**(1)** global cross-subject correlation heatmap + scatter grid + within-segment histograms;
**(2)** time-resolved sliding-window coupling + aggregate; **(3)** FRC-crossing shift histograms +
paired scatter, with the half-split control; **(4)** sex-stratified heatmaps + scatter;
**(5)** flow→level lag cross-correlation + peak-lag histogram; **(6)** breath-group evolution in the
read text; **(7)** MFCC↔respiratory heatmap + boxplots. Main result: within sustained recordings the
signal level follows the volume (median r ≈ 0.6); between recordings almost nothing. Since corpus
version 4 the whole sentences show pitch and level falling with the volume (r ≈ 0.3 to 0.4).

### 04 — M2/L3: Stratified effect sizes
Standardized effect sizes (Cohen's d, robust d, Wilcoxon r, bootstrap CIs, sign-consistency) and
Young/Elder × Male/Female stratification of the above/below-FRC shift for F0, signal level, volume
share and %RC, each compared with the **shuffled-crossing control** (every vowel split at another
vowel's crossing position). Level −1.2, share +1.3 and a slower flow (+0.6) in every group, and the
shuffled splits give the same values (p ≥ 0.30): the shifts follow the progression of the breath, not
FRC. F0 and the %RC (Zocco) dip sit at the edge of their shuffled bands (p = 0.03 and 0.02), not
significant after a Holm correction (0.12 and 0.10). Also the
cross-domain correlations by task and the glide `a_7` analysis.

### 05 — M3: Compartmental regression
Tries to predict the continuous %RC (Zocco) from audio: per-subject vs pooled vs demographic-stratified
Ridge regression, coefficient importance, binning ANOVA + feature profiles, the diagnostic (variance
decomposition, within-task vs segment-level framing) and the same analysis on the volume share. A
characterised **negative result** (per-subject R² −0.07, pooled 0.01).

### 06 — M3: FRC-state classification
Binary target: is a frame above or below the subject's resting FRC (sustained `a_2`, `a_3`, genuine
crossings)? AUC 0.72 per frame and 0.97 per half vowel, mostly through the spectral level, but the
**time-only reference** reaches 0.925 and **shuffled crossings** give almost the same audio AUC
(0.71, p = 0.29). The whole-half point, which beat the shuffled splits in corpus version 3 (p = 0.01),
no longer does on the whole vowels (0.97 vs 0.95, p = 0.085).
Per-subject AUC distribution, feature importance, AUC across framings, resolution↔accuracy sweep.

### 07 — Acoustic features & task analyzers
Exercises the whole audio-only layer on synthetic signals: every `Visualizer` method (waveform,
audio+sync, spectrogram, mel, F0 trace, OEP volume+FRC, FRC segment, glide novelty, stacked task
result, metrics bar), `PraatAnalyzer` metrics (jitter/shimmer/HNR/formants, and a "DSI" that is not
the clinical index), `FRCSegmenter`/`GlideSegmenter`/`ModulationAnalyzer`, and the trill modulation
spectrum.

### 08 — Multivariate audio↔OEP coupling (CCA + PLS)
Beyond pairwise correlation: stratified CCA (symmetric audio↔OEP) and PLS (audio→%RC) on
within-subject z-scored voiced frames from sustained phonation (glissando `a_7` excluded),
cross-validated by subject, in three variants (raw, demeaned and detrended within each recording).
Canonical correlation 0.48 on held-out subjects (0.57 demeaned), carried by the signal level against
the chest-wall volume, but 0.15 once each recording's straight-line trend is removed; PLS → %RC R² ≈ 0.
The colleague's per-recording pipelines (feature blocks revised in December 2026: volume, signal level
and MFCC-0 added, constant phase angle removed) find no out-of-sample coupling in sustained phonation; in
reading, a coupling learned early in the text holds at its end (0.32) and frame-to-frame changes beat the
surrogates in 14 of 35 subjects.

### 09 — Singer-specific acoustic features
The operatic extension (`singer_acoustc_features.py`): vibrato (rate/extent/regularity), singer's-formant
cluster ratio, LTAS slope (harmonic or 1/3-octave sampling), formant-band HNR, F1/F2 vowel space, MFCC
fingerprint, mel+F0, and the *voce girata* vs *non-girata* contrast, on a synthetic cohort with known
settings. Also shows three measurement traps for real singers: pYIN octave errors, HNR lowered by
vibrato depth, formant estimates blurred at high pitch.

### 10 — Diagnostics & inspection
Cohort age distribution by sex, extraction-coverage heatmap (subject × task), per-task recording
counts, HDF5 inspection, the FRC-crossing diagnostic (genuine crossing of the resting FRC vs the
onset proxy; 89 % of sustained vowels cross), the version-2 corpus check (MFCC-0 vs frame power,
r 0.53 → 0.94), the version-3 synchronisation check (OEP delay of version 2, voiced frames on
inspiratory flow in reading: 21 % → 9 %), the file-by-file synchronisation audit (voiced frames on
inspiration against an OEP shift of −5 to +5 s): 13 of the 555 version-4 files fail and are set aside
(14 of 550 in version 3; S08 `a_7` and S37 `i` pass with the whole vowel); of 5 recordings recovered from
newer timing sheets, 4 pass (two from the 40th subject, S40; aliases are frozen in
`pneumophonic_analysis/aliases.py`). §8, the version-4 check: phonation starts 1.51 s after the sheet
`start` and ends 1.44 s after its `stop` in 39 of 40 subjects, so the sheets count from the
`sync_signal.wav` falling edge; versions 1 to 3 lost the last 1.45 s of every window, and 63 of their
windows began on the breath before phonation.

### 11 — Robustness checks
Two choices behind every FRC result. **Which FRC?** The FRC taken from the quiet breaths just before the
vowel in the same OEP acquisition matches the lab's hand-placed end-expiration marks (median −0.01 L),
while the separate baseline recording is more than 0.5 L off for 6 vowels (S17 and S34 by about 1 L).
With that reference 66 instead of 61 vowels cross FRC; the shuffled-crossing control is unchanged (the
%RC dip stays slightly beyond its band, p = 0.015, not significant after correction), and the whole-half
classifier shows no FRC-specific excess with either reference (p = 0.085 and 0.16). **Two vowels per
subject:** mixed models with one random intercept per subject confirm the level decline (−1.8 dB), the
slight %RC dip (−0.05), the slower flow and the within-recording level–volume coupling (r = 0.63); of the
FRC-specific excesses only a tiny one in the volume share passes a Bonferroni threshold.

### 12 — Speech breathing (leads A and B)
Corpus version 4 (first run on the version-4 folder before it went live, same results). §1: the
analysed sentences now last 2.1 to 2.4 s (versions 1 to 3 kept only their first 0.6 to 0.9 s; the check is
in notebook n°10 §8). §2: Zocco's vital capacity per subject (one inconsistent
workbook). §3: 626 breath groups of the reading (36 readers). **Lead A:** the lung volume reached before a
group grows with the group's length (+0.061 L per second of speech, 31 of 36 readers; previous length has no
effect), longer groups also go deeper; onset level and F0 follow the volume reached (+1.4 dB and +1.4 st per
litre); the F0 and level reset at each inspiration grows with the air taken in (+2.0 st and +3.3 dB per
litre), also with the previous group's end value controlled. **Lead B:** the stated voiced/voiceless
contrast between sentences fails; exploratory decomposition: audible unvoiced frames raise the flow,
silent closures lower it. Ten primary tests, Holm-corrected: seven survive.

### 13 — Glide and the rib cage (lead C)
Tests Zocco's "higher F0 through more rib-cage recruitment rather than more flow" in the glide `a_7`.
§1: F0 re-measured with Praat over 60-1000 Hz (the paired files stop at 350 Hz; 18 of 35 glides pass it);
many glides reach their top early and hold it. §2: her split times, read from `AG_CROSS.xlsx`, map onto our
files to the millisecond (her times are render time minus 1.5 s); our %RC reproduces hers (r = 0.98) and her
result (49 % to 64 %, p = 0.001). §3: control = the same subject's `a_2` cut at the same expired volumes (or
the same lung volumes): no rise there (−0.10), so the glide's +0.21 excess holds in 23 of 30 subjects
(p = 0.0006, Holm 0.002), with any split; the flow does not change. §4: the rib-cage share climbs along the
second half of the glide. §5: pitch and level rise together; the effect follows neither across subjects,
and halves once the level change enters the model, so pitch and signal level are not separated.

### 14 — Soft against comfortable /a/ (lead D)
The pianissimo /a/ (`a_3`) against the long comfortable /a/ (`a_2`) over the same stretch of lung volume,
and against the 5-s /a/ of the vowel series. §1: gain check (the sync pulse is digital and at full scale in
every render; the background level before phonation is the same in `a_2` and `a_3`). §2: the soft vowel starts
lower in the lungs. §3: 3.3 dB lower, HNR 1.7 dB lower, same F0, 20 % more flow (p_holm 0.005), %RC −0.03
(n.s.): a breathier, less efficient voice. §5: within subjects %RC rises by 0.007 per dB of level, which would
explain about a third of the glide's rib-cage rise (notebook n°13).

### results_summary — capstone
One section per result with its control: the four above/below-FRC shifts and the shuffled control,
one glide and one sustained vowel in three domains, the pairwise correlation maps, the FRC classifier
with its timing references, and the multivariate link (colleague per-recording vs pooled raw /
demeaned / detrended). Ends with the summary bullets and the conclusion.

---

## 6. Script → notebook map

| Original script | Notebook |
|-----------------|----------|
| `scripts/test_paired.py`, `scripts/batch_extract.py` | 01 |
| `scripts/plot_paired_features.py`, `scripts/batch_plot_paired.py` | 02 |
| `scripts/m2_correlation.py` | 03 |
| `scripts/analyze_l3_stratified.py`, `scripts/make_m2_summary_plots.py`, `scripts/analyze_stratified_crossdomain.py` | 04 |
| `scripts/analyze_compartmental_regression.py`, `scripts/diagnose_compartmental_signal.py` | 05 |
| `scripts/analyze_frc_classification.py`, `scripts/analyze_frc_window_sweep.py` | 06 |
| `scripts/analyze_single_subject.py`, `scripts/analyze_trill_modulation.py` | 07 |
| `scripts/analyze_batch.py`, `pipeline.py` (`run_pipeline`) | 07 (metrics bar) + 00 |
| `scripts/analyze_multivariate_coupling.py`, `scripts/robust_pca_cca_pipeline.py`, `scripts/robust_predictive_dpls_pipeline.py` | 08 |
| `scripts/tools.py`, `count_check.py`, `tool_h5_id_match.py`, `scripts/repair_corpus_v2.py`, `scripts/reextract_corpus.py`, `scripts/audit_sync_physical.py`, `scripts/recover_timing_edges.py` | 10 |
| `scripts/add_in_task_frc.py` | 11 |
| `scripts/analyze_speech_breathing.py`, `scripts/audit_cohort_timing.py` | 12 |
| `scripts/analyze_glide.py` | 13 |
| `scripts/analyze_soft_vowel.py` | 14 |
| `MAIN_UX.py` (control center) | one menu that launches every script below |

Core modules `config`, `io_utils`, `sync`, `audio_processing`, `acoustic_features`, `segmentation`,
`task_analyzers`, `paired_features`, `visualization`, `effect_size`, `singer_acoustc_features` are all
imported and exercised across the notebooks (notably 00, 01, 02, 07, 09).

---

## 7. Plot-type catalogue

One example of each is embedded in the notebook(s) listed.

| Plot type | Notebook(s) |
|-----------|-------------|
| Waveform | 07 |
| Audio + sync pulse (falling edge marked) | 07 |
| STFT spectrogram (log-frequency) | 02, 07 |
| Mel-spectrogram | 02, 07, 09 |
| Mel-spectrogram + F0 overlay | 09 |
| MFCC heatmap (full matrix / mean-per-task) | 02, 09 |
| F0 trace with mean ± SD band | 02, 07 |
| Stacked F0 contours per task | 09 |
| Dual-axis line: signal level vs volume | 00, 01, 02 |
| Dual-axis line: F0 vs flow (voiced) | 02 |
| Rib-cage volume share and %RC line plot | 01, 02 |
| OEP volumes (Vcw/Vrc/Vab) | 01 |
| OEP flows (dV/dt) | 01 |
| Native-vs-interpolated resampling overlay | 01 |
| Chest-wall volume with FRC zones | 02, 07 |
| Three-domain view (volume, signal level, spectrum + F0) | results_summary |
| Correlation heatmap | 02, 03, results_summary |
| Scatter grid with r/p (task-coloured) | 03 |
| Within-segment correlation histograms | 03 |
| Time-resolved dual-axis + sliding-r panel | 03 |
| Aggregate sliding-r histogram | 03 |
| FRC shift histograms (Wilcoxon) | 03 |
| Above-vs-below paired scatter (identity line) | 03 |
| Sex-stratified side-by-side heatmaps | 03 |
| Sex-coloured scatter grid | 03 |
| Lag cross-correlation curve (mean ± SD) | 03 |
| Peak-lag histogram | 03 |
| Breath-group evolution scatter + binned means | 03 |
| MFCC × OEP correlation heatmap | 03, results_summary |
| MFCC per-coefficient boxplots | 03 |
| Forest plot (median + bootstrap CI) | 04 |
| 2×2 stratified histograms | 04 |
| Grouped Cohen's-d bar chart (reference lines) | 04, results_summary |
| Genuine vs shuffled-crossing interval plot | 04, results_summary |
| Shift scatter (group medians) | 04 |
| Per-subject R² histogram | 05 |
| Coefficient-importance bar | 05 |
| R² comparison bar (framings) | 05 |
| Binning feature-profile line plot | 05 |
| Variance-decomposition histogram | 05 |
| Framing-comparison bar | 05 |
| Per-subject AUC histogram | 06 |
| Signed feature-importance bar | 06 |
| AUC comparison bar with shuffled band | 06, results_summary |
| Resolution-sweep curve (genuine vs shuffled) | 06 |
| FRC segment (2-panel: zones + separated) | 07 |
| Glide analysis (3-panel novelty) | 07 |
| Trill RMS envelope | 07 |
| Trill modulation spectrum (band-shaded) | 07 |
| Stacked task-result (waveform + spectrogram + F0) | 07 |
| Metrics-comparison horizontal bar | 07 |
| CCA canonical-correlation bars (raw / demeaned / detrended) | 08, results_summary |
| Audio-feature loading heatmap (canonical variate) | 08 |
| PLS audio→%RC CV-R² bars | 08 |
| Colleague PCA-CCA / D-PLS bars | 08, results_summary |
| Vibrato strip plot (rate/extent/regularity) | 09 |
| Singer's-formant ratio bar | 09 |
| LTAS slope strip plot (harmonic vs 1/3-octave sampling) | 09 |
| Formant-band HNR boxplot | 09 |
| F1/F2 vowel-space scatter (inverted axes) | 09 |
| Girata vs non-girata comparison bars | 09 |
| Cohort age histogram by sex | 10 |
| Extraction-coverage heatmap (subject × task) | 10 |
| Per-task recording-count bar | 10 |
| Volume relative to resting FRC, genuine vs proxy crossing | 10 |
| MFCC-alignment histogram (corpus version 2 check) | 10 |
| Voiced-on-inspiration share against the OEP shift (sync audit) | 10 |
| In-task FRC vs lab marks, baseline-minus-in-task FRC bars, acquisition with both FRC levels | 11 |
| Crossing position with two FRC references; control d with shuffled bands | 11 |
| Mixed-model vs naive estimates (forest); a_2 vs a_3 coupling per subject | 11 |

---

## 8. Regenerating the full script outputs (PDF reports)

The notebooks render figures inline (sometimes on a representative subset for speed). To regenerate
the complete on-disk PDF/CSV/XLSX reports, run the original scripts (they prompt for the batch or take
CLI args). The outputs used by the notebooks live under `data_target/healthy_subjects/`:

```bash
python scripts/batch_extract.py                       # M1 -> data_target/<batch>/paired/*.h5
python scripts/repair_corpus_v2.py --paired-dir data_target/healthy_subjects/paired   # v1 files only
python scripts/reextract_corpus.py --raw-root "<voice acquisitions folder>" \
    --ref-dir data_target/healthy_subjects/paired_backup_v2 --out-dir data_target/healthy_subjects/paired_v3   # version 3
python scripts/reextract_corpus.py --raw-root "<voice acquisitions folder>" --excel-offset 1.5 \
    --ref-dir data_target/healthy_subjects/paired_backup_v3 --out-dir data_target/healthy_subjects/paired_v4 --resp-zip "<DATASET_RESPIRATORY_ZOCCO.zip>"   # version 4
python scripts/batch_plot_paired.py                   # per-recording PDFs
echo 0 | python scripts/m2_correlation.py             # M2 (all 7 levels) -> m2_correlation/
python scripts/analyze_l3_stratified.py    --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M2_stratified
python scripts/make_m2_summary_plots.py    --results-dir data_target/healthy_subjects/M2_stratified
python scripts/analyze_compartmental_regression.py --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M3_compartmental
python scripts/diagnose_compartmental_signal.py    --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M3_compartmental
python scripts/analyze_frc_classification.py --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M3_frc_classification
python scripts/analyze_frc_window_sweep.py   --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M3_frc_classification
python scripts/analyze_multivariate_coupling.py --paired-dir data_target/healthy_subjects/paired \
    --metadata data_root/healthy_subjects/subjects_metadata.csv --output-dir data_target/healthy_subjects/M3_multivariate
python scripts/robust_pca_cca_pipeline.py             # colleague, per recording -> figures/multivariate/pca_cca
python scripts/robust_predictive_dpls_pipeline.py     # colleague, per subject   -> figures/multivariate/predictive_dpls
```

`python MAIN_UX.py` is the **control center**: a single grouped menu that reaches every step above
(extraction, plotting, M2, M3, acoustic/single-subject, diagnostics, and launching Jupyter Lab). It
shows the current *batch* (change with `b`) and builds the standard paths for the argparse analyses;
press `q` (or Ctrl+C) to quit any time, and Ctrl+C while a task runs returns you to the menu.
