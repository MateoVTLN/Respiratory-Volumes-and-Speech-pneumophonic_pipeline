# Pneumophonic Analysis Pipeline

Modular Python pipeline for the integrated analysis of respiratory-phonatory functions.
Combines Optoelectronic Plethysmography (OEP) chest wall kinematics with acoustic voice signals.

## Context

This pipeline builds on the Master's thesis:
> **"Integrated Analysis of Respiratory-Phonatory Functions: Normative Patterns Across Sex and Age"**
> Bianca Zocco, Politecnico di Milano, 2024-2025

The current work extends the original analysis toward **respiratory-acoustic correlation modeling**: extracting time-aligned paired features from OEP and audio signals, computing cross-domain correlations, and preparing the ground for predictive models (audio-to-respiratory and respiratory-to-audio).

## Pipeline Overview

The pipeline operates in milestones:

| Milestone | Status | Description |
|-----------|--------|-------------|
| **M1** | Done | Paired feature extraction (time-aligned audio + OEP matrices), corpus version 4 |
| **M2** | Done | Exploratory correlation analysis (global, time-resolved, FRC-aligned, stratified) |
| **M3** | Done | Audio to respiratory models: %RC regression, above/below-FRC classification, CCA / PLS |
| **M4** | Planned | Sequence models (LSTM / 1D-CNN) |
| **M5** | Planned | Compartmental body mapping from audio |
| **Singers** | In progress | Operatic pre-cohort (2 singers, audio analysed, OEP pending) |

Main findings on the healthy cohort (40 subjects, 542 paired recordings; details in `notebooks/`, start with
`results_summary.ipynb`): during a sustained exhale the signal level and the chest-wall volume decline
together (within-recording r ≈ 0.63, confirmed by a mixed model with one random intercept per subject), but
there is no clear acoustic or compartmental event at FRC itself, whichever FRC reference is used, and no
frame-level mapping from the voice to the breathing in sustained phonation (%RC regression R² ≈ 0; the
above/below-FRC classifier mostly reads how far the breath has progressed). The one candidate left is a
slightly larger %RC (Zocco) dip at the true crossing than at shuffled ones (p ≈ 0.02 with both FRC
references), which does not survive a correction for the number of tests. In reading, a weak frame-level
coupling beats phase-randomised surrogates in 14 of 35 subjects, and the breath groups show a clear
planning: the lung volume reached before a group grows with its length, and the F0 and level reset at the
start of each group grow with the air just taken in (notebook n°12). In the glide `a_7`, the rib cage
takes a larger share of the expired air in the high part than in the low part (64 % against 49 %), while
the long flat vowel `a_2` of the same subjects, at the same expired volumes, does not (difference +0.21,
p = 0.0006): Zocco's observation survives a time control, but the high part also has the higher signal level,
so pitch and level cannot be told apart (notebook n°13). A pianissimo /a/ at the same pitch and lung
volumes as a comfortable one is 3.3 dB lower, breathier (HNR −1.7 dB) and spends 20 % more air per second,
while the rib cage's share barely moves (−0.03, n.s.); at that rate the level explains about a third of the
glide's rib-cage rise (notebook n°14).

These results come from **corpus version 4** (live since 2 December 2026). Version 3 aligned the OEP on the
sync pulse inside each render (versions 1 and 2 had the OEP 1.0 s late). Version 4 places the analysis
windows correctly: the `start`/`stop` columns of the timing sheets are seconds after the falling edge of
`sync_signal.wav` (render time minus 1.5 s), so every window of versions 1 to 3 closed about 1.45 s before
the end of phonation (the sentences kept only their first 0.6 to 0.9 s, the vowels and the reading lost
their last 1.5 s) and 63 windows, among them 20 soft vowels `a_3` and 20 questions `f_5`, began on the
breath before phonation. A physical synchronisation audit sets aside 13 of the 555 extracted files; four
recordings, two of them from a 40th subject, come from newer copies of the timing sheets.

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd pneumophonic_pipeline

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# or: venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## Dependencies

Core: numpy, scipy, pandas, librosa, soundfile, noisereduce, praat-parselmouth, matplotlib, seaborn, openpyxl, tqdm, h5py, scikit-learn (M3 models), pypdf (reading the reference theses)

## Data Structure

```
pneumophonic_pipeline/
├── data_root/                          # Source data (read-only)
│   ├── healthy_subjects/
│   │   └── YYYYMMDD_SubjectID/         # One folder per subject
│   │       ├── csv/                    # OEP data files
│   │       │   ├── SubjectID_Vocali.csv
│   │       │   ├── SubjectID_phonema_a_2.csv
│   │       │   ├── SubjectID_frasi.csv
│   │       │   ├── SubjectID_testo.csv
│   │       │   ├── SubjectID_r.csv
│   │       │   └── ...
│   │       ├── renders/                # Audio files rendered from Reaper
│   │       │   ├── a.wav
│   │       │   ├── phonema_a_2.wav
│   │       │   ├── testo.wav
│   │       │   └── ...
│   │       ├── sync_signal.wav         # Synchronization pulse
│   │       └── SubjectID_audio.xlsx    # Timing sheet (start, stop, falling edge)
│   └── pathological_subjects/
│       └── ...
│
├── data_target/                        # Outputs
│   ├── healthy_subjects/
│   │   ├── paired/                     # HDF5 paired feature files (M1)
│   │   │   ├── SubjectID_taskname.h5
│   │   │   └── extraction_summary.csv
│   │   ├── figures/
│   │   │   └── paired/                 # Per-subject PDF plots
│   │   └── m2_correlation/             # M2 analysis outputs
│   │       ├── global_summary.csv
│   │       ├── global_correlation_matrix.pdf
│   │       ├── frc_shifts.pdf
│   │       ├── time_resolved/
│   │       └── m2_report.txt
│   └── pathological_subjects/
│       └── ...
│
├── pneumophonic_analysis/              # Core Python package
│   ├── config.py                       # Centralized configuration
│   ├── io_utils.py                     # File I/O (OEP, audio, Excel)
│   ├── sync.py                         # OEP-Audio synchronization
│   ├── audio_processing.py             # Audio processing (noise, STFT, F0)
│   ├── acoustic_features.py            # Praat-based feature extraction
│   ├── segmentation.py                 # FRC / novelty segmentation
│   ├── task_analyzers.py               # Task-specific analyzers (legacy audio-only layer)
│   ├── paired_features.py              # M1: Paired feature extraction, HDF5 I/O
│   ├── effect_size.py                  # Cohen's d, bootstrap intervals, mixed models (random intercept per subject)
│   ├── speech_breathing.py             # Breath groups of the reading, air use of the sentences, Zocco's vital capacity
│   ├── glide.py                        # Glide a_7: Zocco's split, wide-range Praat F0, part summaries, expired volume
│   ├── aliases.py                      # Frozen presentation aliases S01..S40
│   ├── singer_acoustc_features.py      # Singer's formant, LTAS slope, vibrato, band HNR
│   ├── visualization.py                # Plotting utilities
│   └── pipeline.py                     # Orchestration (legacy audio-only layer)
│
├── scripts/                            # Standalone analysis scripts
│   ├── test_paired.py                  # Interactive single extraction
│   ├── batch_extract.py                # Batch paired extraction (all subjects; holds TASK_MAP)
│   ├── reextract_subject.py            # Re-extract one subject with corrected timing
│   ├── repair_corpus_v2.py             # Upgrade existing .h5 files to feature version 2
│   ├── reextract_corpus.py             # Re-extract the whole corpus from the raw data (version 3; version 4 with --excel-offset 1.5)
│   ├── audit_cohort_timing.py          # Phonation bounds in every render against the timing sheet
│   ├── audit_sync_physical.py          # Physical audio-OEP sync audit of every file; sets failures aside
│   ├── add_in_task_frc.py              # Add the in-task FRC (quiet breaths of the same acquisition) to .h5 files
│   ├── recover_timing_edges.py         # Recordings recovered from the newer timing sheets (respiratory archive)
│   ├── plot_paired_features.py         # Interactive per-recording PDF plot
│   ├── batch_plot_paired.py            # Batch PDF generation from HDF5
│   ├── m2_correlation.py               # M2 correlation analysis (Levels 1-7)
│   ├── analyze_l3_stratified.py        # Above/below-FRC effect sizes + shuffled-crossing control
│   ├── analyze_frc_classification.py   # M3 above/below-FRC classifier
│   ├── analyze_multivariate_coupling.py # M3 CCA / PLS
│   ├── robust_pca_cca_pipeline.py      # per-recording PCA-CCA, time-series CV, surrogates (colleague, revised 2026-12)
│   ├── robust_predictive_dpls_pipeline.py # per-recording predictive D-PLS (colleague, revised 2026-12)
│   ├── analyze_speech_breathing.py     # Breath-group and sentence tables (notebook n°12)
│   ├── analyze_glide.py                # Glide parts and the flat-vowel control (notebook n°13)
│   ├── analyze_soft_vowel.py           # Pianissimo against comfortable /a/, HNR, gain check (notebook n°14)
│   └── tools.py                        # Diagnostic utilities
│
├── notebooks/                          # 00..14 + results_summary: plots and observations
└── README.md
```

## OEP Column Mapping

The `.csv`/`.dat` files contain space-separated columns loaded with these labels:

| Column | Label | Physical quantity |
|--------|-------|-------------------|
| 1 | `time` | Time (s) |
| 2 | `A` | Vrcp — Pulmonary rib cage volume (L) |
| 3 | `B` | Vrca — Abdominal rib cage volume (L) |
| 4 | `C` | Vab — Abdominal volume (L) |
| 5 | `tot_vol` | Vcw — Total chest wall volume (L) |
| 6 | `sync` | Synchronization signal |

Two-compartment model (Zocco thesis): **Vrc = A + B**, **Vab = C**, verified by A + B + C = tot_vol.

## Vocal Tasks (Zocco Protocol)

| Task label | Audio file | OEP CSV suffix | Description |
|------------|------------|----------------|-------------|
| `a` | `a.wav` | `Vocali` | Sustained /a/ (5s) |
| `e`, `i`, `o`, `u` | `{vowel}.wav` | `Vocali` | Sustained vowels (5s each) |
| `a_2` | `phonema_a_2.wav` | `phonema_a_2` | Maximum phonation time /a/ |
| `a_3` | `phonema_a_3.wav` | `phonema_a_3` | Soft phonation /a/ |
| `a_7` | `phonema_a_7.wav` | `phonema_a_7` | Vocal glide (pitch sweep; not a sustained task) |
| `r` | `r.wav` | `r` | Sustained alveolar trill |
| `f_1`..`f_5` | `phrase_{n}.wav` | `frasi` | Sentence reading |
| `testo` | `testo.wav` | `testo` | Balanced text reading |

## Quick Start

### 1. Extract paired features (single subject)

```bash
python scripts/test_paired.py
```

Interactive prompts guide you through batch, subject, and task selection. Produces an HDF5 file in `data_target/<batch>/paired/`.

### 2. Batch extraction (all subjects)

```bash
python scripts/batch_extract.py
```

Processes all subjects and tasks automatically. Skips already-extracted files. Produces `extraction_summary.csv`.

### 3. Generate plots

```bash
# Single file (interactive)
python scripts/plot_paired_features.py

# All HDF5 files at once
python scripts/batch_plot_paired.py
```

### 4. Run correlation analysis (M2)

```bash
python scripts/m2_correlation.py
```

Produces correlation heatmaps, scatter plots, time-resolved analysis, and FRC crossing analysis.

### 5. Diagnostics

```bash
python scripts/tools.py
```

Utility commands: inspect OEP headers, check sync peaks, verify data integrity.

### 6. Upgrade an existing corpus to feature version 2

```bash
python scripts/repair_corpus_v2.py --paired-dir data_target/healthy_subjects/paired --dry-run   # report only
python scripts/repair_corpus_v2.py --paired-dir data_target/healthy_subjects/paired             # upgrade in place
```

Originals are copied to `paired_backup_v1/` next to the paired folder first (never overwritten); the
script is idempotent (files already at version 2 are skipped).

### 7. Re-extract the whole corpus (feature versions 3 and 4)

Version 3 reads the audio falling edge from the sync pulse inside each render. The stored files cannot
be repaired in place (the OEP outside each window is not kept), so the corpus is re-extracted from the
raw subject folders, with the same audio windows as a reference corpus:

```bash
python scripts/reextract_corpus.py --raw-root "<folder holding the YYYYMMDD_<ID> subject folders>"     --ref-dir data_target/healthy_subjects/paired_backup_v2 --out-dir data_target/healthy_subjects/paired_v3
```

It writes `reextraction_comparison.csv` (same audio window? OEP shift relative to the reference) and
resumes where it stopped if run again.

Version 4 places the windows on the render (the sheets count from the `sync_signal.wav` falling edge,
1.5 s before render time; `scripts/audit_cohort_timing.py --all` shows it, notebook n°10 §8) and takes the
falling edges missing from the speech sheets from the respiratory archive:

```bash
python scripts/reextract_corpus.py --raw-root "<voice acquisitions folder>" --ref-dir data_target/healthy_subjects/paired_backup_v3 \
    --out-dir data_target/healthy_subjects/paired_v4 --excel-offset 1.5 --resp-zip "<DATASET_RESPIRATORY_ZOCCO.zip>"
```

Version 4 became the live `paired/` on 2 December 2026 (version 3 kept in `paired_backup_v3/`, its
set-aside files in `paired_excluded_sync_v3/`). `scripts/batch_extract.py` applies the same 1.5 s offset
(`EXCEL_OFFSET_SEC`), and every file records `timing_source` and `excel_offset_sec`.

### 8. Audit the synchronisation and add the in-task FRC

```bash
python scripts/audit_sync_physical.py --paired-dir data_target/healthy_subjects/paired --raw-root "<voice acquisitions folder>"     --output data_target/healthy_subjects/sync_audit/sync_audit.csv --move-flagged-to data_target/healthy_subjects/paired_excluded_sync
python scripts/add_in_task_frc.py --paired-dir data_target/healthy_subjects/paired --raw-root "<voice acquisitions folder>"
```

The audit shifts the full OEP acquisition against the voiced frames of each file (-5 to +5 s) and flags
files where many voiced frames fall on an inspiratory flow at zero shift and a shift removes them (rules in
the script, curves in notebook n°10 §7). Flagged files are moved out of the paired folder, so every
analysis ignores them; moving them back restores them. The second script adds `frc_volume_in_task` (files
extracted since 2026-12-01 already have it); notebook n°11 compares it with the baseline FRC.

`scripts/recover_timing_edges.py` compares each subject's timing sheet with the newer copy kept in the
respiratory archive and re-extracts, with the newer falling edge, the recordings listed with `--only`
(audit them before moving them into `paired/`; notebook n°10 §7b).

## Paired HDF5 Features (version 4)

Each `<SubjectID>_<task>.h5` holds `aligned/<column>` arrays on the 15 ms audio grid, the full `stft`,
`mel` and `mfcc` matrices, and attributes (`fs_oep`, `frc_volume`, `frc_volume_in_task`,
`frc_in_task_n_breaths`, `sync_time_offset_sec`, `audio_sync_source`, `audio_falling_edge_sec`,
`audio_start_sec`, `audio_end_sec`, `f0_method`, `feature_version`, `timing_source`, `excel_offset_sec`, ...). Load with `PairedFeatureExtractor.load_hdf5(path)` → `(df, attrs)`.

| Column | Meaning |
|--------|---------|
| `f0`, `voiced` | pitch (pYIN for speech, Praat for singing voice types) and voicing flag |
| `level_db`, `rms_audio` | **signal level**: frame RMS of the peak-normalised file, in dB and linear. Relative and uncalibrated (no calibration tone was recorded): use it to follow how the level changes, not as a loudness |
| `energy` | RMS of the processed signal (denoised, pre-emphasised, scaled to unit energy per file): comparable within a recording only |
| `spectral_centroid` | in Hz |
| `mfcc_0..12` | MFCCs on the same 720-sample hop as every other feature, z-scored per recording |
| `vcw`, `vrc`, `vab`, `delta_vcw`, `delta_vcw_frc` | chest-wall volumes; change from the vowel onset; volume minus the resting FRC |
| `flow_cw`, `flow_rc`, `flow_ab` | flows (dV/dt, 10 Hz low-pass, k = 0.916) |
| `pct_rc` | rib-cage **volume share** Vrc/Vcw (absolute volumes; rises during any exhale) |
| `rc_contrib`, `ab_contrib` | **%RC as defined by Zocco**: share of the airflow coming from the rib cage (smoothed flow_rc / flow_cw) |

Version 2 (2026-11) fixed the MFCC hop (version 1 MFCC columns covered only the first 71 % of each
recording), stored the centroid in Hz, and added `level_db` and `rc_contrib`. Version 3 (2026-12) reads the
audio falling edge inside each render (the OEP was 1.0 s late before), uses Praat F0 for singing voice
types, and stores the audio window bounds. Since 2026-12-01 the extractor also stores the in-task FRC:
`frc_volume` is the FRC of the separate quiet-breathing baseline recording, `frc_volume_in_task` the median
end-expiratory volume of the quiet breaths recorded before the task in the same OEP acquisition (valid when
the acquisition holds one task: `a_2`, `a_3`, `a_7`, `r`, `testo`, or one singer take).

## Key Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Audio sample rate | 48 kHz | Acquisition protocol |
| OEP kinematic rate | 50 or 100 Hz, detected per CSV | OEP system |
| STFT hop length | 720 samples (~15 ms) | Config |
| Audio feature rate | ~66 fps | 48000 / 720 |
| OEP flow LP filter | 4th-order Butterworth, 10 Hz | Zocco thesis |
| Flow calibration factor | k = 0.916 | Zocco thesis (Section 4.1.3) |
| F0 search / cleanup (speech) | pYIN 50-500 Hz / 60-350 Hz | Physiological bounds |
| F0 range (singers) | `extract(..., voice_type='soprano')`: 220-1500 Hz; mezzo-soprano 150-1100 Hz; Praat cross-correlation tracker | `config.pitch_range_for`, `config.default_f0_method` |

## Synchronization Method

Audio and OEP are synchronized via a 1-second rectangular pulse sent from the audio interface output to
the OEP analog input (Zocco thesis §3.2.2). The `falling edge` column in each subject's Excel timing file
provides the OEP time (in seconds) of the pulse for each task. On the audio side the falling edge is read
from the pulse rendered inside each audio file (`sync.detect_embedded_sync_pulse`): the healthy renders
start 1 s before their sync item, so the pulse sits at 1.5-2.5 s in every render. Raw takes that carry
no pulse fall back on `sync_signal.wav` (falling edge 1.5 s), which assumes the take starts with the
sync item.

A physical check needs no reference: nobody phonates while breathing in, so at the true alignment voiced
frames almost never fall on an inspiratory flow. `scripts/audit_sync_physical.py` applies it to every file;
on corpus version 3 it set aside 14 of 550 files and 1 of the 5 recordings recovered from the newer timing
sheets (notebook n°10 §7b); on version 4 it sets aside 13 of the 555 extracted files (§7).

## References

```bibtex
@mastersthesis{zocco2025pneumophonic,
  title   = {Integrated Analysis of Respiratory-Phonatory Functions:
             Normative Patterns Across Sex and Age},
  author  = {Zocco, Bianca},
  year    = {2025},
  school  = {Politecnico di Milano},
  advisor = {Lo Mauro, Antonella}
}
```

## License

MIT