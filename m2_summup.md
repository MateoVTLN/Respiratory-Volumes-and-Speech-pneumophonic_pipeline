# M2 — Exploratory Correlation Analysis: Key Findings

**Study**: Respiratory-Acoustic Coupling during Phonation
**Data**: 540 recordings, 40 healthy subjects, 15 vocal tasks (paired corpus, feature version 3; 15 more files set aside by the synchronisation audit)
**Method**: Time-aligned OEP (chest wall kinematics) + audio features at ~66 fps

> **Note (rewritten 2026-11-28).** Three statements of the June version did not survive the re-check:
> 1. "Energy ↔ volume excursion, r = −0.49" came from `energy` scaling with 1/duration (each file is
>    normalised to unit energy, and long phonations also use more volume). It is replaced by the
>    **signal level** `level_db` (frame RMS in dB of the peak-normalised file; relative and
>    uncalibrated, since no calibration tone was recorded, so it is never called loudness).
> 2. "%RC rises below FRC, d = 1.28" used the **rib-cage volume share** Vrc/Vcw, which rises during any
>    exhale. The **%RC as defined by Zocco** (share of the expired air coming from the rib cage) only
>    dips slightly, and just as much wherever the vowel is cut.
> 3. In a sustained vowel "below FRC" is also "later in the breath": every above/below shift is
>    reproduced when the vowel is split at a shuffled position (§3).
>
> **Corpus version 3 (2026-12-01).** Up to version 2 the OEP was 1.0 s late relative to the audio (the
> renders start 1 s before their sync pulse); the corpus was re-extracted with the falling edge read
> inside each render. A file-by-file physical test (no voicing during an inspiratory flow, notebook
> n°10 §7) then set aside 14 of the 550 files, and newer copies of the timing sheets gave four more recordings
> (§7b). Numbers come from `scripts/m2_correlation.py` (outputs regenerated 2026-12-02 on the 540 files)
> and notebooks n°3, n°4, n°11.

---

## 1. Global Cross-Domain Correlations (one value per recording)

Between recordings, audio and breathing summaries barely relate: every |r| ≤ 0.32.

| Correlation pair | All tasks | Sustained only | Speech only |
|---|---|---|---|
| Signal-level slope ↔ ΔVcw range | 0.02 | **0.32** | 0.03 |
| Signal-level range ↔ ΔVcw range | −0.25 | −0.02 | −0.10 |
| F0 std ↔ flow std | 0.25 | 0.00 | 0.21 |
| F0 mean ↔ %RC (Zocco) | 0.22 | 0.24 | **0.30** |

The strongest cells are the signal-level slope with the volume excursion in sustained tasks, F0
variability with flow variability (in speech, where intonation and breathing both vary) and mean F0
with %RC (higher voices lean a little more on the rib cage: a difference between speakers, not a
change within one voice). The June "energy ↔ volume" headline is
gone: recording duration drove both sides.

> **Plot reference**: `global_scatter_plots.pdf`, `global_correlation_matrix.pdf`,
> `global_correlation_sustained.pdf`, `global_correlation_speech.pdf`

---

## 2. Within-Segment Correlations

### Frame-level signal level ↔ volume: the one consistent link

| Pair | Median r | Mean r | Range | n |
|---|---|---|---|---|
| Signal level ↔ ΔVcw | **0.380** | 0.306 ± 0.502 | [−0.99, 0.99] | 479 |
| F0 ↔ Flow CW | −0.051 | −0.034 ± 0.232 | [−0.78, 0.90] | 479 |
| Signal level ↔ Flow CW | −0.043 | −0.044 ± 0.230 | [−0.75, 0.86] | 479 |

By task family (notebooks n°3 and n°4): in sustained phonation the signal level follows the volume
(mean r ≈ +0.55; median 0.61; r = 0.63 for `a_2`/`a_3` with a mixed model, notebook n°11), i.e. the voice
weakens as the lungs empty; in the glide `a_7`, F0 and volume are strongly linked (r ≈ −0.89) because the subject sweeps pitch on purpose; in connected
speech the links are weak (|r| ≤ 0.08 on average over the speech tasks).

F0 and flow are uncorrelated within recordings (median r ≈ −0.05): healthy subjects keep their pitch
stable while the lung volume declines.

> **Plot reference**: `within_segment_correlation_distributions.pdf`

### Time-resolved sliding correlation

With a 0.5-second sliding window on sustained tasks, the mean correlation between signal level and
volume is about **+0.06**: close to zero on short time scales. The link of the table above is a slow
trend over the whole breath, not a moment-to-moment coupling.

> **Plot reference**: `time_resolved_aggregate.pdf`

---

## 3. FRC Crossing Analysis

Sustained phonation (`a_2` = A-LONG, `a_3` = A-SOFT) is split where the chest-wall volume passes the
subject's resting FRC (baseline-derived; 58 of 65 segments cross it, 7 use the onset proxy), and each
feature is compared above vs below. The glide `a_7` (A-GLIDE) is excluded: its deliberate pitch sweep
confounds any F0 "shift".

**Control:** each vowel is also split at the crossing position (as a fraction of its duration) of
another vowel, 200 times; a shift is FRC-specific only if the true split beats the shuffled ones.

| Feature | Median shift (below − above) | d at the true crossing | d at shuffled crossings (95 %) | p |
|---|---|---|---|---|
| F0 | +0.7 Hz | 0.21 | 0.12 [0.00, 0.26] | 0.12 |
| Signal level | **−1.6 dB** | **−1.16** | −1.13 [−1.40, −0.69] | 0.40 |
| Rib-cage volume share | **+0.008** | **+1.19** | +1.21 [1.12, 1.30] | 0.66 |
| %RC (Zocco) | −0.05 | −0.38 | −0.30 [−0.48, −0.12] | 0.20 |

(Control on the 57 recordings with a genuine crossing, 38 subjects; the stratified analysis of
notebook n°4 on 63 segments gives d = 0.21, −1.17, +1.13, −0.32. With FRC taken from the quiet breaths
of the same acquisition instead of the separate baseline, 64 vowels cross FRC and every p stays ≥ 0.08;
mixed models with one random intercept per subject find no FRC-specific excess; notebook n°11.)

### Interpretation

**The two large shifts are not FRC events.** The signal level drops and the rib-cage volume share
rises in every demographic group, but splitting the vowel at a shuffled position gives the same
shifts: they follow the progression of the breath. The volume share rises in any exhale by geometry
(the rib cage gives a bit more than half of the expired air but holds about 70 % of the volume).

**The compartmental strategy does not change at FRC.** With Zocco's definition the %RC only dips
slightly (d ≈ −0.4), and about as much at shuffled split positions (p = 0.20).

**F0 barely shifts** (d ≈ 0.2) once the glissando is excluded. The men drift slightly upwards
(d ≈ 0.4), and the shuffled splits reproduce it too (p = 0.70).

> **Plot reference**: `frc_shifts.pdf`, `frc_paired_scatter.pdf`, and notebook n°4
> (`M2_stratified/frc_split_control.csv`)

---

## Implications for Predictive Modeling (M3/M4)

**Audio → Respiratory prediction**: the continuous %RC is not recoverable frame by frame from audio
(R² ≈ 0 with either definition; notebooks n°5 and n°8). The binary above/below-FRC state is readable
(notebook n°6: AUC 0.72 per frame, 0.97 per half vowel), mostly through the spectral level (MFCC-0)
and the signal level, not pitch (F0 alone 0.53). But the frame's position in the recording alone gives
0.92, and shuffled crossings give almost the same audio AUC (0.70, p = 0.19): the voice reads how far
the breath has progressed. Only at the half-vowel scale does the true FRC beat the shuffled positions
(0.97 vs 0.92, p = 0.01), and only with the baseline FRC: with the FRC of the same acquisition the
advantage is no longer significant (0.95 vs 0.92, p = 0.16; notebook n°11).

**Respiratory → Audio**: there is no compartmental or acoustic event at FRC. The readable relation is
the slow common decline of signal level and lung volume within a sustained exhale (CCA 0.47 on
held-out subjects, 0.10 once each recording's straight-line trend is removed; notebook n°8). In
reading, a weak frame-level coupling beats phase-randomised surrogates in 15 of 35 subjects (the
colleague's pipeline with its feature blocks revised in December 2026, notebook n°8).

**Task-type distinction**: sustained vowels, the glissando (`a_7`) and connected speech have different
coupling regimes. The glissando is the only task with strong f0↔volume coupling (a volitional pitch
sweep) and is analysed separately.

**Singers**: trained singers learn to keep the pressure under the vocal folds steady while the lungs
empty (*appoggio*); they are the natural test of the shared level-volume trend.

---

## File Reference

All outputs are in `data_target/healthy_subjects/m2_correlation/` (regenerated 2026-12-02 on the 540 files; copies of the 536-file and 550-file runs in `m2_correlation_v3_536/` and `m2_correlation_v3_550/`, version 2 in `m2_correlation_v2/`):

| File | Content |
|---|---|
| `global_summary.csv` | Summary statistics per subject × task |
| `global_correlation_matrix.pdf` | Audio ↔ OEP correlation heatmap (all tasks, with duration) |
| `global_correlation_sustained.pdf` | Heatmap — sustained tasks only |
| `global_correlation_speech.pdf` | Heatmap — connected speech only |
| `global_scatter_plots.pdf` | Key scatter plots with regression stats |
| `within_segment_correlation_distributions.pdf` | Per-recording correlation histograms |
| `time_resolved_aggregate.pdf` | Sliding-window correlation distribution |
| `time_resolved/*.pdf` | Per-subject time-resolved plots |
| `frc_shifts.pdf` | Above vs below FRC shift histograms (F0, signal level, volume share, %RC) |
| `frc_paired_scatter.pdf` | Paired above/below FRC comparisons |
| `frc_analysis.csv` | Raw FRC crossing data |
| `sex_stratified_heatmaps.pdf`, `sex_stratified_scatter.pdf`, `sex_partial_correlations.csv` | Level 4 |
| `lag_cross_correlation.pdf`, `lag_distributions.pdf`, `lag_analysis.csv` | Level 5 (flow → signal level / F0 lags) |
| `breath_group_evolution.pdf`, `breath_group_correlations.pdf`, `breath_group_analysis.csv` | Level 6 (text reading) |
| `mfcc_oep_heatmap_*.pdf`, `mfcc_oep_boxplots.pdf`, `mfcc_respiratory_correlations.csv` | Level 7 |
| `m2_report.txt` | Text summary |

The shuffled-crossing control is in `data_target/healthy_subjects/M2_stratified/frc_split_control.csv`.
