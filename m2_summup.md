# M2 — Exploratory Correlation Analysis: Key Findings

**Study**: Respiratory-Acoustic Coupling during Phonation
**Data**: 550 recordings, 39 healthy subjects, 15 vocal tasks (paired corpus, feature version 3)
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
> inside each render. Numbers come from `scripts/m2_correlation.py` (outputs regenerated 2026-12-01 on
> version 3) and notebooks n°3, n°4.

---

## 1. Global Cross-Domain Correlations (one value per recording)

Between recordings, audio and breathing summaries barely relate: every |r| ≤ 0.33.

| Correlation pair | All tasks | Sustained only | Speech only |
|---|---|---|---|
| Signal-level slope ↔ ΔVcw range | 0.02 | **0.32** | 0.03 |
| Signal-level range ↔ ΔVcw range | −0.24 | −0.01 | −0.09 |
| F0 std ↔ flow std | 0.24 | 0.00 | 0.21 |
| F0 mean ↔ %RC (Zocco) | 0.21 | 0.27 | **0.29** |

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
| Signal level ↔ ΔVcw | **0.376** | 0.298 ± 0.507 | [−0.99, 0.99] | 489 |
| F0 ↔ Flow CW | −0.052 | −0.038 ± 0.235 | [−0.85, 0.90] | 489 |
| Signal level ↔ Flow CW | −0.049 | −0.051 ± 0.236 | [−0.83, 0.86] | 489 |

By task family (notebooks n°3 and n°4): in sustained phonation the signal level follows the volume
(mean r ≈ +0.54; median 0.62), i.e. the voice weakens as the lungs empty; in the glide `a_7`, F0 and
volume are strongly linked (r ≈ −0.84) because the subject sweeps pitch on purpose; in connected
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
subject's resting FRC (baseline-derived; 57 of 64 segments cross it, 7 use the onset proxy), and each
feature is compared above vs below. The glide `a_7` (A-GLIDE) is excluded: its deliberate pitch sweep
confounds any F0 "shift".

**Control:** each vowel is also split at the crossing position (as a fraction of its duration) of
another vowel, 200 times; a shift is FRC-specific only if the true split beats the shuffled ones.

| Feature | Median shift (below − above) | d at the true crossing | d at shuffled crossings (95 %) | p |
|---|---|---|---|---|
| F0 | +0.7 Hz | 0.23 | 0.16 [0.03, 0.29] | 0.15 |
| Signal level | **−1.6 dB** | **−1.17** | −1.14 [−1.42, −0.47] | 0.45 |
| Rib-cage volume share | **+0.008** | **+1.24** | +1.26 [1.18, 1.35] | 0.65 |
| %RC (Zocco) | −0.05 | −0.36 | −0.30 [−0.46, −0.13] | 0.23 |

(Control on the 56 recordings with a genuine crossing, 37 subjects; the stratified analysis of
notebook n°4 on 62 segments gives d = 0.22, −1.18, +1.18, −0.30.)

### Interpretation

**The two large shifts are not FRC events.** The signal level drops and the rib-cage volume share
rises in every demographic group, but splitting the vowel at a shuffled position gives the same
shifts: they follow the progression of the breath. The volume share rises in any exhale by geometry
(the rib cage gives a bit more than half of the expired air but holds about 70 % of the volume).

**The compartmental strategy does not change at FRC.** With Zocco's definition the %RC only dips
slightly (d ≈ −0.3), and just as much at shuffled split positions (p = 0.23).

**F0 barely shifts** (d ≈ 0.2) once the glissando is excluded. The men drift slightly upwards
(d ≈ 0.4), and the shuffled splits reproduce it too (p = 0.77).

> **Plot reference**: `frc_shifts.pdf`, `frc_paired_scatter.pdf`, and notebook n°4
> (`M2_stratified/frc_split_control.csv`)

---

## Implications for Predictive Modeling (M3/M4)

**Audio → Respiratory prediction**: the continuous %RC is not recoverable frame by frame from audio
(R² ≈ 0 with either definition; notebooks n°5 and n°8). The binary above/below-FRC state is readable
(notebook n°6: AUC 0.71 per frame, 0.96 per half vowel), mostly through the spectral level (MFCC-0)
and the signal level, not pitch (F0 alone 0.56). But the frame's position in the recording alone gives
0.92, and shuffled crossings give almost the same audio AUC (0.67, p = 0.13): the voice reads how far
the breath has progressed. Only at the half-vowel scale does the true FRC beat the shuffled positions
(0.96 vs 0.91, p = 0.05), a small, borderline FRC-specific hint to confirm on new data.

**Respiratory → Audio**: there is no compartmental or acoustic event at FRC. The readable relation is
the slow common decline of signal level and lung volume within a sustained exhale (CCA 0.47 on
held-out subjects, 0.11 once each recording's straight-line trend is removed; notebook n°8). In
reading, a weak frame-level coupling beats phase-randomised surrogates in 14 of 37 subjects (the
colleague's pipeline, notebook n°8).

**Task-type distinction**: sustained vowels, the glissando (`a_7`) and connected speech have different
coupling regimes. The glissando is the only task with strong f0↔volume coupling (a volitional pitch
sweep) and is analysed separately.

**Singers**: trained singers learn to keep the pressure under the vocal folds steady while the lungs
empty (*appoggio*); they are the natural test of the shared level-volume trend.

---

## File Reference

All outputs are in `data_target/healthy_subjects/m2_correlation/` (regenerated 2026-12-01 on version 3; version-2 copies in `m2_correlation_v2/`):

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
