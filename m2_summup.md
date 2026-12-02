# M2 — Exploratory Correlation Analysis: Key Findings

**Study**: Respiratory-Acoustic Coupling during Phonation
**Data**: 542 recordings, 40 healthy subjects, 15 vocal tasks (paired corpus, feature version 4; 13 more files set aside by the synchronisation audit)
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
> (§7b).
>
> **Corpus version 4 (2026-12-02).** The `start`/`stop` times of the timing sheets count from the falling
> edge of `sync_signal.wav`, 1.5 s before render time, so every analysis window of versions 1 to 3 closed
> about 1.45 s before the end of phonation (the sentences kept only their first second). The corpus was
> re-extracted with the sheet times moved by +1.5 s (notebook n°10 §8); the same audit now sets aside 13 of
> the 555 extracted files. Numbers come from `scripts/m2_correlation.py` (outputs regenerated 2026-12-02 on
> the 542 files) and notebooks n°3, n°4, n°11.

---

## 1. Global Cross-Domain Correlations (one value per recording)

Between recordings, audio and breathing summaries barely relate: every |r| ≤ 0.38.

| Correlation pair | All tasks | Sustained only | Speech only |
|---|---|---|---|
| Signal-level slope ↔ ΔVcw range | 0.26 | 0.21 | **0.30** |
| Signal-level range ↔ ΔVcw range | −0.34 | 0.17 | −0.33 |
| F0 std ↔ flow std | 0.34 | −0.01 | 0.08 |
| F0 mean ↔ %RC (Zocco) | 0.28 | 0.26 | **0.38** |

The strongest cells are mean F0 with %RC (higher voices lean a little more on the rib cage: a
difference between speakers, not a change within one voice), the signal-level range with the volume
excursion and F0 variability with flow variability (both mostly differences between task families: the
whole sentences have wide level ranges, small excursions and variable flow), and the signal-level slope
with the volume excursion (a length effect: recordings that use more air last longer, and a slope in dB
per second is flatter over a longer recording). The June "energy ↔ volume" headline is
gone: recording duration drove both sides.

> **Plot reference**: `global_scatter_plots.pdf`, `global_correlation_matrix.pdf`,
> `global_correlation_sustained.pdf`, `global_correlation_speech.pdf`

---

## 2. Within-Segment Correlations

### Frame-level signal level ↔ volume: the one consistent link

| Pair | Median r | Mean r | Range | n |
|---|---|---|---|---|
| Signal level ↔ ΔVcw | **0.466** | 0.400 ± 0.407 | [−0.99, 0.95] | 534 |
| F0 ↔ Flow CW | −0.054 | −0.048 ± 0.211 | [−0.77, 0.73] | 534 |
| Signal level ↔ Flow CW | −0.086 | −0.079 ± 0.207 | [−0.70, 0.72] | 534 |

By task family (notebooks n°3 and n°4): in sustained phonation the signal level follows the volume
(mean r ≈ +0.59; median 0.61; r = 0.63 for `a_2`/`a_3` with a mixed model, notebook n°11), i.e. the voice
weakens as the lungs empty; in the glide `a_7`, F0 and volume are strongly linked (r ≈ −0.81) because the subject sweeps pitch on purpose. In the
sentences, now analysed whole, F0 and the signal level fall with the volume (F0 r ≈ 0.33 to 0.46, level
0.14 to 0.46), the declination of a sentence; version 3 kept only their first second and saw no link
(|r| ≤ 0.08). The reading stays weaker (0.22 and 0.27), since each breath group restarts the decline.

F0 and flow are uncorrelated within recordings (median r ≈ −0.05): healthy subjects keep their pitch
stable while the lung volume declines.

> **Plot reference**: `within_segment_correlation_distributions.pdf`

### Time-resolved sliding correlation

With a 0.5-second sliding window on sustained tasks, the mean correlation between signal level and
volume is about **+0.09**: close to zero on short time scales. The link of the table above is a slow
trend over the whole breath, not a moment-to-moment coupling.

> **Plot reference**: `time_resolved_aggregate.pdf`

---

## 3. FRC Crossing Analysis

Sustained phonation (`a_2` = A-LONG, `a_3` = A-SOFT) is split where the chest-wall volume passes the
subject's resting FRC (baseline-derived; 62 of 68 segments cross it, 6 use the onset proxy), and each
feature is compared above vs below. The glide `a_7` (A-GLIDE) is excluded: its deliberate pitch sweep
confounds any F0 "shift".

**Control:** each vowel is also split at the crossing position (as a fraction of its duration) of
another vowel, 200 times; a shift is FRC-specific only if the true split beats the shuffled ones.

| Feature | Median shift (below − above) | d at the true crossing | d at shuffled crossings (95 %) | p |
|---|---|---|---|---|
| F0 | +1.0 Hz | 0.19 | 0.06 [−0.08, 0.18] | 0.03 |
| Signal level | **−1.9 dB** | **−1.21** | −1.23 [−1.44, −1.02] | 0.56 |
| Rib-cage volume share | **+0.008** | **+1.33** | +1.32 [1.24, 1.41] | 0.47 |
| %RC (Zocco) | −0.05 | −0.34 | −0.20 [−0.32, −0.05] | 0.02 |
| Flow CW | +0.02 L/s | +0.57 | +0.51 [0.17, 0.65] | 0.30 |

(Control on the 61 recordings with a genuine crossing, 38 subjects; the stratified analysis of
notebook n°4 on 66 segments gives d = 0.19, −1.25, +1.30, −0.26, +0.56. With FRC taken from the quiet
breaths of the same acquisition instead of the separate baseline, 66 vowels cross FRC: level, share and
flow stay inside their bands (p ≥ 0.27), F0 gives p = 0.06 and %RC p = 0.015; mixed models with one
random intercept per subject: notebook n°11.)

### Interpretation

**The large shifts are not FRC events.** The signal level drops, the rib-cage volume share rises and
the expiratory flow slows down (a new effect of the whole vowels, whose last second and a half is where
the speaker runs out of air) in every demographic group, but splitting the vowel at a shuffled position
gives the same shifts: they follow the progression of the breath. The volume share rises in any exhale by geometry
(the rib cage gives a bit more than half of the expired air but holds about 70 % of the volume).

**The compartmental strategy barely changes at FRC.** With Zocco's definition the %RC only dips
slightly (d ≈ −0.3). The dip is a little larger at the true crossing than at shuffled split positions
(p = 0.02, and 0.015 with the in-task FRC), but not after a Holm correction over the features tested
(adjusted p ≥ 0.08): a candidate for a test fixed in advance on new data, not a finding.

**F0 barely shifts** (d ≈ 0.2) once the glissando is excluded. At the true crossing it sits at the edge
of the shuffled band with the baseline FRC (p = 0.03), not with the in-task FRC (p = 0.06). The men
drift slightly upwards (d ≈ 0.5), and the shuffled splits reproduce it (p = 0.17).

> **Plot reference**: `frc_shifts.pdf`, `frc_paired_scatter.pdf`, and notebook n°4
> (`M2_stratified/frc_split_control.csv`)

---

## Implications for Predictive Modeling (M3/M4)

**Audio → Respiratory prediction**: the continuous %RC is not recoverable frame by frame from audio
(R² ≈ 0 with either definition; notebooks n°5 and n°8). The binary above/below-FRC state is readable
(notebook n°6: AUC 0.72 per frame, 0.97 per half vowel), mostly through the spectral level (MFCC-0)
and the signal level, not pitch (F0 alone 0.52). But the frame's position in the recording alone gives
0.925, and shuffled crossings give almost the same audio AUC (0.71, p = 0.29): the voice reads how far
the breath has progressed. At the half-vowel scale, where corpus version 3 found the true FRC beating the
shuffled positions (p = 0.01), the whole vowels show no significant advantage (0.97 vs 0.95, p = 0.085;
0.16 with the FRC of the same acquisition; notebooks n°6 and n°11).

**Respiratory → Audio**: there is no clear compartmental or acoustic event at FRC. The readable relation
is the slow common decline of signal level and lung volume within a sustained exhale (CCA 0.48 on
held-out subjects, 0.15 once each recording's straight-line trend is removed; notebook n°8). In
reading, a weak frame-level coupling beats phase-randomised surrogates in 14 of 35 subjects (the
colleague's pipeline with its feature blocks revised in December 2026, notebook n°8).

**Task-type distinction**: sustained vowels, the glissando (`a_7`) and connected speech have different
coupling regimes. The glissando is the only task with strong f0↔volume coupling (a volitional pitch
sweep) and is analysed separately.

**Singers**: trained singers learn to keep the pressure under the vocal folds steady while the lungs
empty (*appoggio*); they are the natural test of the shared level-volume trend.

---

## File Reference

All outputs are in `data_target/healthy_subjects/m2_correlation/` (regenerated 2026-12-02 on the 542 files of corpus version 4; the version-3 runs on 540, 536 and 550 files in `m2_correlation_v3_540/`, `m2_correlation_v3_536/` and `m2_correlation_v3_550/`, version 2 in `m2_correlation_v2/`):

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
