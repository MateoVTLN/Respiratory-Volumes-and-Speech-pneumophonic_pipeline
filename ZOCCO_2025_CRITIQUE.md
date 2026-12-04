# Critical review of the Zocco 2025 thesis

Starting point for our own thesis: what the previous work did, what is wrong or untested, the evidence,
and what we do instead. New entries are added whenever a later analysis finds one.

**Sources read (2 December 2026).** The thesis PDF (`docs/2026_3_Zocco_Tesi_compressed.pdf`, 190 pages);
her Python notebooks (`M:\A_THESIS_POLIMI_M2\notebooks\Bianca's` and the copies in the speech archive);
her result workbooks inside the two archives (`breathing acquisitions/Analysis.xlsx`, `AL_CROSS.xlsx`,
`AG_CROSS.xlsx`, `R_CROSS.xlsx`, `VOWELS.xlsx`, `DSI_AVQI.xlsx`, one `capacità_vitale.xlsx` per subject;
speech side `Analysis.xlsx`, `Analysis_Acoustic*.xlsx`, `results_glissato.xlsx`); the two protocol
documents `COMPLETE_PROTOCOL.docx` and `simple_protocol.docx`.

**Not available.** Her OEP processing and statistics ran in a custom MATLAB pipeline (thesis §3.8) that
was not handed over: the archives hold only two short scripts (`QBAll.m`, `prova.m`). Her respiratory
parameters (duty cycle, end-expiratory and end-inspiratory volumes, phase angles, FRC crossing times) can
be read from her Excel files but not regenerated.

Status: **verified** means we checked it in her code, her text or our data; **to verify** means it is
likely but not yet checked on her numbers.

## 1. Research question not addressed directly

1.1 **No acoustic to respiratory association is ever tested.** The stated aim is the quantitative
relation between respiratory kinematics and acoustic output, but every analysis compares groups (sex,
age) or phases (above/below FRC, glide parts) in each domain separately, with Wilcoxon tests. No
correlation, regression or model links a respiratory variable to an acoustic one, within or across
subjects, although her per-subject sheets hold both on the same row. Verified (thesis chapters 3 to 6).
*Our work:* within-recording coupling, mixed models, multivariate coupling (notebooks n°3, n°8, n°11),
and the breath-group and phrase analyses (notebook n°12).

1.2 **Most of the connected speech is unused.** For the text reading, the respiratory analysis keeps only
the first breath (§3.7.1); the other breath groups (median 16 per reader in our corpus) are discarded,
and the acoustic analysis is the mean F0 and HNR over the whole passage. Verified. *Our work:* every
breath group, compared at its onset (notebook n°12).

1.3 **Two recorded tasks are left for future work.** The five phrases ("reserved for future work",
§3.7.6) were designed for phonetic contrasts (all voiced, rich in voiceless plosives, rich in nasals,
question with hard attacks), and A-SOFT (the pianissimo /a/) served only to compute the DSI (§3.7.7).
Verified. *Our work:* phrases in notebook n°12; A-SOFT against A-LONG in notebook n°14 (the soft vowel is
breathier and spends 20 % more air per second at the same lung volumes; the rib cage's share barely moves).

1.4 **The recorded protocol is a subset of the written one.** `COMPLETE_PROTOCOL.docx` lists ten /a/ tasks
(comfortable, longest, pianissimo, fortissimo, lowest, highest, ascending and descending glide, ascending
and descending scale) and six pneumo-phono-articulatory tasks (a long /s/ and fast syllable repetitions). For the 40 subjects only the longest, pianissimo and
ascending-glide /a/ were kept (`a_2`, `a_3`, `a_7`, plus `a` from the vowel series); only one session
outside the cohort (May 2025) has the full set. The fortissimo and the lowest and highest /a/ "neither soft
nor loud" would have separated pitch from level, the question the glide leaves open (notebook n°13).
Verified (renders and OEP files on M:).

## 2. Synchronisation and timing

2.1 **Audio cut with the trigger of the separate sync file.** Her notebooks find the trigger in
`sync_signal.wav` (`librosa.onset.onset_detect(...)[1]`) and use it to index the task render. In the
healthy renders the sync pulse sits at 1.5 to 2.5 s (falling edge 2.5 s) while in `sync_signal.wav` it
sits at 0.5 to 1.5 s, so audio boundaries placed this way are 1.0 s early with respect to the OEP. Our
corpus versions 1 and 2 had the same offset (fixed in version 3, `REVIEW_2026-11.md`). Code verified; the
effect on her above/below FRC acoustic numbers is to verify on one subject (her crossing times come from
the missing MATLAB code). Her glide analysis is not affected: in `AG_CROSS.xlsx` her OEP times of the glide
split equal ours within 3 ms for 34 subjects (notebook n°13 §2).

2.2 **OEP sample rate typed by hand in each notebook** (60 Hz in one, 50 Hz in another), while the
exported files are at 50 or 100 Hz depending on the acquisition. A wrong value stretches the OEP time
axis. Verified in code; our extractor reads the rate from each file.

2.3 **Undocumented time origin of the timing sheets.** The `start` and `stop` columns of every
`<ID>_audio.xlsx` are seconds after the falling edge of `sync_signal.wav` (1.5 s), which is what her
notebooks print ("the audio waveform starts X after the falling edge"); nothing in the sheets or the
thesis says so. Read as render times, they put every window 1.5 s early: in 39 of 40 subjects and every
task, phonation in the render starts 1.50 s after `start` (interquartile range ±0.02 s) and ends 1.44 s
after `stop` (`scripts/audit_cohort_timing.py`, notebook n°10 §8). Her own cuts used the same
origin, so her audio windows were consistent with it; our corpus versions 1 to 3 were not, and lost the
last 1.45 s of every task (corrected in version 4, the live corpus since 2 December 2026). Verified.

2.4 **Interactive, per-subject processing.** Windows are confirmed by keyboard prompts or sliders and
results are written into Excel at a hand-computed row index (`startrow=row_idx`). The analysis cannot be
re-run headless, and a row offset would attribute values to the wrong subject. Verified in code.

## 3. Above/below FRC analysis (A-LONG and R)

3.1 **FRC state is confounded with time in the breath.** Above FRC is always the early part of the
exhale and below FRC the late part, so any drift during phonation (F0 creeping up, signal level and
spectral level falling, more perturbation at the end) shows up as an FRC effect. Her conclusion that the
voice is noisier and F0 higher below FRC "consistently across all groups" (§5.4) is reproduced by
shuffled crossing points: in our corpus the excess over shuffled splits is about zero for every feature,
and the only FRC-specific hint (whole-half classifier) does not survive the choice of FRC reference
(p = 0.01 with the separate baseline, 0.16 with the in-task resting level). Verified on our pipeline
(notebooks n°6 and n°11, `REVIEW_2026-11.md`), not on her numbers.

3.2 **FRC reference.** FRC is taken as the end-expiratory level of quiet breathing (§3.7.2). We found that
the separate baseline acquisition can sit about 1 L away from the resting level inside the task
acquisition, and that the in-task level matches the lab's breath marks (notebook n°11 §1). Her
`FRC_Value_Used` column can be compared with both references. To verify.

3.3 **Interpretation beyond the data.** "Compensatory laryngeal tension as respiratory support
decreases" and "respiratory fatigue" (§5.4, §5.5) are offered as causes of the late-phase changes, but
nothing in the design separates them from the plain time course of a maximal phonation.

## 4. A-GLIDE: pitch and rib cage

4.1 **"Higher F0 reached through more rib-cage recruitment rather than more flow"** (abstract, §5.6) is
her most interesting acoustic to respiratory claim, but the second part of the glide (P2) is always later
in the breath, higher, and of higher signal level (the glide is also a crescendo), and in the notebook example P2 lasts
2.0 s against 8.1 s for P1. The %RC rise in P2 is therefore confounded with time, lung volume and
signal level. Needs the same split applied to a flat-pitch vowel (A-LONG) as a time control, with signal
level as a covariate. **Tested (notebook n°13, 2 to 4 December 2026).** With her own split times, read from
`AG_CROSS.xlsx`, our paired files reproduce her %RC of P1 and P2 (r = 0.98, median difference under 1
percentage point) and her result (49 % to 64 %, p = 0.001, 35 glides). The same subjects' A-LONG, cut where
the same volumes of air have been expired, shows no rise (−0.10); the difference, +0.21, holds in 23 of 30
subjects (p = 0.0006, Holm 0.002), also at matched lung volume and with a split at half of the glide's air.
So the observation survives the time control. Its reading does not: P2 has a 5.5 dB higher signal level as well as an
8.5-semitone higher pitch, the effect halves and loses significance once the level change enters the model, and its
size follows neither the pitch rise nor the level rise across subjects. "More rib cage in the high part of the glide, where the signal
level is also higher" is supported; "higher F0 through more rib cage" is not shown. Her glide times are seconds
after the falling edge of `sync_signal.wav`, like the timing sheets (render time minus 1.5 s).

4.2 **The split point** is the main peak of a novelty function on the log spectral centroid, confirmed
with a slider. A centroid jump marks a change of spectrum (often a register change), not a pitch midpoint,
so P1 and P2 are not "lower" and "upper" halves of the range in any controlled sense. Verified in code;
the centroid is computed on audio loaded at 22.05 kHz and down-sampled to about 1.3 values per second, so the
split has a resolution of about 0.7 s. In practice the result does not depend on it: a split where half of
the glide's air has been spent gives the same rib-cage change (notebook n°13 §3). Many glides also reach their
top early and hold it, so P2 is often a held high note rather than a rising one.

4.3 **Flow is semi-quantitative** (validated on 4 subjects, see 7.1), so "rather than more flow" rests on
the weakest of her measures. Within a subject the scaling cancels, and the mean flow indeed does not change
between P1 and P2 (−0.04 L/s, p = 0.15), nor differently from the A-LONG control (p = 0.23): that part of the
claim holds. A side issue: her glide F0 values come from the 50 to 500 Hz pitch setting (5.2), while 8 of
35 glides spend part of their time above 500 Hz, up to about 900 Hz.

## 5. Acoustic measures

5.1 **Noise reduction before voice-quality measures.** Spectral gating (`noisereduce`, stationary,
prop_decrease up to 0.95) is applied before Praat computes HNR, jitter and shimmer. Gating removes the
noise floor that HNR measures and alters amplitude perturbation, so these values are not comparable with
clinical norms. Verified in code.

5.2 **Pitch range and formant settings.** The thesis says F0 was "optimized for the expected pitch range
of the subject" (§3.5.3), but the code uses 50 to 500 Hz for every subject; formants use 5 formants up to
5000 Hz for everyone (Praat's usual setting for women is 5500 Hz). Verified in code.

5.3 **Signal level is uncalibrated.** No calibration tone was recorded, so intensity values are relative
to each recording chain (our vocabulary: "signal level, relative RMS, uncalibrated").

5.4 **Trill modulation rate is unreliable.** The rate is the largest peak of the detrended RMS envelope
spectrum between 0.1 and 30 Hz; many subjects come out at 29.6 to 29.95 Hz, the upper edge of the search
band, and some halves at 11 to 13 Hz. Verified (`R_separated.ipynb` output).

## 6. Clinical indices used to call the cohort normophonic

6.1 **DSI equation printed with wrong coefficients.** Eq. 3.5 gives 0.3·MPT + 0.05·F0max − 0.07·Imin
− 0.95·Jitter + 12.4; Wuyts et al. (2000) use 0.13, 0.0053, −0.26 and −1.18. Her notebooks use the
correct coefficients. Verified.

6.2 **DSI inputs.** In the notebooks MPT is the duration of the analysed file, F0-high the highest F0 of
that same file and I-low the minimum of an uncalibrated Praat intensity. The clinical DSI needs the
maximum phonation time, the highest pitch the subject can reach and the softest phonation in dB SPL; with
no calibration tone the I-low term cannot be on the right scale. The discussion of "3 of 4 groups in the
red range" (§5.2) may be an artifact. The thesis cites the DSI-Praat script, so which inputs produced
`DSI_AVQI.xlsx` is to verify.

6.3 **AVQI equation printed incorrectly.** Eq. 3.6 gives CPPS a positive weight, so a clearer voice would
score worse; in the published AVQI v03.01 equation CPPS has a negative weight (to check against Barsties
and Maryn 2015 before citing). The AVQI notebook in the archive is empty, so how the values were obtained
is to verify. Reference [18] has a garbled title.

## 7. Respiratory measures

7.1 **Flow validation on 4 subjects** with one global factor k = 0.916, fitted on phonation and applied to
quiet breathing as well (§3.5.2, §5.1). She states the limit herself; absolute flows are semi-quantitative,
and between-subject flow comparisons inherit the uncalibrated subject-to-subject scaling.

7.2 **Vital capacity manoeuvres of uneven quality.** In one subject's workbook (S31) the inspiratory
capacity (3.14 L) exceeds the vital capacity (2.43 L); three subjects (S09, S14, S26) have an expiratory
reserve under 0.15 L, most likely a maximal expiration stopped early. Values in % of vital capacity are
therefore left out for S31 and to be read with care for the other three. Verified (notebook n°12 §2).

7.3 **Vowel order.** The five vowels were recorded in one file in a fixed order, so vowel and order
(adaptation through the file) are confounded (she notes it, §5.7).

## 8. Statistics

8.1 **No correction for multiple comparisons.** Wilcoxon signed-rank and rank-sum tests at α = 0.05
(§3.8) across dozens of parameters, several tasks, phases and four overlapping groupings (all, sex, age,
sex by age). Agreement "across all groups" is not independent evidence because the groups overlap.
Verified (methods text). She calls the results hypothesis-generating (chapter 6), which is the right
reading.

8.2 **Repeated measures handled only as pairs.** Paired Wilcoxon tests are correct for two phases of one
recording, but no analysis models several recordings per subject (for example A-LONG and A-SOFT, or many
breath groups). *Our work:* random intercept per subject (`effect_size.mixed_intercept_test`).

8.3 **Age analysis underpowered** (her own statement, chapter 6).

## 9. Not a critique: where she was right and we were wrong

- Her %RC is the volume-change contribution (VT,rc / VT,cw, Table 3.1); our early `pct_rc` (absolute
  share Vrc/Vcw) was the wrong quantity and produced the refuted "d = 1.28" claim. Her definition is now
  our `rc_contrib`.
- Excluding the glide from the FRC analysis matches her own choice (she splits A-LONG only).
