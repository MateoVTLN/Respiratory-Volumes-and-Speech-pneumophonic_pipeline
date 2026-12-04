# The November 2026 review in simple words

This document is a plain-language companion to `REVIEW_2026-11.md`, written on 28 November 2026. It covers
the same content but tells it as a story: what the project measures, what the June 2026 analyses
concluded, which problems a full re-check found in November 2026, how they were fixed, and what the
results say now. Each part says which section of the review it explains, so the two documents can be
read side by side. All the numbers come from the review and from the notebooks that were run again after
the fixes. File names and column names are written in code style so that they can be searched for.

---

## Newest: what changed on 2 December 2026

1. **Every analysed recording stopped about one and a half seconds too early, and the analyses now use
   the corrected corpus.** The timing sheets give the start and the end of each task counted from the end
   of the sync pulse in the separate file `sync_signal.wav`, which sits 1.5 s earlier than in the task's
   own audio file. The extraction read them as times in the task's audio file, so each analysed window
   closed 1.45 s before the voice stopped. The sentences kept only their first second and the held vowels
   lost their last and deepest part. In 63 files the window also began with 1.5 s of breathing in; most of
   them are soft vowels or the short question of the sentence task. The corpus was extracted again with
   the corrected times. This version 4 is now the one every notebook uses, and the version 3 files are kept
   in a backup folder. The timing test of 1 December was run again on it: two of the fifteen files set
   aside pass now that the whole vowel is analysed, so the analyses use 542 recordings. Notebook n°10,
   section 8, shows the evidence.
2. **What the whole vowels change in the results.** Three results moved. First, the classifier that
   compares the two halves of each vowel no longer does better at the real FRC crossing than at random
   cuts, even with the FRC taken from the separate recording: the last hint of an FRC effect came from the
   shortened vowels. Second, the share of the expired air that comes from the rib cage, Zocco's %RC, drops
   slightly more at the real crossing than at random cuts. The difference is small and does not survive
   the correction for the number of tests, so it is a lead to test on new data, not a result. Third, the
   flow of air slows down in the last part of each vowel, where the speaker runs out of air; random cuts
   show the same slowing, so it is not an FRC effect either. In the sentences, which are now analysed
   whole, the pitch and the signal level fall together with the lung volume. Notebooks n°4, n°6 and n°11
   show these numbers.
3. **First results where the voice clearly follows a breathing choice.** In the reading, readers breathe in
   more before the stretches of speech that turn out longer, and at the start of each stretch the pitch and
   the signal level jump back up by an amount that grows with the air just taken in. The comparison is
   between stretches of the same reader at the same moment, their start, so the slow fall inside one exhale
   that explained the FRC results cannot produce it. The guess that sentences full of voiceless consonants
   spend more air did not hold: the silent closures of consonants such as the double *p* and *t* of
   *zoppo* and *letto* hold the air back. Notebook n°12 shows all of it.
4. **The critiques of Zocco's thesis are kept in one place.** `ZOCCO_2025_CRITIQUE.md` lists what her
   thesis and code did, what is wrong or untested, and the evidence. It is meant as the starting point of
   the new thesis.
5. **Zocco's glide result holds against a control (4 December).** In the glide, where the voice slides from
   a low to a high pitch, she found that the rib cage pushes a larger share of the air in the high part.
   With her own split points our files give the same numbers, 49 % then 64 %. The same subject's long flat
   vowel, cut after the same amounts of air, shows no such rise, so the change is not just the progress of
   the breath. But in the high part of the glide the signal level is also higher, and the size of the
   change follows neither the rise in pitch nor the rise in signal level, so it cannot be said that pitch
   itself calls on the rib cage. The flow of air does not change. Notebook n°13 shows all of it.
6. **A softer voice spends more air, not less (4 December).** When the same person holds an /a/ in
   pianissimo instead of comfortably, at the same pitch and over the same part of the lungs, the signal
   level drops by about 3 dB, the voice gets noisier, and about 20 % more air goes out every second: the
   voice becomes breathier and less efficient. The share of the air pushed by the rib cage barely changes.
   At that rate, the higher signal level of the glide's high part would explain only about a third of the
   rib cage's extra share there. Notebook n°14 shows it.

## Start here: what changed on 1 December 2026

The work went further on 1 December, and this whole document has been brought up to date. If you read the
November version, the list below gives every change in a sensible reading order and says where to look.
The two sections that follow it tell the same story in more detail. Part 6 gives the new numbers and part 7
says what still stands.

1. **The breathing data was one second late.** The extraction misread where the synchronisation pulse sits
   in each audio file, so in corpus versions 1 and 2 the breathing data lagged the voice by one second. The
   whole corpus was extracted again and is now called version 3. Notebook n°10, section 6, shows the check.
2. **The timing of every file was then tested on its own.** In a correctly aligned file the voice almost
   never falls on an inspiration, because nobody can make a voiced sound while breathing in. 14 of the 550
   files failed this test and were set aside. Notebook n°10, section 7, shows the test and the 14 files.
3. **Four more recordings were found, and a 40th subject joined the corpus.** The lab keeps newer copies of
   the timing sheets, and they give sync times that the older copies lacked. Four of these recordings pass
   the same test, two of them from the subject who was missing until now. This subject is called S40, and
   the numbering of the other 39 subjects is now fixed in the code, so S01 to S39 are the same as before.
   The analyses now use 540 recordings from 40 subjects. Notebook n°10, section 7b, shows this step.
4. **A more accurate FRC level was tested.** Until now the FRC came from a separate quiet-breathing
   recording. It can also be read from the quiet breaths recorded just before each vowel, in the same
   acquisition. This second value matches the marks placed by hand by the lab, while the separate recording
   is more than half a litre off for six vowels. No conclusion changes. Notebook n°11, section 1, shows
   the comparison.
5. **The last hint of an FRC effect does not hold.** One classifier compares the two halves of each vowel
   and looked slightly better at the real FRC crossing than at random cuts. With the more accurate FRC
   level this advantage is no longer significant. Notebook n°6 shows the original result and notebook
   n°11, section 1d, the re-test.
6. **Each subject's two vowels are now treated as related.** Mixed models confirm the slow decline of the
   signal level with the lung volume and the slight dip of Zocco's %RC, and they find nothing specific to
   FRC. Notebook n°11, section 2, shows them.
7. **The colleague's two scripts were corrected.** The colleague has left the project. The constant phase
   angle was removed and the chest-wall volume, the signal level, MFCC-0 and Zocco's %RC were added to
   their feature groups. In the reading task the link they find becomes clearer, and in the held vowels it
   stays at zero. Notebook n°8, section 4, shows the new results.
8. **The CANTO notebook 02 was corrected.** Its vibrato regularity now uses the same measure as the
   repository module, and a wrong comment about a Praat setting was fixed. The notebook lives on the M:
   drive and carries a short note on the change; its previous version is kept in the folder
   `notebook_backup_2026-12-01`.
9. **Housekeeping.** The old June images of the `results/` folder, a stray copy of `data_target` inside
   `scripts/`, and a misplaced local copy of one healthy subject's raw data were deleted.

The notebook `results_summary.ipynb` gathers the main figures with all these changes included.

## Update of 1 December 2026, first part: the one-second delay

A further check found a timing error that affects every paired file. Each audio recording starts one
second before the synchronisation pulse, but the extraction assumed it started exactly with the pulse. As
a result, the breathing data was one second late compared with the voice in corpus versions 1 and 2.
Two independent tests confirm it. The pulse sits at the same place in all 660 audio files, and in the
reading task the voice overlaps with breathing in far less often once the breathing data is moved one
second earlier. The code has been fixed and the whole corpus was extracted again with exactly the same
audio windows. This corrected corpus is called version 3. Every script and notebook was run again on it,
and part 6 below gives the new numbers. The other parts describe the November re-check and keep its
numbers. The conclusions did not change, but two details did. The only hint of a real FRC effect became
weaker, and in the reading task a weak link between the voice and the breathing now appears from one
moment to the next in about a third of the subjects.

## Update of 1 December 2026, second part: timing audit, FRC level and two vowels per subject

Three further checks were made and are written up in the notebooks.

The first one tests the timing of every file on its own. Nobody can make a voiced sound while breathing
in, so in a correctly aligned file the voice should almost never fall on an inspiration. A new script
shifts the breathing data back and forth against the voice and looks for the shift where this happens
least. In 14 of the 550 files the voice clearly falls on inspirations and a shift of one to five seconds
would fix it, which means the timing sheet gave a wrong sync time for those files. These 14 files were
moved to a separate folder. The newer copies of the timing sheets kept by the lab then gave the sync times of
five recordings that had never been paired, two of them from the 40th subject, who was missing from the
corpus. Four of them pass the same test, so the analyses now use 540 recordings from 40 subjects. The new
subject is called S40, and the numbering of the other 39 is now fixed in the code so that it never changes.
Notebook n°10 shows the test.

The second one concerns the FRC level. Until now it came from a separate quiet-breathing recording made
before the tasks. It can also be measured from the quiet breaths recorded just before each vowel, inside
the same acquisition. This second value matches the marks placed by hand by the lab almost exactly, while
the separate recording is more than half a litre off for six vowels. With this better reference, every
conclusion stays the same, with one exception. The only result that looked specific to FRC, the classifier
that compares the two halves of each vowel, loses its advantage, which is no longer significant. Notebook
n°11 shows this.

The third one deals with the fact that each subject gives two vowels. A mixed model treats the two vowels
of the same person as related instead of independent. It confirms the slow decline of the signal level
with the lung volume and finds nothing specific to FRC.

At the same time the colleague's two scripts were corrected, since the colleague has left the project, and
the vibrato regularity of the CANTO notebook 02 was corrected and the notebook run again.

## In short

In June 2026, the analyses seemed to show two things. The voice seemed to change when the lungs went
below FRC, which is the lung volume at the end of a relaxed breath. The rib cage also seemed to change its
role at that moment.

The re-check of November 2026 found four problems behind these conclusions. One group of audio features
was shifted in time. One feature mostly measured the length of each recording. The rib-cage measure was
not the one Zocco used. And the voice changes that seemed linked to FRC turned out to follow the progress
of the breath, not the crossing of FRC itself.

All four problems were fixed and every analysis was run again. The healthy cohort now tells a simpler and
more solid story. During a long vowel, the signal level of the voice and the lung volume go down together.
Nothing special happens in the voice at FRC, and the voice cannot predict the breathing moment by moment.
This makes trained singers an interesting next step, because they learn to keep their voice steady while
their lungs empty.

---

## 1. What the project measures

This part explains section 1 of the review.

Two things are recorded at the same time while a person speaks or sings. The voice is recorded with a
microphone at 48,000 samples per second. The movement of the chest wall is recorded with OEP, which stands
for opto-electronic plethysmography. About 89 small reflective markers are placed on the torso and filmed
by infrared cameras, 50 or 100 times per second depending on the recording. From the positions of the
markers, the system computes the volume enclosed by the chest wall and splits it into parts called
compartments.

The thesis asks one question: does the voice carry information about how the person is breathing? It
continues the 2025 thesis of Bianca Zocco, which used the same lab, the same protocol and 40 healthy
subjects. The paired corpus built with this pipeline now holds 542 analysed recordings from all 40 subjects, in its
version 4 of 2 December, after the timing test.

### The words used everywhere

These terms appear in the code, in the notebooks and in the review.

- **Chest-wall volume.** This is the volume of the whole torso in litres, written Vcw. It is the sum of
  the rib-cage volume, written Vrc, and the abdomen volume, written Vab. In the OEP files, columns A and B
  add up to the rib cage, column C is the abdomen, and the column `tot_vol` is the whole chest wall.
- **Flow.** The flow is how fast a volume changes, in litres per second. A negative flow means that air is
  going out. There is one flow for the chest wall, one for the rib cage and one for the abdomen.
- **FRC.** FRC stands for functional residual capacity. It is the lung volume at the end of a normal,
  relaxed exhale, where the inward pull of the lungs and the outward spring of the chest wall cancel out.
  Above FRC, breathing out needs no effort, because the stretched tissues recoil on their own. Below FRC,
  the breathing muscles must actively push the air out.
- **Baseline.** Each subject also has a separate recording of quiet breathing, called the baseline. The
  FRC level of the subject is taken from it. It is the typical lowest volume reached at the end of each
  relaxed breath.
- **Above and below FRC.** A long vowel usually starts above FRC and ends below it. The analyses cut the
  vowel at the moment the chest-wall volume crosses the subject's resting FRC level, and compare the part
  before with the part after.
- **%RC.** This is the share of the breathing done by the rib cage. Two different definitions exist in the
  project, and part 4.3 explains why this matters.
- **Signal level.** This is how strong the audio signal is, computed from its root-mean-square amplitude
  and expressed in decibels. No calibration tone was recorded, so the level is relative and cannot be
  turned into a true sound pressure level. For this reason it is never called loudness. In the files it is
  stored as `rms_audio` and, in decibels, as `level_db`.
- **Sync pulse and falling edge.** A one-second electrical pulse is sent to the audio system and to the OEP
  system at the same time. The moment the pulse ends is called its falling edge, and it is used as the
  common time zero of both recordings.
- **Paired file.** For each subject and each task, the pipeline writes one file that holds the audio
  features and the OEP features on the same time grid. These files use the HDF5 format, which is designed
  for large arrays, and their names end in `.h5`.
- **Frame.** A frame is one 15-millisecond step of the audio analysis. At 48 kHz, 15 ms is 720 samples,
  which gives about 66.7 frames per second. Every feature in a paired file has one value per frame.
- **M1, M2 and M3.** These are the three milestones of the work. M1 builds the paired files. M2 looks for
  correlations between the voice and the breathing. M3 tries to predict the breathing from the voice.
- **Levels 1 to 7.** These are the seven analyses inside M2. Level 1 compares whole recordings with each
  other. Level 2 follows the features over time inside each recording. Level 3 compares the parts above
  and below FRC. Level 4 compares men and women. Level 5 looks for delays between the voice and the
  breathing. Level 6 looks at breath groups, which are stretches of speech said on a single breath.
  Level 7 looks at the MFCCs, which part 4.1 describes.
- **Tasks.** The vowels a, e, i, o and u are each held for about five seconds. The task `a_2` is the
  longest /a/ the person can hold, and `a_3` is a soft /a/. These two are the sustained tasks used for
  every FRC analysis. The task `a_7` is a glide, in which the person sweeps their pitch while holding the
  vowel. The task `r` is a rolled r, also called a trill. The tasks `f_1` to `f_5` are sentences, and
  `testo` is the reading of a text.
- **Groups.** Subjects are split by age, with the cut at 55 years, and by sex. This gives four groups:
  young men, young women, elder men and elder women, written YM, YF, EM and EF.
- **Cohen's d.** Cohen's d measures the size of an effect. It is the average shift between two conditions
  divided by how much that shift varies from one recording to another. A value of 0.2 is small, 0.5 is
  medium and 0.8 is large. In this project the shift is always computed as below FRC minus above FRC, so
  a negative d means that the feature is lower below FRC.
- **Correlation.** A correlation, written r, goes from −1 to +1. A value near zero means that there is no
  straight-line link between two quantities. A value near −1 or +1 means a strong link.
- **R².** This number says how much of the variation of a quantity a model can predict. A value of 1 is a
  perfect prediction. A value of 0 means the model does no better than always guessing the average, and a
  negative value means it does worse than that.
- **AUC.** This is the score of a classifier that has to choose between two classes. A value of 0.5 means
  it does no better than a coin flip, and a value of 1.0 means it is always right.
- **Shuffle test and p.** To check whether a result could appear by chance, the same analysis is repeated
  many times on data where the key information has been mixed up on purpose. The p-value is the share of
  these shuffled runs that do at least as well as the real data. A small p, such as 0.02, means that chance
  rarely matches the real result. A large p, such as 0.5, means that chance does just as well.

---

## 2. How the recordings become paired files

This part explains section 2 of the review.

The first milestone, M1, turns the raw recordings of each subject into paired files. Most of the work is
done in `paired_features.py`, in seven steps.

1. The pipeline loads the audio of each task, the OEP file of the same task, the recording of the sync
   pulse and an Excel sheet that gives the timing of each task.
2. It aligns the audio and the OEP on the falling edge of the sync pulse, whose time is written in the
   Excel sheet.
3. It cuts out the part where the person is producing sound, and removes the silence at the start and at
   the end automatically.
4. It computes the audio features every 15 ms. These include the pitch, called F0, the energy, the MFCCs
   and a few others.
5. It computes the OEP volumes and flows the way Zocco did. The volumes are filtered at 10 Hz to remove
   fast noise before the flows are computed, the flows are multiplied by the calibration factor of 0.916
   given in her thesis, and the chest wall is split into rib cage and abdomen.
6. It resamples the OEP signals onto the 15 ms audio grid, so that both have exactly one value per frame.
7. It reads the FRC level of the subject from the quiet-breathing baseline.

Each paired file then holds one column per feature, all of the same length. It also stores the full
spectrogram matrices and some information about the recording, such as the subject, the task, the OEP
rate, the sync offset and the FRC volume.

---

## 3. What the June analyses concluded

This part explains section 4 of the review. These were the conclusions before the re-check.

1. Removing the glide `a_7` from the sustained tasks removed a false pitch effect. In a glide, the person
   changes pitch on purpose, so it cannot be treated as a held vowel. Once the glide was set apart, the
   pitch shift between the parts above and below FRC fell from d = 0.60 to d = 0.15.
2. The rib-cage share seemed to rise below FRC, with d = 1.28 in every group. This was read as a sign that
   the body changes the way it uses the rib cage and the abdomen when it crosses FRC.
3. The rib-cage share could not be predicted from the audio frame by frame. Every model scored an R² below
   zero.
4. The voice seemed able to tell whether a frame was above or below FRC. The classifier reached an AUC of
   about 0.70 for single frames, and about 0.96 when the frames of each half of the breath were averaged
   together. It relied mostly on the signal level, which was called loudness at the time.
5. A canonical correlation analysis, or CCA, found a modest link of about 0.39 between the voice and the
   breathing. A CCA looks for the mix of audio features and the mix of breathing features that move
   together most closely. The colleague's stricter version of the test found a link of about zero on data
   the model had not seen.
6. Level 1 of M2 presented a correlation of −0.49 between the energy and the volume excursion as the
   strongest link across recordings. The volume excursion is how much the chest-wall volume changes during
   the recording, in other words how much air was used.

---

## 4. The four problems found by the re-check

This part explains section 5 of the review.

In November 2026 the whole repository was read again, and every suspected problem was tested directly on
the 550 paired files, so the numbers below are measured. The first four problems change the conclusions.
They come from code written during the June sessions. They could not be seen in the notebooks, because
each step looked reasonable on its own.

### 4.1 The MFCC columns were stretched in time

MFCCs, short for mel-frequency cepstral coefficients, are a set of numbers that describe the overall shape
of the spectrum in each frame. The first one, MFCC-0, mostly follows how strong the signal is.

The function that computed them let the audio library use its default step of 512 samples, while every
other feature uses a step of 720 samples. The pipeline then kept only as many MFCC frames as there were
720-sample frames. As a result, the MFCC columns of every paired file covered only the first 71 % of the
recording, stretched over the whole timeline. The end of each recording was missing, and the rest was out
of step with the breathing data.

This was checked by comparing MFCC-0 with the energy of each frame computed from the mel spectrogram,
which was stored with the right timing. The two should follow each other closely. With the stored columns,
the median correlation was only 0.35. After the stored MFCC matrix was resampled correctly, it rose to
0.89, and the match improved in 97 % of the 462 files tested.

Every analysis that used MFCCs was affected. This includes Level 7 of M2, the FRC classifier, which was said
to rely on MFCC-0, the weights found by the CCA, and the rib-cage regression. The good news was that each
paired file also stores the full MFCC matrix, so the columns could be repaired without going back to the
raw audio. The fix in the code was a single line.

### 4.2 The energy feature mostly measured the length of the recording

Before analysis, each recording is scaled so that its total energy equals one. A long recording then gets
a lower energy in each frame, simply because the same total is spread over more frames. Across recordings,
the mean energy and the duration have a correlation of −0.88. The energy of a recording therefore mostly
tells how long it is.

The strongest finding of Level 1, a correlation of about −0.5 between energy and volume excursion, came
from this. Long vowels use more air, and they also get a lower energy per frame because of the scaling.
When the effect of duration is removed, the correlation falls to −0.05. When the signal level is used
instead of the energy, it is +0.03.

Comparisons inside one recording are still valid, because the scaling is the same for every frame of that
recording.

A related detail was also found. The spectral centroid, which is the balance point of the spectrum, was
stored in units of frequency bins instead of hertz.

### 4.3 The rib-cage share was not Zocco's %RC

The pipeline computed the rib-cage share as the rib-cage volume divided by the chest-wall volume, using
absolute volumes. A typical value is 16 litres out of 23, so the share is around 0.70. In the code this
column is called `pct_rc`. This document calls it the rib-cage volume share.

Zocco defines %RC differently, in Table 3.1 of her thesis. Her %RC is the rib cage's share of the volume
change, in other words its share of the air that is actually moved.

The two measures were compared on the 58 recordings of `a_2` and `a_3`. When the vowel is cut at the real
FRC crossing, the volume share jumps with d = +1.29. Zocco's %RC is 0.56 on both sides, with d = −0.13, so
it does not change. The test was then repeated by cutting the vowel at a quarter, at half and at three
quarters of the recording, which are places that have nothing to do with FRC. The volume share still
jumps, with d = 1.20, 1.40 and 1.49, while Zocco's %RC stays between −0.07 and +0.04.

The explanation is simple geometry. The rib cage pushes out about 56 % of the air but holds about 70 % of
the volume. The abdomen therefore empties faster in proportion to its size, and the rib cage's share of
what remains goes up steadily during any exhale. This is not a change of strategy at FRC. With Zocco's
definition, nothing changes at FRC.

The June reading, which said that the rib cage takes over below FRC, was also backwards. A rising volume
share means that the abdomen is emptying proportionally more.

### 4.4 The voice follows the progress of the breath, not FRC itself

In a long vowel, the part above FRC always comes first and the part below FRC always comes second.
Anything that changes slowly during the breath therefore separates the two parts. The signal level, for
example, falls slowly as the lungs empty. A classifier can then tell above from below without knowing
anything about FRC, because it only needs to know whether a frame is early or late.

A control test was built to check this. Each recording was given the crossing position of another
recording, picked at random, and the classifier was trained again. This was repeated 30 times. When the
frames of each half were averaged together, the real FRC position gave an AUC of 0.97, against 0.94 for the
shuffled positions, with the shuffled runs spread between 0.89 and 0.99. Frame by frame, the real position
gave 0.70 against 0.68. The real FRC position was not meaningfully better than a random one.

The classifier scripts also still used an older shortcut for the FRC position. This shortcut did not use
the baseline at all. It took the moment when the chest-wall volume fell back to the level it had at the
start of the recording. When that never happened, it cut the vowel halfway between its highest volume and
its end.

This agrees with the colleague's result. Their stricter test trains a model on the early part of each
recording, tests it on the late part, and finds about zero. What the voice and the breathing share here is
one slow trend across the whole exhale. Such a trend cannot be learned on the early frames and then applied
to the late ones.

### 4.5 Smaller problems

The re-check also found smaller problems. They do not change the conclusions, but they needed fixing.

- **Pitch limits.** The pitch tracker searched between 50 and 500 Hz, and a cleaning step deleted any pitch
  above 350 Hz. This is fine for speech, but it would erase a soprano, whose sung notes go from about 520
  to 1400 Hz. This had to change before the singers.
- **The "DSI".** The function called DSI in `acoustic_features.py` is not the clinical Dysphonia Severity
  Index. The clinical index combines the longest vowel a person can hold, the highest pitch they can reach,
  the softest sound they can make, measured with a calibrated meter, and the jitter of the voice. The code
  replaces the first three with the duration of the clip, the highest pitch inside the clip and the
  quietest moment of an uncalibrated recording. Its value cannot be compared with clinical norms.
- **Statistics.** Each subject gives two sustained vowels, `a_2` and `a_3`, and the tests treated them as
  if they came from different people. It would be cleaner to average the two vowels of each subject, or to
  use a mixed model, which is a statistical model that accounts for repeated measurements of the same
  person.
- **Text that did not match the outputs.** Several notebook comments did not match the numbers printed
  just above them. Notebook n°5 said that about 3 % of subjects had a positive R², while its output showed
  8 %, and it gave a pooled R² of about −0.10 where the output said −0.136. Notebook n°3 said that a bigger
  volume change goes with a higher energy, which has the wrong sign and is in any case the artifact of
  part 4.2. The summary file `m2_summup.md` said that the energy does not change at FRC, while notebook n°4
  showed d = −0.51, with the same direction in 88 % of the recordings. The recap of notebook n°9 said that
  the girata voice had a higher HNR and a flatter spectral slope, while its own table showed the opposite.
  HNR, the harmonics-to-noise ratio, measures how much of the sound is periodic rather than noisy. The same
  recap called voce girata "ornamented", although it is a covered, turned way of producing the voice.
  Finally, some plot titles still told the older story from before the `a_7` fix.
- **Two ways of finding FRC.** Level 3 in notebook n°3 and the diagnostic in notebook n°10 used the
  shortcut described in part 4.4 and kept 50 segments, while notebook n°4 used the real FRC and kept 58.
- **Old outputs.** The output folders of the scripts in `data_target/` and the images in `results/` dated
  from 11 June 2026, before the `a_7` fix, so they still included the glide. Only the notebooks carried the
  corrected numbers.
- **Old documentation.** The README and `PIPELINE_DOCUMENTATION.md` still said that OEP runs at 50 Hz and
  that M3 was only planned. They described a wrong layout of the paired files and mentioned a script that
  does not exist. `NOTEBOOKS_GUIDE.md` used the old notebook numbers and quoted the optimistic CCA value of
  0.39. The protocol file in the repository had been replaced by a newer version in the CANTO folder, dated
  26 May 2026.
- **Timing audit.** In one subject, the stop times written in the Excel sheet cut about 1.4 seconds of
  phonation. In two subjects, the falling edge written in Excel is far from the nearest sync peak in the
  OEP. These cases still need checking.
- **Small code bugs.** The coverage check in `tools.py` split task names that contain an underscore in the
  wrong place. The trill script used a plotting module without importing it. The singer template
  misspelled the Praat command that measures shimmer in decibels. The list of requirements did not include
  scikit-learn.

---

## 5. What was fixed

This part explains section 0 of the review.

The fixes were applied on 27 and 28 November 2026. The corpus was upgraded to feature version 2, the
outputs of the scripts were produced again, and every notebook was run again with new observations under
each plot. The June outputs were kept next to the new ones, in folders whose names end in `_v1`.

**MFCC timing.** The MFCC function now uses the same 720-sample step as every other feature. The 550
paired files were repaired from their stored MFCC matrices by `scripts/repair_corpus_v2.py`, and the
original files were kept in `data_target/healthy_subjects/paired_backup_v1/`. After the repair, MFCC-0
follows the power of each frame with a median correlation of 0.94, against 0.53 before. This check
compares MFCC-0 with the power of the stored spectrogram rather than with the mel energy used in part 4.1,
which is why its numbers differ a little. Notebook n°10 shows the result.

**Signal level instead of energy.** A new column, `level_db`, gives the signal level of each frame in
decibels, computed from `rms_audio`. It is now used for every comparison between recordings. The old
energy column is kept for comparisons inside one recording. The spectral centroid is now stored in hertz.

**Zocco's %RC.** A new column, `rc_contrib`, gives Zocco's %RC frame by frame. It is computed from the
flows rather than from the volumes. The rib-cage flow and the chest-wall flow are first averaged over a
quarter of a second, and then the first is divided by the second. When the chest-wall flow is below 0.05
litres per second, which happens when the breath turns around, the value is left empty, because dividing
by a number close to zero would give meaningless results. The same is done for the abdomen in
`ab_contrib`. The rib-cage regression of M3 now tries to predict this column.

**FRC controls.** Every analysis now uses the real FRC crossing measured from the baseline. The
shuffled-crossing control of part 4.4 was added to Level 3, to the classifier and to the window sweep,
which repeats the classifier on longer and longer windows of averaged frames. A time-only reference was
also added. It is a classifier that is given nothing but the position of each frame in the recording, and
it shows how far time alone can go. Finally, the CCA is now run in three versions: on the raw features,
with the mean of each recording removed, and with the straight-line trend of each recording removed.

**Pitch range per voice type.** The extractor now accepts a voice type. For a soprano it searches between
220 and 1500 Hz, and for a mezzo-soprano between 150 and 1100 Hz.

**Smaller fixes.** The coverage check, the missing import, the Praat command, the requirements list, the
DSI warning in notebook n°7, the recap of notebook n°9, the old plot titles and the documentation were all
corrected.

### Also fixed while the notebooks were updated

**The singer measures.** Several measures in `singer_acoustc_features.py` were corrected and tested on
synthetic voices whose true values are known.

- Vibrato is the regular wobble of pitch in a trained voice. Its rate used to be rounded to steps of one
  divided by the clip duration, which is 0.4 Hz for a clip of 2.5 seconds. It is now estimated much more
  finely.
- The vibrato extent is now the typical swing of pitch from peak to trough, in cents. One hundred cents
  make one semitone.
- The vibrato regularity is now the share of the pitch-modulation power that falls inside the vibrato
  peak. It is close to 1 for a perfectly regular vibrato. The old formula only counted the single highest
  frequency bin, so even a perfect vibrato scored only about 0.5.
- The spectral slope tells how fast the harmonics get weaker as frequency rises. It is measured on the
  long-term average spectrum, which is the spectrum averaged over the whole clip, and the code calls it the
  LTAS slope. It used to be fitted on every frequency bin, so the fit followed the gaps between the
  harmonics. It is now fitted on one value per harmonic when the note is steady, and on bands one third of
  an octave wide otherwise.
- The synthetic voices of notebook n°9 now follow a source-filter model, like a real voice. A buzzing
  source made of harmonics, which stands for the vocal folds, is shaped by resonances, which stand for the
  vocal tract.

**The FRC diagnostic of notebook n°10.** The notebook now compares the real FRC crossing with the old
shortcut. Of the 74 sustained vowels, 60, or 81 %, cross the resting FRC, at a median of 40 % of the way
through the vowel. Of the 14 that do not cross, 7 soft vowels end before reaching FRC because they use
less air, and 7 start already below FRC. Those 7 come from five subjects, and two of them, called S04 and
S17 in the figures, do it on both vowels. This suggests that their FRC level was estimated too high, which
is possible because the baseline is a separate recording.

**MFCC fingerprints.** The plots that compared the average MFCCs of different recordings used MFCCs that
had been standardised inside each recording, so all their averages were zero. They now use the raw
coefficients.

### Flagged first, fixed on 1 December

**The colleague's phase angle.** The colleague's CCA script used a "phase angle" built from the rib-cage
share and the abdomen share. Since these two shares always add up to exactly one, the angle was the same
number, π, in every frame, apart from rounding errors, and carried no information. The feature groups of
that script also left out the chest-wall volume change, MFCC-0 and the signal level, which are the
features that carry the link in the repository's own CCA. The angle was removed and the missing features
were added, together with Zocco's %RC.

**The CANTO notebook 02.** It computed the vibrato regularity as the power of the single highest frequency
bin divided by the total power, so the result depended on the length of the note and on where the true
peak fell between two bins. It now uses the same measure as the repository module, and the notebook was
run again. A comment that called the 0.60 setting an octave-jump cost was also corrected: in Praat's order
of arguments it is the voiced and unvoiced cost.

**Two vowels per subject.** The statistics now include mixed models, which treat the two vowels of the same
person as related.

### Still open

The singer pipeline still needs a task map read from the CANTO tables, the extraction of several segments
from each file, the OEP files exported as CSV, and one quiet-breathing baseline per singer.

---

## 6. What the results say now

This part explains the results listed in section 0 of the review. They come from corpus version 4, in
which every analysis window covers the whole phonation, without the 13 files that fail the timing test,
and from the notebooks run again on 2 December 2026.

**Above and below FRC.** In the sustained vowels `a_2` and `a_3`, the pitch barely changes between the two
parts, with d = 0.19. The signal level drops clearly, with d = −1.25. The rib-cage volume share rises
clearly, with d = +1.30. Zocco's %RC dips only slightly, with d = −0.26. The flow of air also slows down
in the second part, with d = +0.56; this is new, because the last second and a half of each vowel, where
the speaker runs out of air, was missing before. When each vowel is cut at a shuffled crossing instead of
its own, the same level, share and flow shifts appear, with p between 0.30 and 0.56 over 200 shuffles.
These changes therefore follow the progress of the breath, not FRC. Two small shifts sit at the edge of
what the shuffled cuts produce: the pitch, with p = 0.03, and Zocco's %RC, with p = 0.02. With the FRC
level measured inside the same acquisition the pitch no longer stands out, with p = 0.06, while the %RC
dip still does, with p = 0.015. Several features were tested at once, and after the correction for that
neither is significant. The %RC dip is therefore a lead worth testing on new data with the rule fixed in
advance, not a result. The men drift slightly upwards in pitch, which the shuffled cuts reproduce.

**The FRC classifier.** Frame by frame, the classifier reaches an AUC of 0.72. With shuffled crossings it
still reaches 0.71, with p = 0.29. The time-only reference reaches 0.925, which is better than the voice.
When the frames of each half of the vowel are averaged together, the real crossing gives 0.97 against 0.95
for shuffled crossings, with p = 0.085 over 200 shuffles. In version 3 this comparison gave p = 0.01 and
looked like the only hint of something specific to FRC. With the whole vowels it is no longer significant,
with either FRC level, and it cannot be kept as a result.

**Predicting %RC from the voice.** A separate model fitted for each subject, and tested on a task of that
subject it had not seen, gives a median R² of −0.07. A single model for all subjects, tested on subjects it
had not seen, gives 0.01. For the rib-cage volume share, the two values are −0.33 and −0.11. The voice does
not predict how the breathing is shared between the rib cage and the abdomen.

**CCA.** On subjects that were not used to fit it, the CCA link is 0.48. With the mean of each recording
removed it is 0.57, so the duration artifact of part 4.2 is not what drives it. With the straight-line
trend of each recording removed, it falls to 0.15. The link is therefore mostly the slow, steady trend
inside each recording. Partial least squares, or PLS, is a related method that predicts one set of
variables from another. When it predicts %RC from the audio, its R² is about zero.

**Signal level and volume.** Inside one recording, the signal level and the change in chest-wall volume
follow each other with a median correlation of 0.47, and about 0.6 in the sustained tasks. A mixed model
on the two long vowels gives 0.63. Between recordings, no correlation is stronger than 0.38.

**The reading task.** The colleague's test asks, for each reader, whether the voice and the breathing move
together more than chance would allow. Chance is measured by scrambling the timing of one signal. With the
corrected timing and the corrected feature groups, 14 of the 35 readers pass this test, where chance alone
would give about two. None passed before the timing fix. So in connected speech a weak moment-to-moment link appears once the two
recordings are properly aligned, even though it is far too weak to predict the breathing.

---

## 7. What still stands

This part explains section 6 of the review.

**The M1 machinery.** The synchronisation, the automatic detection of the 50 or 100 Hz OEP rate, the FRC
level taken from the baseline and the fix for the sync pulse leaking into the audio all hold. The volumes
and flows follow Zocco's method, with the 10 Hz filter, the 0.916 calibration factor and two compartments.

**The decision on `a_7`.** Treating the glide as a task of its own still holds. Inside the glide, the pitch
and the volume are strongly linked, with r of about −0.8. This link comes from the task itself: the
person sweeps the pitch on purpose while the lungs empty, so the two change together.

**No moment-to-moment mapping.** The regression, the PLS and the colleague's tests all agree that the voice
cannot predict the breathing frame by frame. The weak link found in the reading task does not change this,
because it is far too small to be used as a prediction.

**A slow shared trend.** During a sustained exhale, the signal level and the lung volume go down together.
This is real, but it has nothing to do with FRC. On corpus version 4, the median correlation inside a
recording is about 0.6 in the sustained tasks. The CCA gives 0.48 on new subjects, but only 0.15 once the
trend of each recording is removed.

A fair one-sentence summary of the healthy cohort follows from this. In untrained voices, a long vowel
shows the signal level and the lung volume slowly declining together over the breath, but there is no
clear sudden change in the voice or in the rib-cage contribution at FRC, and the voice gives no
moment-to-moment reading of the breathing. The one open question is the slightly larger %RC dip at the
crossing.

This prepares the singer study well. Trained singers are taught to keep the pressure under their vocal
folds steady while the lungs empty, a technique called appoggio. If they succeed, the shared trend found in
untrained voices should be weaker in their voices.

---

## 8. The singers

This part explains section 8 of the review.

**What already exists.** The audio of two singers was recorded on 14 May 2026 and analysed outside the
repository, in the folder `M:\A_THESIS_POLIMI_M2\CANTO`. GiCa is the mezzo-soprano and BaFr is the
soprano. The CANTO files call them S1 and S2. This pairing of names and numbers was read from the
recording session files and still has to be confirmed.

The singers performed the following tasks. They held a vowel until the end of the breath, once lyrical and
once non-lyrical. They sang a three-note arpeggio and a five-note scale, each repeated five times with the
starting note raised by a semitone each time. They sang a scale in thirds, going up and then down. They
sang a verse of Scarborough Fair, once lyrical and once non-lyrical, and finally an aria chosen for their
voice type. In the lyrical parts, the singer uses her operatic technique, with the covered, turned sound
called voce girata and the breath support called appoggio. In the non-lyrical parts, she sings the same
material with a straight sound.

The CANTO folder also holds a table of all the segments, a table of rules for each task, audio cleaned with
a Wiener filter, which is a noise-reduction filter, pitch tracks made with Praat using a range set for each
voice type, and tables and figures of the acoustic features.

**Two things to remember.** First, the note names in the CANTO files follow the FL Studio convention, which
writes notes one octave higher than the scientific naming. A note labelled C6 in the files is the
scientific C5, at about 523 Hz. Second, the OEP data of the singers was held back until RGPD approval, and
it is expected soon.

**What the pipeline needed before pairing the singers.** The review listed five needs. Here is where each
one stands.

1. The MFCC fix of part 4.1 was needed so that the singer files are right from the start. This is done.
2. A pitch range per voice type was needed instead of the 50 to 500 Hz search and the 350 Hz cut. This is
   done.
3. A singer task map is needed. It should be read from the CANTO tables `task_conventions.csv` and
   `segments_index.csv` instead of the map used for the healthy cohort. The pipeline also needs to extract
   several segments from each file, because one file often holds several parts, such as the lyrical and the
   non-lyrical versions of the vowel or the five repetitions of a scale. Each segment would get its own
   paired file, which keeps the task, the take, the lyrical or non-lyrical role and the target note. This
   is waiting for the OEP format.
4. The OEP data must be exported in the same CSV format as for the healthy cohort, because the lab's BTS
   system saves `.tdf` files. Each singer also needs a quiet-breathing baseline to measure FRC, and each
   task needs a falling-edge time. This is waiting for the data.
5. Zocco's %RC and a signal level that can be compared between takes were needed. Both columns now exist.
   The level is still uncalibrated. Comparing a lyrical part with a non-lyrical part of the same take is
   safe, while comparing different takes assumes that the microphone position and gain did not change
   during the session.

**First analyses worth doing.** The lyrical and the non-lyrical held vowels can be compared: how steeply
the signal level falls as the volume decreases, how much of the volume range is used, Zocco's %RC, and how
steady the pitch stays. The breath groups in Scarborough Fair and in the aria can be found from the
inhalations visible in the OEP. The vibrato rate can be compared with any component near 5 to 6 Hz in the
OEP flow. This last analysis is exploratory, because vibrato is mainly produced by the larynx and whether
breathing plays a part in it is still debated.

---

## 9. What remains to be done

This part explains section 9 of the review.

Most of the planned work is done. The fix and repair of the corpus, the new runs with the controls, the
rewriting of the summaries and notebooks, and the clean-up of the documentation were completed on 27 and
28 November 2026.

Getting ready for the singers is partly done. The MFCC fix, the pitch range per voice type and Zocco's %RC
column are ready. The singer task map and the extraction of several segments per file wait for the OEP
export format. Once the OEP data of the singers arrives, the two singers can be paired.

A few points remain open. The statistics should handle the two vowels per subject. The two flagged
problems, in the colleague's script and in CANTO notebook 02, are still to be decided. The FRC level of S04
and S17 may be estimated too high and is worth checking.

---

## 10. Where to find things

This part summarises sections 3, 7 and 10 of the review.

The code lives in three places: the package, the scripts and the notebooks.

### The package `pneumophonic_analysis/`

- `config.py` holds every numeric setting, such as the sample rate, the frame size, the pitch range and the
  OEP column names. It also gives the pitch range for each voice type.
- `io_utils.py` reads the audio, the OEP files and the Excel timing sheets.
- `sync.py` finds the falling edge of the sync pulse and converts audio times into OEP samples.
- `audio_processing.py` cleans the audio and computes the spectrograms, the MFCCs and the pitch.
- `paired_features.py` is the heart of M1. It builds the paired files, computes the OEP volumes, flows and
  rib-cage shares, reads the FRC level from the baseline, detects whether the OEP ran at 50 or 100 Hz, and
  saves and loads the files.
- `segmentation.py` finds where phonation starts and ends, even when the sync pulse is present, and holds
  helpers for the FRC split, the glide and the trill.
- `effect_size.py` computes Cohen's d, the Wilcoxon test and bootstrap confidence intervals for the
  comparison of above and below FRC.
- `singer_acoustc_features.py` computes the singer measures: the singer's formant ratio, the spectral
  slope, the vibrato and the harmonics-to-noise ratio in separate frequency bands. The singer's formant
  ratio compares the energy between 2 and 4 kHz, where trained operatic voices have an extra peak, with the
  energy of the whole voice. The spelling mistake in the file name is kept on purpose, because other code
  imports it under that name.
- `visualization.py` holds reusable plotting code.
- `acoustic_features.py`, `task_analyzers.py` and `pipeline.py` belong to an older layer that analyses the
  audio alone, in the style of Zocco's work. They are not used by M1, M2 or M3. The voice-quality measures
  of `acoustic_features.py`, such as jitter, shimmer, HNR and formants, can still serve for the singers.

### The scripts in `scripts/`

- **Building the paired files.** `batch_extract.py` is the main extraction. It opens a folder picker, writes
  one paired file per task, and holds the task map that links file names to task labels. `test_paired.py`
  does the same for one subject interactively. `reextract_subject.py` extracts one subject again with
  corrected timing. `repair_corpus_v2.py` upgraded the whole corpus to version 2.
- **Data quality.** `suggest_timing.py` finds the sync pulse and the voice in each recording and proposes
  start and stop times. `show_timing.py` prints and checks the timing sheet of one subject.
  `audit_cohort_timing.py` checks the timing and the sync of the whole cohort and writes a table.
  `repair_sync_leak.py` removes a sync pulse that leaked into the audio of existing paired files, after
  making a backup. `h5_to_audio.py` rebuilds listenable audio from a paired file, to hear what was
  extracted.
- **Plots.** `plot_paired_features.py` and `batch_plot_paired.py` make a PDF plot of each recording.
- **M2.** `m2_correlation.py` runs the seven levels. `analyze_l3_stratified.py` computes the FRC effect
  sizes for each group and holds the shuffled-crossing control. `make_m2_summary_plots.py` draws the
  summary charts. `analyze_stratified_crossdomain.py` computes the correlations inside each recording, for
  each task and group.
- **M3.** `analyze_compartmental_regression.py` tries to predict %RC from the audio with a ridge
  regression, which is a linear regression that keeps its weights small to avoid overfitting.
  `diagnose_compartmental_signal.py` shows why that regression fails. `analyze_frc_classification.py`
  tries to tell above from below FRC, and `analyze_frc_window_sweep.py` does the same after averaging the
  frames over longer windows. `analyze_multivariate_coupling.py` runs the CCA and the PLS.
- **The colleague's scripts.** `robust_pca_cca_pipeline.py` and `robust_predictive_dpls_pipeline.py` are
  stricter versions that work recording by recording, training on the early part and testing on the late
  part. They need a file of personal information that is kept out of git.
- **Older audio-only layer.** `analyze_single_subject.py`, `analyze_batch.py` and
  `analyze_trill_modulation.py` run the audio-only analyses in the style of Zocco's work.
- **Tools.** `tools.py`, `MAIN_UX.py`, `count_check.py` and `tool_h5_id_match.py` provide menus, file
  counts and a diagnostic. Despite its name, `tool_h5_id_match.py` checks the FRC level and the volume
  change.

### The notebooks in `notebooks/`

The notebooks show the work step by step, with plots and observations. Notebook n°0 gives the overview and
the settings. Notebook n°1 builds the paired files, and n°2 follows one recording from end to end. Notebook
n°3 runs the seven levels of M2, and n°4 shows the FRC effect sizes. Notebook n°5 covers the %RC
regression, n°6 the FRC classifier, and n°7 the older audio-only layer on synthetic signals. Notebook n°8
covers the CCA, the PLS and the colleague's tests. Notebook n°9 tests the singer measures on synthetic
voices, and n°10 holds the diagnostics.

`results_summary.ipynb` gathers the main results and is the best place to start.
`operatic_acoustic_analysis.ipynb` is a template for the singers that has not been run yet. The real singer
analysis so far is the CANTO notebook `02_operatic_acoustic_analysis.ipynb`, outside the repository.

### Verification and notes

The checks behind part 4 were made with two small read-only scripts, `verify_findings.py` and
`verify_permutation.py`. They load the paired files and print numbers. They were kept in a temporary folder
outside the repository and can be added to `scripts/` if they are needed again.

The project notes for the coding assistant, in `CLAUDE.md`, and its project memory were updated with
everything above, so that a future session starts from this state.
