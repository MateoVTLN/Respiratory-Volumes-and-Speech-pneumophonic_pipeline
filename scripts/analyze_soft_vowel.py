#!/usr/bin/env python3
"""
Lead D: a soft /a/ against a comfortable /a/ at the same pitch.

The protocol asks for an /a/ "in pianissimo, neither high nor low" (task ``a_3``),
a comfortable /a/ of the vowel series (``a``, about 5 s like ``a_3``) and a
comfortable /a/ held as long as possible (``a_2``). The level changes while the
pitch should not, which isolates the part of the voice that the glide of lead C
could not separate from pitch.

For every subject and task: duration, expired volume, mean expiratory flow, %RC
(Zocco's definition over the whole recording), lung volume at onset and end
relative to the in-task FRC, median signal level, spectral centroid and F0 of the
voiced frames. ``a_2`` is also cut where the volume expired over ``a_3`` has been
spent since its onset (``a_2_matched``).

The gain check reads the renders: the sync pulse (a digital full-scale square
wave, the peak of every render) and the background level in the silence between
the pulse and the onset of phonation.

Writes soft_vowel.csv and soft_gain_check.csv.

Usage:
    python scripts/analyze_soft_vowel.py --paired-dir data_target/healthy_subjects/paired \\
        --raw-root "<voice acquisitions folder>" --output-dir data_target/healthy_subjects/soft_vowel
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pneumophonic_analysis.paired_features import PairedFeatureExtractor  # noqa: E402
from pneumophonic_analysis.glide import part_summary, index_at_expired  # noqa: E402

TASKS = ('a', 'a_2', 'a_3')
RENDERS = {'a': ('a.wav', 'a_2.wav'), 'a_2': ('phonema_a_2.wav', 'phonema_a_2_2.wav'),
           'a_3': ('phonema_a_3.wav', 'phonema_a_3_2.wav')}


def _summary(df, frc, i0, i1, t0=np.nan):
    s = part_summary(df, i0, i1, f0=df['f0'].values)
    d = df.iloc[i0:i1]
    s.update(t_start=float(t0 + d['time'].iloc[0]), t_end=float(t0 + d['time'].iloc[-1]))
    v = d['voiced'].values == 1
    s.update(level_voiced_db=float(np.nanmedian(d['level_db'].values[v])) if v.any() else np.nan,
             centroid_hz=float(np.nanmedian(d['spectral_centroid'].values[v])) if v.any() else np.nan,
             voiced_frac=float(v.mean()),
             vol_onset=float(d['vcw'].iloc[0] - frc), vol_end=float(d['vcw'].iloc[-1] - frc))
    return s


def build_soft_table(paired_dir):
    """One row per subject and task (a, a_2, a_3, a_2_matched)."""
    paired_dir = Path(paired_dir)
    rows = []
    subjects = sorted({f.stem.split('_', 1)[0] for f in paired_dir.glob('*_a_3.h5')})
    for sid in subjects:
        loaded = {}
        for task in TASKS:
            p = paired_dir / f'{sid}_{task}.h5'
            if p.exists():
                loaded[task] = PairedFeatureExtractor.load_hdf5(p)
        for task, (df, a) in loaded.items():
            frc = float(a.get('frc_volume_in_task', np.nan))
            rows.append(dict(subject_id=sid, task=task, **_summary(df, frc, 0, len(df), float(a['audio_start_sec']))))
        if 'a_2' in loaded and 'a_3' in loaded:
            soft = [r for r in rows if r['subject_id'] == sid and r['task'] == 'a_3'][0]
            df, a = loaded['a_2']
            j = index_at_expired(df['vcw'].values, soft['dv']) if soft['dv'] > 0 else None
            if j is not None and j > 10:
                rows.append(dict(subject_id=sid, task='a_2_matched',
                                 **_summary(df, float(a.get('frc_volume_in_task', np.nan)), 0, j, float(a['audio_start_sec']))))
            # the same lung volumes (re in-task FRC) as a_3, where a_2 covers them
            frc2 = float(a.get('frc_volume_in_task', np.nan))
            v2 = df['vcw'].values - frc2
            hi, lo = min(soft['vol_onset'], v2[0]), max(soft['vol_end'], np.nanmin(v2))
            if hi - lo >= 0.2:
                k0 = int(np.nonzero(v2 <= hi)[0][0])
                k1 = int(np.nonzero(v2 <= lo)[0][0]) if (v2 <= lo).any() else len(v2) - 1
                d3, a3 = loaded['a_3']
                frc3 = float(a3.get('frc_volume_in_task', np.nan))
                v3 = d3['vcw'].values - frc3
                m0 = int(np.nonzero(v3 <= hi)[0][0]) if (v3 <= hi).any() else 0
                m1 = int(np.nonzero(v3 <= lo)[0][0]) if (v3 <= lo).any() else len(v3) - 1
                if k1 > k0 + 10 and m1 > m0 + 10:
                    cover = (hi - lo) / max(soft['vol_onset'] - soft['vol_end'], 1e-6)
                    rows.append(dict(subject_id=sid, task='a_2_lung_volume', covered=cover, **_summary(df, frc2, k0, k1, float(a['audio_start_sec']))))
                    rows.append(dict(subject_id=sid, task='a_3_lung_volume', covered=cover, **_summary(d3, frc3, m0, m1, float(a3['audio_start_sec']))))
    return pd.DataFrame(rows)


def render_of(raw_root, sid, task):
    folders = sorted(Path(raw_root).glob(f'*_{sid}'))
    if len(folders) != 1:
        return None
    return next((folders[0] / 'renders' / n for n in RENDERS[task.split('_lung')[0].split('_matched')[0]]
                 if (folders[0] / 'renders' / n).exists()), None)


def add_hnr(table, paired_dir, raw_root):
    """Praat harmonics-to-noise ratio (dB, cross-correlation, 75 Hz floor) of every row's segment."""
    import librosa
    import parselmouth
    paired_dir = Path(paired_dir)
    out = []
    for _, r in table.iterrows():
        base = r.task.split('_lung')[0].split('_matched')[0]
        wav = render_of(raw_root, r.subject_id, base)
        if wav is None or not np.isfinite(r.get('t_start', np.nan)):
            out.append(np.nan)
            continue
        y, sr = librosa.load(str(wav), sr=None, mono=True, offset=float(r.t_start), duration=float(r.t_end - r.t_start))
        h = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr).to_harmonicity_cc(time_step=0.01, minimum_pitch=75)
        v = h.values[0]
        out.append(float(np.mean(v[v > -199])) if (v > -199).any() else np.nan)
    table = table.copy()
    table['hnr_db'] = out
    return table


def gain_check(raw_root, timing_audit_csv):
    """Sync-pulse level and pre-phonation background level of the a, a_2 and a_3 renders."""
    import soundfile as sf
    aud = pd.read_csv(timing_audit_csv)
    rows = []
    for _, r in aud[aud.task.isin(TASKS)].iterrows():
        folders = sorted(Path(raw_root).glob(f'*_{r.subject}'))
        if len(folders) != 1:
            continue
        wav = next((folders[0] / 'renders' / n for n in RENDERS[r.task] if (folders[0] / 'renders' / n).exists()), None)
        if wav is None:
            continue
        info = sf.info(str(wav))
        sr = info.samplerate
        y, _ = sf.read(str(wav), always_2d=True, start=int(1.6 * sr), stop=int(2.4 * sr))
        pulse_db = 20 * np.log10(np.sqrt(np.mean(y.mean(axis=1) ** 2)) + 1e-12)
        floor_db, gap = np.nan, np.nan
        if np.isfinite(r.phon_start) and r.phon_start - 0.6 - 2.6 >= 0.4:
            gap = r.phon_start - 0.6 - 2.6
            y, _ = sf.read(str(wav), always_2d=True, start=int(2.6 * sr), stop=int((r.phon_start - 0.6) * sr))
            y = y.mean(axis=1)
            n = int(0.05 * sr)
            fr = 20 * np.log10(np.sqrt(np.mean(y[:len(y) // n * n].reshape(-1, n) ** 2, axis=1)) + 1e-12)
            floor_db = float(np.median(fr))
        rows.append(dict(subject_id=r.subject, task=r.task, pulse_db=pulse_db, gap_s=gap, background_db=floor_db))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path, default=None)
    ap.add_argument('--timing-audit', type=Path, default=Path('data_target/healthy_subjects/cohort_timing_audit.csv'))
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t = build_soft_table(args.paired_dir)
    if args.raw_root is not None and args.raw_root.exists():
        t = add_hnr(t, args.paired_dir, args.raw_root)
    t.to_csv(args.output_dir / 'soft_vowel.csv', index=False)
    print(t.groupby('task').size().to_string())
    if args.raw_root is not None and args.raw_root.exists():
        g = gain_check(args.raw_root, args.timing_audit)
        g.to_csv(args.output_dir / 'soft_gain_check.csv', index=False)
        print(f"gain check: {len(g)} renders")


if __name__ == '__main__':
    main()
