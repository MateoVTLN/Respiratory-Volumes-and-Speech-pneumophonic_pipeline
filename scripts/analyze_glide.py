#!/usr/bin/env python3
"""
Lead C: does the rib cage take a larger share of the air in the high part of a glide?

For every subject with a glide (``a_7``) and a long flat vowel (``a_2``):
  * the glide is split in two parts, at Zocco's split (largest upward jump of the
    spectral centroid, read from her workbook) and, as a check, where half of the
    glide's air has been expired;
  * the control is the same subject's ``a_2``, cut where the same volumes of air
    have been expired since its onset (volume-matched), and, where the ranges
    overlap, cut at the same lung volume relative to the in-task FRC;
  * each part gets its duration, expired volume, mean expiratory flow, %RC
    (Zocco's definition, rib-cage share of the volume change), median signal
    level and, for the glide, median F0 from Praat with a 60-1000 Hz range.

Writes glide_parts.csv (one row per subject x split x task, parts 1 and 2 side
by side) and glide_f0_frames.csv (Praat F0 of every glide frame).

Usage:
    python scripts/analyze_glide.py --paired-dir data_target/healthy_subjects/paired \\
        --raw-root "<voice acquisitions folder>" --resp-zip "<DATASET_RESPIRATORY_ZOCCO.zip>" \\
        --output-dir data_target/healthy_subjects/glide
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pneumophonic_analysis.paired_features import PairedFeatureExtractor  # noqa: E402
from pneumophonic_analysis.glide import (load_zocco_glide, glide_render, praat_f0,  # noqa: E402
                                         expired_volume, index_at_expired, part_summary)

PARTS = ('dur', 'dv', 'flow', 'rc', 'rc_end', 'level_db', 'f0_st')


def _row(sid, split, task, s1, s2, **extra):
    r = dict(subject_id=sid, split=split, task=task, **extra)
    for k in PARTS:
        r[f'{k}_1'] = s1.get(k, np.nan)
        r[f'{k}_2'] = s2.get(k, np.nan)
    return r


def build_glide_tables(paired_dir, raw_root=None, resp_zip=None, f0_cache=None):
    """Return (parts, f0_frames). `f0_cache` (a glide_f0_frames.csv) skips the Praat step."""
    paired_dir = Path(paired_dir)
    zocco = load_zocco_glide(resp_zip).set_index('subject_id') if resp_zip else pd.DataFrame()
    cache = pd.read_csv(f0_cache) if f0_cache is not None and Path(f0_cache).exists() else None
    rows, frames = [], []
    for f in sorted(paired_dir.glob('*_a_7.h5')):
        sid = f.stem.split('_')[0]
        g, a = PairedFeatureExtractor.load_hdf5(f)
        t0, t1 = float(a['audio_start_sec']), float(a['audio_end_sec'])
        frc_g = float(a['frc_volume_in_task'])
        # F0 over the whole glide range (paired files stop at 350 Hz)
        if cache is not None and sid in set(cache.subject_id):
            f0 = cache[cache.subject_id == sid].sort_values('time').f0_praat.values
        else:
            wav = glide_render(raw_root, sid) if raw_root else None
            f0 = praat_f0(wav, t0, t1, g['time'].values) if wav is not None else np.full(len(g), np.nan)
        frames.append(pd.DataFrame(dict(subject_id=sid, time=g['time'].values, f0_praat=f0)))
        ex_g = expired_volume(g['vcw'].values)
        dv_total = float(ex_g[-1])

        splits = {}
        if sid in zocco.index and np.isfinite(zocco.loc[sid, 'z_split']):
            i = int(round((zocco.loc[sid, 'z_split'] - t0) / np.median(np.diff(g['time']))))
            if 2 < i < len(g) - 3:
                splits['zocco'] = i
        i_half = index_at_expired(g['vcw'].values, dv_total / 2)
        if i_half is not None and 2 < i_half < len(g) - 3:
            splits['half_volume'] = i_half

        a2p = paired_dir / f'{sid}_a_2.h5'
        d2, b = PairedFeatureExtractor.load_hdf5(a2p) if a2p.exists() else (None, None)
        for split, i in splits.items():
            dv_split = float(ex_g[i])
            extra = dict(split_frac=i / len(g), dv_split=dv_split, dv_total=dv_total,
                         vol_start=float(g['vcw'].iloc[0] - frc_g), vol_split=float(g['vcw'].iloc[i] - frc_g),
                         vol_end=float(g['vcw'].iloc[-1] - frc_g))
            rows.append(_row(sid, split, 'glide', part_summary(g, 0, i, f0), part_summary(g, i, len(g), f0), **extra))
            if d2 is None:
                continue
            # control 1: the same volumes expired since the onset of a_2
            j1, j2 = index_at_expired(d2['vcw'].values, dv_split), index_at_expired(d2['vcw'].values, dv_total)
            if j1 is not None and j2 is not None and j1 > 2 and j2 > j1 + 2:
                rows.append(_row(sid, split, 'a2_expired', part_summary(d2, 0, j1), part_summary(d2, j1, j2), **extra))
            # control 2: the same lung volumes relative to the in-task FRC (where a_2 covers them)
            v2 = d2['vcw'].values - float(b['frc_volume_in_task'])
            lo, hi = max(extra['vol_end'], np.nanmin(v2)), min(extra['vol_start'], v2[0])
            if lo < extra['vol_split'] < hi:
                k0 = int(np.nonzero(v2 <= hi)[0][0])
                k1 = int(np.nonzero(v2 <= extra['vol_split'])[0][0])
                k2 = int(np.nonzero(v2 <= lo)[0][0]) if (v2 <= lo).any() else len(v2) - 1
                if k1 > k0 + 2 and k2 > k1 + 2:
                    rows.append(_row(sid, split, 'a2_lung_volume', part_summary(d2, k0, k1),
                                     part_summary(d2, k1, k2), **extra))
    parts = pd.DataFrame(rows)
    if len(zocco):
        parts = parts.merge(zocco.reset_index(), how='left', on='subject_id')
    return parts, pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path, required=True)
    ap.add_argument('--resp-zip', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts, frames = build_glide_tables(args.paired_dir, args.raw_root, args.resp_zip,
                                       f0_cache=args.output_dir / 'glide_f0_frames.csv')
    parts.to_csv(args.output_dir / 'glide_parts.csv', index=False)
    frames.to_csv(args.output_dir / 'glide_f0_frames.csv', index=False)
    print(f"{parts.subject_id.nunique()} subjects; rows per split and task:")
    print(parts.groupby(['split', 'task']).size().to_string())


if __name__ == '__main__':
    main()
