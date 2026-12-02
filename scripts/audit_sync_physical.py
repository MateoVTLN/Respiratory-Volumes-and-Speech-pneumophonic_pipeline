#!/usr/bin/env python3
"""
Physical audio-OEP synchronisation audit of a paired corpus.
============================================================

Nobody phonates while breathing in. At the true alignment, voiced frames should
therefore (almost) never fall on an inspiratory flow. For every paired file this
script reloads the full raw OEP acquisition, shifts the OEP against the voiced
frames by -5..+5 s, and records the share of voiced frames that land on an
inspiratory flow (chest-wall flow > 0.1 L/s, 0.1 s moving average) at every
shift. A correct file has its minimum at 0 s, or a flat curve near 0.

Flag rules (only "testable" files: not a phrase f_1..f_5, >= 100 voiced frames;
the phrases are too short and start right after an inhalation):
  R1  share at 0 s >= 0.25                      a quarter of the voice on inspiration
  R2  share at 0 s >= 0.10 and some shift halves it      misaligned vowel
  R3  recording >= 30 s, best shift beyond +-0.5 s       long tasks (testo) have a sharp
      and that shift lowers the share by >= 0.05          minimum: every good reading sits
                                                          within +-0.3 s, gain <= 0.03 (v3)

The rules were fixed on corpus version 3 (2026-12-01), where they flag 14 of
550 files; notebook n°10 §7 shows the curves. Flagged files can be moved out of
the paired folder (--move-flagged-to): every analysis then ignores them, and
moving them back restores them.

Usage:
    python scripts/audit_sync_physical.py \
        --paired-dir data_target/healthy_subjects/paired \
        --raw-root "M:/A_THESIS_POLIMI_M2/uncompressed _DATASET_SPEECH_ZoccoBianca/Speech analysis/DATA/voice acquisitions" \
        --output data_target/healthy_subjects/sync_audit/sync_audit.csv \
        [--move-flagged-to data_target/healthy_subjects/paired_excluded_sync]
"""
import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_extract import TASK_MAP                    # task -> (audio_file, oep_suffix)
from pneumophonic_analysis.config import OEPConfig

SHIFTS = np.round(np.arange(-5.0, 5.01, 0.1), 2)
INSP_FLOW = 0.1          # L/s
SMOOTH_SEC = 0.1
MIN_VOICED = 100


def raw_oep_csv(raw_root: Path, sid: str, task: str):
    """Path of the raw OEP csv holding `task` for subject `sid` (None if absent)."""
    folders = sorted(Path(raw_root).glob(f'*_{sid}'))
    if len(folders) != 1 or task not in TASK_MAP:
        return None
    p = folders[0] / 'csv' / f'{sid}_{TASK_MAP[task][1]}.csv'
    return p if p.exists() else None


def load_vcw(csv_path: Path, col: str = 'tot_vol') -> np.ndarray:
    df = pd.read_csv(csv_path, sep=' ', names=OEPConfig().dat_columns, index_col=False)
    return df[col].values.astype(float)


def window_start_sample(attrs) -> int:
    """OEP sample of the first frame of the paired window (same rule as the extractor)."""
    fs = float(attrs['fs_oep'])
    oep_edge = float(attrs['audio_falling_edge_sec']) - float(attrs['sync_time_offset_sec'])
    rel = float(attrs['audio_start_sec']) - float(attrs['audio_falling_edge_sec'])
    return int(round(oep_edge * fs)) + int(rel * fs)


def shift_curve(h5_path: Path, vcw_raw: np.ndarray):
    with h5py.File(h5_path, 'r') as h:
        attrs = dict(h.attrs)
        t = h['aligned/time'][:]
        voiced = h['aligned/voiced'][:] == 1
    fs = float(attrs['fs_oep'])
    k0 = window_start_sample(attrs)
    flow = uniform_filter1d(np.gradient(vcw_raw) * fs, max(1, int(SMOOTH_SEC * fs)))
    tv = t[voiced]
    share = np.full(len(SHIFTS), np.nan)
    for i, sh in enumerate(SHIFTS):
        idx = np.round(k0 + (tv + sh) * fs).astype(int)
        ok = (idx >= 0) & (idx < len(flow))
        if ok.sum() > 10:
            share[i] = np.mean(flow[idx[ok]] > INSP_FLOW)
    return dict(n_voiced=int(voiced.sum()), dur=float(t[-1]) if len(t) else 0.0), share


def flag(row) -> str:
    if row['task'].startswith('f_') or row['n_voiced'] < MIN_VOICED or not np.isfinite(row['share_at_0']):
        return 'not testable'
    if row['share_at_0'] >= 0.25:
        return 'R1'
    if row['share_at_0'] >= 0.10 and row['share_min'] <= row['share_at_0'] / 2:
        return 'R2'
    if (row['dur'] >= 30 and abs(row['best_shift']) > 0.5
            and row['share_at_0'] - row['share_min'] >= 0.05):
        return 'R3'
    return 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--move-flagged-to', type=Path, default=None)
    args = ap.parse_args()
    if not args.raw_root.exists():
        sys.exit(f'raw root not reachable: {args.raw_root}')

    rows, cache = [], {}
    files = sorted(args.paired_dir.glob('*.h5'))
    for n, f in enumerate(files, 1):
        sid, task = f.stem.split('_', 1)
        csv = raw_oep_csv(args.raw_root, sid, task)
        row = dict(subject=sid, task=task, file=f.name)
        if csv is None:
            rows.append({**row, 'status': 'raw OEP csv not found'}); continue
        if csv not in cache:
            cache = {csv: load_vcw(csv)}          # keep one acquisition in memory
        info, share = shift_curve(f, cache[csv])
        row.update(info, status='ok')
        if np.all(np.isnan(share)):
            row.update(share_at_0=np.nan, share_min=np.nan, best_shift=np.nan)
        else:
            row.update(share_at_0=float(share[SHIFTS == 0][0]), share_min=float(np.nanmin(share)),
                       best_shift=float(SHIFTS[np.nanargmin(share)]))
        row['share_curve'] = ';'.join('nan' if np.isnan(x) else f'{x:.4f}' for x in share)
        rows.append(row)
        if n % 50 == 0:
            print(f'  {n}/{len(files)} files', flush=True)

    df = pd.DataFrame(rows)
    ok = df['status'] == 'ok'
    df.loc[ok, 'flag'] = df[ok].apply(flag, axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f'\n{ok.sum()} files audited, written to {args.output}')
    print(df['flag'].value_counts(dropna=False).to_string())
    bad = df[df['flag'].isin(['R1', 'R2', 'R3'])]
    if len(bad):
        print('\nflagged:')
        print(bad[['file', 'n_voiced', 'dur', 'share_at_0', 'share_min', 'best_shift', 'flag']]
              .round(3).to_string(index=False))
    if args.move_flagged_to is not None and len(bad):
        args.move_flagged_to.mkdir(parents=True, exist_ok=True)
        for name in bad['file']:
            shutil.move(str(args.paired_dir / name), str(args.move_flagged_to / name))
        print(f'\nmoved {len(bad)} files to {args.move_flagged_to}')


if __name__ == '__main__':
    main()
