#!/usr/bin/env python3
"""
Add the in-task FRC reference to an existing paired corpus.
===========================================================

The extractor stores `frc_volume`, the FRC of the separate quiet-breathing
baseline recording. Since 2026-12-01 it also stores `frc_volume_in_task`: the
median end-expiratory volume of the quiet breaths recorded before the task in
the SAME OEP acquisition (`paired_features.estimate_in_task_frc`), and
`frc_in_task_n_breaths`. This script adds those two attributes to files
extracted before that date, from the raw OEP csv files, without re-extracting
anything (features and delta_vcw_frc are untouched).

The in-task reference is meaningful when the OEP acquisition holds one task
(a_2, a_3, a_7, r, testo; singers: one take per acquisition). In the shared
vowel (Vocali) and phrase (frasi) acquisitions, the breaths before a task
include the earlier tasks' exhalations, which bias it low.

Usage:
    python scripts/add_in_task_frc.py \
        --paired-dir data_target/healthy_subjects/paired \
        --raw-root "M:/A_THESIS_POLIMI_M2/uncompressed _DATASET_SPEECH_ZoccoBianca/Speech analysis/DATA/voice acquisitions"
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_sync_physical import raw_oep_csv, load_vcw, window_start_sample  # noqa: E402
from pneumophonic_analysis.paired_features import estimate_in_task_frc       # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Add frc_volume_in_task to paired .h5 files')
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path, required=True)
    args = ap.parse_args()
    if not args.raw_root.exists():
        sys.exit(f'raw root not reachable: {args.raw_root}')

    rows, cache = [], {}
    for f in sorted(args.paired_dir.glob('*.h5')):
        sid, task = f.stem.split('_', 1)
        csv = raw_oep_csv(args.raw_root, sid, task)
        if csv is None:
            rows.append(dict(file=f.name, status='raw OEP csv not found')); continue
        if csv not in cache:
            cache = {csv: load_vcw(csv)}
        with h5py.File(f, 'r+') as h:
            frc_in, n = estimate_in_task_frc(cache[csv], float(h.attrs['fs_oep']),
                                             window_start_sample(h.attrs))
            h.attrs['frc_volume_in_task'] = frc_in
            h.attrs['frc_in_task_n_breaths'] = n
            rows.append(dict(file=f.name, subject=sid, task=task, status='ok',
                             frc_baseline=float(h.attrs['frc_volume']), frc_in_task=frc_in, n_breaths=n))
    df = pd.DataFrame(rows)
    ok = df[df['status'] == 'ok']
    print(f"{len(ok)} files updated, in-task FRC found in {int(ok['frc_in_task'].notna().sum())}")
    sus = ok[ok['task'].isin(['a_2', 'a_3'])]
    d = (sus['frc_baseline'] - sus['frc_in_task']).dropna()
    print(f"a_2/a_3: baseline FRC minus in-task FRC: median {d.median():+.3f} L, "
          f"IQR [{d.quantile(.25):+.3f}, {d.quantile(.75):+.3f}], |diff| > 0.5 L in {int((d.abs() > 0.5).sum())}/{len(d)}")
    bad = df[df['status'] != 'ok']
    if len(bad):
        print(bad.to_string(index=False))


if __name__ == '__main__':
    main()
