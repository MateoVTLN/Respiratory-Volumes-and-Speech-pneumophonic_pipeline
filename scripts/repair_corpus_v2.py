#!/usr/bin/env python3
"""
Upgrade already-extracted paired HDF5 files to feature version 2 (no raw audio needed).
======================================================================================

What changes, in place (each original is copied to a backup folder first, and a
backup is never overwritten):

  1. MFCC time alignment. Version-1 files computed the MFCCs with librosa's default
     hop of 512 samples but stored them on the 720-sample (15 ms) frame grid, so the
     aligned mfcc_* columns only covered the first 71 % of each recording, stretched
     over its whole length. The full matrix (/mfcc) was stored, so it is resampled at
     the frame times, re-z-scored per coefficient, and written back to /mfcc and to
     aligned/mfcc_*.
  2. spectral_centroid in Hz (version 1 stored FFT-bin indices, x33.3 Hz).
  3. energy = RMS of the processed signal per frame, sqrt(mean(P)) from the stored
     power spectrogram (version 1 used sqrt(mean(P^2)), dominated by the strongest peak).
  4. New columns:
       level_db    signal level, 20*log10(rms_audio) (relative to the file, uncalibrated)
       rc_contrib  rib-cage contribution to the airflow (Zocco's %RC, as a fraction)
       ab_contrib  1 - rc_contrib

It is idempotent: files whose `feature_version` attribute is already >= 2 are skipped.

Usage:
    python scripts/repair_corpus_v2.py --paired-dir data_target/healthy_subjects/paired --dry-run
    python scripts/repair_corpus_v2.py --paired-dir data_target/healthy_subjects/paired --yes
"""
import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pneumophonic_analysis.paired_features import add_derived_columns  # noqa: E402

# This script upgrades version-1 files to version 2 only. Version 3 (audio
# falling edge from the pulse inside the render) needs a re-extraction from
# the raw data, because the OEP outside the stored window is not in the .h5.
FEATURE_VERSION = 2

OLD_MFCC_HOP = 512          # librosa default used by feature version 1


def upgrade_file(path: Path, backup_dir: Path, dry_run: bool) -> dict:
    """Upgrade one .h5 to feature version 2. Returns a small report dict."""
    with h5py.File(str(path), 'r') as f:
        attrs = dict(f.attrs)
        if int(attrs.get('feature_version', 1)) >= FEATURE_VERSION:
            return dict(file=path.name, status='already_v2')
        g = f['aligned']
        df = pd.DataFrame({c: g[c][:] for c in g.keys()})
        mfcc_old = f['mfcc'][:]
        stft = f['stft'][:]

    sr = int(attrs.get('sr_audio', 48000))
    hop = int(attrs.get('hop_length', 720))
    n = len(df)
    if 'rms_audio' not in df.columns:
        return dict(file=path.name, status='skip: no rms_audio column')
    if stft.shape[1] != n:
        return dict(file=path.name, status=f'skip: stft frames {stft.shape[1]} != aligned frames {n}')

    # 1. MFCC on the frame grid: resample the hop-512 matrix at the frame times
    t = df['time'].values.astype(float)
    idx = t * sr / OLD_MFCC_HOP
    src = np.arange(mfcc_old.shape[1])
    mfcc_new = np.vstack([np.interp(idx, src, row) for row in mfcc_old])
    mu = mfcc_new.mean(axis=1, keepdims=True)
    sd = mfcc_new.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    mfcc_new = (mfcc_new - mu) / sd
    r_before = np.corrcoef(df['mfcc_0'].values, np.log(stft.sum(axis=0) + 1e-12))[0, 1]
    r_after = np.corrcoef(mfcc_new[0], np.log(stft.sum(axis=0) + 1e-12))[0, 1]

    # 2. spectral centroid in Hz, 3. energy as frame RMS
    freqs_hz = np.linspace(0.0, sr / 2.0, stft.shape[0])
    centroid = np.sum(freqs_hz[:, None] * stft, axis=0) / (np.sum(stft, axis=0) + 1e-12)
    energy = np.sqrt(np.mean(stft, axis=0))

    new = df.copy()
    for k in range(mfcc_new.shape[0]):
        new[f'mfcc_{k}'] = mfcc_new[k]
    new['spectral_centroid'] = centroid
    new['energy'] = energy
    # 4. level_db, rc_contrib, ab_contrib
    add_derived_columns(new, fps=sr / hop)

    report = dict(file=path.name, status='upgraded' if not dry_run else 'would_upgrade',
                  n_frames=n, mfcc_ratio=round(mfcc_old.shape[1] / n, 4),
                  r_mfcc0_logpow_before=round(float(r_before), 3),
                  r_mfcc0_logpow_after=round(float(r_after), 3),
                  rc_contrib_median=round(float(np.nanmedian(new['rc_contrib'])), 3))
    if dry_run:
        return report

    backup_dir.mkdir(parents=True, exist_ok=True)
    bk = backup_dir / path.name
    if not bk.exists():
        shutil.copy2(str(path), str(bk))

    with h5py.File(str(path), 'r+') as f:
        g = f['aligned']
        for col in new.columns:
            if col in g and col not in [f'mfcc_{k}' for k in range(mfcc_new.shape[0])] + \
                    ['spectral_centroid', 'energy', 'level_db', 'rc_contrib', 'ab_contrib']:
                continue  # unchanged column
            if col in g:
                del g[col]
            g.create_dataset(col, data=new[col].values, compression='gzip')
        del f['mfcc']
        f.create_dataset('mfcc', data=mfcc_new, compression='gzip')
        f.attrs['feature_version'] = FEATURE_VERSION
        f.attrs['mfcc_hop_length'] = hop
        f.attrs['spectral_centroid_unit'] = 'Hz'
        f.attrs['upgraded_to_v2_on'] = date.today().isoformat()
    return report


def main():
    ap = argparse.ArgumentParser(description="Upgrade paired HDF5 files to feature version 2")
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--backup-dir', type=Path, default=None,
                    help='Where originals are copied (default: <paired-dir>/../paired_backup_v1)')
    ap.add_argument('--dry-run', action='store_true', help='Report only, change nothing')
    ap.add_argument('--yes', action='store_true', help='Do not ask for confirmation')
    args = ap.parse_args()

    files = sorted(args.paired_dir.glob('*.h5'))
    if not files:
        sys.exit(f"No .h5 files in {args.paired_dir}")
    backup_dir = args.backup_dir or (args.paired_dir.parent / 'paired_backup_v1')
    print(f"{len(files)} files in {args.paired_dir}  (backup -> {backup_dir})")

    if not args.dry_run and not args.yes:
        if input("Upgrade all files in place (originals backed up)? [y/N]: ").strip().lower() not in ('y', 'yes'):
            print("Cancelled.")
            return

    rows = []
    for i, p in enumerate(files, 1):
        try:
            rows.append(upgrade_file(p, backup_dir, args.dry_run))
        except Exception as e:  # keep going, report at the end
            rows.append(dict(file=p.name, status=f'error: {e}'))
        if i % 100 == 0:
            print(f"  {i}/{len(files)}")
    rep = pd.DataFrame(rows)
    print("\nstatus counts:\n" + rep['status'].value_counts().to_string())
    done = rep[rep['status'].isin(['upgraded', 'would_upgrade'])]
    if len(done):
        print(f"\nMFCC/STFT frame ratio (should be 1.406): median {done['mfcc_ratio'].median():.4f}")
        print(f"corr(mfcc_0, log frame power): before median {done['r_mfcc0_logpow_before'].median():+.3f}"
              f" -> after median {done['r_mfcc0_logpow_after'].median():+.3f}")
        print(f"rc_contrib median over files: {done['rc_contrib_median'].median():.3f}")
    out = args.paired_dir.parent / 'repair_v2_report.csv'
    if not args.dry_run:
        rep.to_csv(out, index=False)
        print(f"\nreport -> {out}")


if __name__ == '__main__':
    main()
