#!/usr/bin/env python3
"""
Speech breathing tables: breath groups of the reading and air use of the phrases.
================================================================================

Builds the two tables analysed in notebook n°12 (leads A and B):

- breath_groups.csv : one row per breath group of every `testo` recording
  (`speech_breathing.breath_group_table`);
- phrases.csv       : one row per sentence `f_1`..`f_5` (`speech_breathing.phrase_summary`);
- vital_capacity.csv: Zocco's OEP vital capacity per subject, if --resp-zip is given.

Usage:
    python scripts/analyze_speech_breathing.py --paired-dir data_target/healthy_subjects/paired \
        --output-dir data_target/healthy_subjects/speech_breathing \
        [--resp-zip "M:/A_THESIS_POLIMI_M2/DATASET_RESPIRATORY_ZOCCO.zip"]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pneumophonic_analysis.paired_features import PairedFeatureExtractor  # noqa: E402
from pneumophonic_analysis.speech_breathing import (  # noqa: E402
    PHRASES, breath_group_table, load_vital_capacity, phrase_summary)


def build_tables(paired_dir: Path, vc: pd.DataFrame = None):
    vc_map = {} if vc is None else dict(zip(vc['subject_id'], vc['vc_l']))
    groups, phrases = [], []
    for f in sorted(Path(paired_dir).glob('*.h5')):
        task = f.stem.split('_', 1)[1] if '_' in f.stem else ''
        if task != 'testo' and task not in PHRASES:
            continue
        df, attrs = PairedFeatureExtractor.load_hdf5(f)
        vc_l = vc_map.get(attrs.get('subject_id'), np.nan)
        if task == 'testo':
            g = breath_group_table(df, attrs, vc_l=vc_l)
            if not g.empty:
                groups.append(g)
        else:
            phrases.append(phrase_summary(df, attrs, vc_l=vc_l))
    bg = pd.concat(groups, ignore_index=True) if groups else pd.DataFrame()
    return bg, pd.DataFrame(phrases)


def main():
    ap = argparse.ArgumentParser(description='Breath-group and phrase tables (notebook n°12)')
    ap.add_argument('--paired-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--resp-zip', type=Path, default=None)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vc = None
    if args.resp_zip:
        vc = load_vital_capacity(args.resp_zip)
        vc.to_csv(args.output_dir / 'vital_capacity.csv', index=False)
        print(f"vital capacity: {len(vc)} subjects ({int((~vc['consistent']).sum())} inconsistent)")
    bg, ph = build_tables(args.paired_dir, vc)
    bg.to_csv(args.output_dir / 'breath_groups.csv', index=False)
    ph.to_csv(args.output_dir / 'phrases.csv', index=False)
    print(f"breath groups: {len(bg)} from {bg['subject_id'].nunique() if len(bg) else 0} readers")
    print(f"phrases: {len(ph)} from {ph['subject_id'].nunique() if len(ph) else 0} subjects")


if __name__ == '__main__':
    main()
