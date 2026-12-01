#!/usr/bin/env python3
"""
Recover recordings from the newer timing sheets of the respiratory archive.
==========================================================================

Each subject has two copies of its `<ID>_audio.xlsx` timing sheet: one in the
speech archive (the raw subject folders used by the extractor) and a newer one
in the respiratory archive (`breathing acquisitions/<ID>/<ID>_audio.xlsx`). For
a few tasks the newer sheet holds an OEP falling edge where the older one is
blank or marked "?", so those recordings could never be paired.

Without --only, the script lists every task whose falling edge is blank in the
speech sheet but numeric in the respiratory sheet, and every task where the two
sheets disagree. With --only SID:TASK ..., it re-extracts the listed recordings
into --out-dir (Excel start/stop + auto-trim, as the rest of the corpus) with
the newer falling edge. Run scripts/audit_sync_physical.py on --out-dir before
moving anything into the paired corpus: the newer sheet is not right
everywhere (for LePo a_2 and SaFe a_2 its 1 s different edges put more voiced
frames on inspiratory flow than the older ones).

Usage:
    python scripts/recover_timing_edges.py --resp-zip "M:/A_THESIS_POLIMI_M2/DATASET_RESPIRATORY_ZOCCO.zip" \
        --raw-root "M:/.../voice acquisitions" --out-dir data_target/healthy_subjects/paired_recovered \
        [--only NiAn:r RoDi:a_2 RoDi:r]
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reextract_subject import reextract  # noqa: E402


def _num(x):
    try:
        return float(str(x).replace(',', '.'))
    except (TypeError, ValueError):
        return np.nan


def _edges(xlsx_source):
    t = pd.read_excel(xlsx_source, sheet_name='Timing')
    lab = t.columns[0]
    return {str(r[lab]).strip(): r.get('falling edge') for _, r in t.iterrows()}


def compare_sheets(resp_zip: Path, raw_root: Path) -> pd.DataFrame:
    Z = zipfile.ZipFile(resp_zip)
    rows = []
    for n in Z.namelist():
        if not n.endswith('_audio.xlsx') or n.count('/') != 2:
            continue
        sid = n.split('/')[1]
        folders = sorted(Path(raw_root).glob(f'*_{sid}'))
        if len(folders) != 1 or not (folders[0] / f'{sid}_audio.xlsx').exists():
            continue
        new, old = _edges(io.BytesIO(Z.read(n))), _edges(folders[0] / f'{sid}_audio.xlsx')
        for task, v in new.items():
            vn, vo = _num(v), _num(old.get(task))
            if np.isfinite(vn) and not np.isfinite(vo):
                rows.append(dict(subject=sid, task=task, edge_resp=vn, edge_speech=old.get(task), kind='only in respiratory sheet'))
            elif np.isfinite(vn) and np.isfinite(vo) and abs(vn - vo) > 0.01:
                rows.append(dict(subject=sid, task=task, edge_resp=vn, edge_speech=vo, kind='sheets differ'))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description='Recover recordings from the newer timing sheets')
    ap.add_argument('--resp-zip', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--only', nargs='*', default=None, help='SID:TASK recordings to re-extract')
    args = ap.parse_args()

    cmp = compare_sheets(args.resp_zip, args.raw_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cmp.to_csv(args.out_dir / 'timing_sheet_comparison.csv', index=False)
    print(cmp.to_string(index=False))
    if not args.only:
        return
    rows = []
    for item in args.only:
        sid, task = item.split(':', 1)
        hit = cmp[(cmp.subject == sid) & (cmp.task == task)]
        if hit.empty:
            rows.append(dict(subject=sid, task=task, status='no newer edge')); continue
        folder = sorted(args.raw_root.glob(f'*_{sid}'))[0]
        res = reextract(folder, args.out_dir, timing='excel', tasks=[task], verbose=False,
                        falling_edges={task: float(hit.edge_resp.iloc[0])})
        rows += [{**r, 'edge_used': float(hit.edge_resp.iloc[0])} for r in res]
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / 'recovered_extraction.csv', index=False)
    print('\n' + out.to_string(index=False))


if __name__ == '__main__':
    main()
