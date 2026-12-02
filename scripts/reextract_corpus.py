#!/usr/bin/env python3
"""
Re-extract the whole paired corpus from the raw data.
=====================================================

Produces one new .h5 for every file of a reference corpus (same subjects, same
tasks), with the current extractor, then compares each new file with its
reference: same audio window? how far did the OEP move?

Written for feature version 3 (2026-12-01): the audio falling edge is now read
from the sync pulse inside each render (1.5-2.5 s), not from sync_signal.wav
(0.5-1.5 s), which had put the OEP 1.0 s late in every file up to version 2.
The stored .h5 cannot be repaired in place because the OEP outside the stored
window is not kept, hence this re-extraction.

Windows reproduce how the reference corpus was built:
  * default: Excel `start`/`stop` + auto-trim (as batch_extract.py);
  * FrRo: render-suggested timings (its Excel sheet was mis-filled, see
    reextract_subject.py), and FrRo a_2 / a_3 cut to the reference length (a
    trailing laugh and a trailing cough were removed by hand).

Version 4 (2026-12-02): the timing sheets give `start`/`stop` as times after
the falling edge of `sync_signal.wav` (1.5 s), not render times, so every
window of versions 1-3 closed about 1.45 s before the end of phonation
(phrases kept only their first 0.5-1 s). Pass --excel-offset 1.5 to place the
windows on the render. With --resp-zip, a task that has no falling edge in the
speech sheet takes the one of the newer respiratory sheet (the four recordings
recovered in notebook n°10 §7b).

Re-running the same command resumes: files already re-extracted (listed as ok
in reextraction_comparison.csv) are kept, and the run stops cleanly if the raw
drive disappears.

Usage:
    python scripts/reextract_corpus.py \
        --raw-root "M:/A_THESIS_POLIMI_M2/uncompressed _DATASET_SPEECH_ZoccoBianca/Speech analysis/DATA/voice acquisitions" \
        --ref-dir data_target/healthy_subjects/paired \
        --out-dir data_target/healthy_subjects/paired_v3
    # version 4:
    python scripts/reextract_corpus.py --raw-root "..." \
        --ref-dir data_target/healthy_subjects/paired_backup_v3 \
        --out-dir data_target/healthy_subjects/paired_v4 --excel-offset 1.5 \
        --resp-zip "M:/A_THESIS_POLIMI_M2/DATASET_RESPIRATORY_ZOCCO.zip"
    # (version 4 became the live `paired/` on 2026-12-02; version 3 kept as
    #  paired_backup_v3/, the set-aside files of version 3 as paired_excluded_sync_v3/)
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reextract_subject import reextract  # noqa: E402
from recover_timing_edges import compare_sheets  # noqa: E402

SUGGESTED_TIMING_SUBJECTS = {'FrRo'}
TRIM_END_TO_REFERENCE = {('FrRo', 'a_2'), ('FrRo', 'a_3')}   # trailing laugh / cough cut by hand


def oep_lag_sec(ref_vcw, new_vcw, fps, max_lag_s=2.0):
    """Lag L (s) such that ref(t) ~ new(t + L): +1.0 means the reference OEP was 1 s late."""
    n = min(len(ref_vcw), len(new_vcw))
    best, best_err = np.nan, np.inf
    kmax = min(int(max_lag_s * fps), n - 1)
    for k in range(-kmax, kmax + 1):
        if k >= 0:
            a, b = ref_vcw[:n - k], new_vcw[k:n]
        else:
            a, b = ref_vcw[-k:n], new_vcw[:n + k]
        if len(a) < fps:
            continue
        err = float(np.mean((a - b) ** 2))
        if err < best_err:
            best, best_err = k / fps, err
    return best, best_err


def compare(ref_path, new_path):
    out = {}
    with h5py.File(ref_path, 'r') as r, h5py.File(new_path, 'r') as n:
        fps = r.attrs['sr_audio'] / r.attrs['hop_length']
        out['frames_ref'] = int(r.attrs['n_frames'])
        out['frames_new'] = int(n.attrs['n_frames'])
        a, b = r['aligned/rms_audio'][:], n['aligned/rms_audio'][:]
        m = min(len(a), len(b))
        out['same_audio'] = bool(len(a) == len(b) and m > 2 and np.corrcoef(a, b)[0, 1] > 0.999)
        out['oep_lag_s'], out['oep_lag_err'] = oep_lag_sec(r['aligned/vcw'][:], n['aligned/vcw'][:], fps)
    return out


def main():
    ap = argparse.ArgumentParser(description="Re-extract the whole paired corpus")
    ap.add_argument('--raw-root', type=Path, required=True)
    ap.add_argument('--ref-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--subjects', nargs='*', default=None)
    ap.add_argument('--excel-offset', type=float, default=0.0,
                    help='seconds added to the Excel start/stop (1.5 for version 4)')
    ap.add_argument('--resp-zip', type=Path, default=None,
                    help='respiratory archive: falling edges missing from the speech sheet')
    args = ap.parse_args()

    resp_edges = defaultdict(dict)
    if args.resp_zip:
        cmp = compare_sheets(args.resp_zip, args.raw_root)
        for _, r in cmp[cmp['kind'] == 'only in respiratory sheet'].iterrows():
            resp_edges[r['subject']][r['task']] = float(r['edge_resp'])

    ref = defaultdict(list)
    for f in sorted(args.ref_dir.glob('*.h5')):
        with h5py.File(f, 'r') as h:
            ref[str(h.attrs['subject_id'])].append(str(h.attrs['task_name']))
    subjects = args.subjects or sorted(ref)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Resume: keep the files already re-extracted (status ok, file present)
    # and only redo the rest. The comparison table is rebuilt from both.
    table = args.out_dir / 'reextraction_comparison.csv'
    rows = []
    if table.exists():
        old = pd.read_csv(table)
        old = old[(old['status'] == 'ok') & old['task'].notna()]
        rows = [r for r in old.to_dict('records')
                if (args.out_dir / f"{r['subject']}_{r['task']}.h5").exists()]
    done = {(r['subject'], r['task']) for r in rows}

    t0 = time.time()
    for sid in subjects:
        todo = [t for t in ref[sid] if (sid, t) not in done]
        if not todo:
            continue
        if not args.raw_root.exists():
            sys.exit(f"raw root not reachable ({args.raw_root}); stopped before {sid}. "
                     f"Reconnect the drive and run again: finished files are kept.")
        folders = sorted(args.raw_root.glob(f'*_{sid}'))
        if len(folders) != 1:
            print(f"{sid}: {len(folders)} raw folders found, skip")
            rows.append(dict(subject=sid, status=f'{len(folders)} raw folders'))
            continue
        timing = 'suggested' if sid in SUGGESTED_TIMING_SUBJECTS else 'excel'
        offset = args.excel_offset if timing == 'excel' else 0.0
        res = reextract(folders[0], args.out_dir, timing=timing, tasks=todo, verbose=False,
                        excel_offset_sec=offset, falling_edges=resp_edges.get(sid))
        if not args.raw_root.exists():
            sys.exit(f"raw root lost during {sid}; run again to resume (its files will be redone).")
        for task in [t for (s, t) in TRIM_END_TO_REFERENCE if s == sid and t in todo]:
            new = args.out_dir / f"{sid}_{task}.h5"
            if not new.exists():
                continue
            with h5py.File(new, 'r') as h:
                start = float(h.attrs['audio_start_sec'])
            with h5py.File(args.ref_dir / f"{sid}_{task}.h5", 'r') as h:
                # n_frames = 1 + len // hop (centred frames) -> aim mid-way into the last hop
                dur = (float(h.attrs['n_frames']) - 0.5) * h.attrs['hop_length'] / h.attrs['sr_audio']
            fix = reextract(folders[0], args.out_dir, timing=timing, tasks=[task],
                            falling_edges=resp_edges.get(sid),
                            windows={task: (start, start + dur)}, verbose=False)
            res = [r for r in res if r['task'] != task] + fix
        for r in res:
            new, refp = args.out_dir / f"{sid}_{r['task']}.h5", args.ref_dir / f"{sid}_{r['task']}.h5"
            if r['status'] == 'ok' and new.exists() and refp.exists():
                r.update(compare(refp, new))
            rows.append(r)
        ok = sum(r['status'] == 'ok' for r in res)
        print(f"{sid}: {ok}/{len(todo)} files  [{time.time() - t0:.0f} s]", flush=True)
        pd.DataFrame(rows).to_csv(table, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(table, index=False)
    good = df[df.get('status') == 'ok']
    print(f"\n{len(good)} files re-extracted out of {sum(len(v) for v in ref.values())} reference files")
    if len(good):
        print(f"same audio window: {int(good['same_audio'].sum())}/{len(good)}")
        print("audio falling edge source:", good['sync'].value_counts().to_dict())
        print("OEP lag of the reference (s): median %.3f, IQR [%.3f, %.3f]" % (
            good['oep_lag_s'].median(), good['oep_lag_s'].quantile(.25), good['oep_lag_s'].quantile(.75)))
    bad = df[df.get('status') != 'ok']
    if len(bad):
        print("\nnot re-extracted:")
        print(bad[['subject', 'task', 'status']].to_string(index=False))


if __name__ == '__main__':
    main()
