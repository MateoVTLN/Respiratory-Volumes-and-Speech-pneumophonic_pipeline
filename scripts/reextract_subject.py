#!/usr/bin/env python3
"""
Re-extract one subject from the raw renders with corrected timings.
===================================================================

Runs the M1 paired extraction for every task of a subject, using either the
render-derived **suggested** start/stop (default) or the Excel `start`/`stop`.
The OEP `falling edge` is always read from the Excel `Timing` sheet.

Writes the .h5 to --out-dir (use a review folder to keep the live corpus
untouched, or point it at data_target/<batch>/paired to commit).

Usage:
    python scripts/reextract_subject.py \
        --subject-dir "M:/.../20251112_FrRo" \
        --out-dir data_target/healthy_subjects/paired_FrRo_reextract \
        --timing suggested
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import librosa  # noqa: F401  (ensures the audio backend is importable)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pneumophonic_analysis import create_config
from pneumophonic_analysis.paired_features import PairedFeatureExtractor
from batch_extract import TASK_MAP                  # task -> (audio_file, oep_suffix)
from suggest_timing import analyse_render           # render -> sync/phonation bounds


def load_timing(xlsx, sheet='Timing'):
    df = pd.read_excel(xlsx, sheet_name=sheet)
    lab = df.columns[0]
    df[lab] = df[lab].astype(str).str.strip()
    return df, lab


def reextract(subj, out_dir, timing='suggested', tasks=None, start_margin=0.10,
              stop_margin=0.15, windows=None, verbose=True, falling_edges=None,
              excel_offset_sec=0.0):
    """
    Re-extract one subject folder. Returns one summary dict per task.

    windows: optional {task: (start, stop)} in audio seconds. A listed task
    uses exactly that window with auto-trim OFF (used to reproduce a window
    that was hand-corrected earlier, e.g. FrRo a_2 without its trailing laugh).
    falling_edges: optional {task: OEP falling edge (s)} replacing the value of
    the subject's timing sheet (used for edges found only in the newer timing
    sheets of the respiratory archive, see recover_timing_edges.py).
    excel_offset_sec: added to the Excel `start`/`stop` when timing='excel'.
    The sheets give times after the falling edge of `sync_signal.wav` (1.5 s)
    rather than render times, so 1.5 places the window on the render
    (notebook n°12 section 1); 0.0 reproduces corpus versions 1 to 3.
    """
    subj = Path(subj)
    out_dir = Path(out_dir)
    windows = windows or {}
    falling_edges = falling_edges or {}
    sid = subj.name.split('_', 1)[1] if '_' in subj.name else subj.name
    xlsx = subj / f"{sid}_audio.xlsx"
    renders = subj / "renders"
    if not xlsx.exists():
        raise FileNotFoundError(f"timing workbook not found: {xlsx}")

    tdf, lab = load_timing(xlsx)
    fe = {str(r[lab]).strip(): r.get('falling edge') for _, r in tdf.iterrows()}
    ex = {str(r[lab]).strip(): (r.get('start'), r.get('stop')) for _, r in tdf.iterrows()}

    out_dir.mkdir(parents=True, exist_ok=True)
    config = create_config(data_root=subj.parent, output_root=out_dir.parent)
    extractor = PairedFeatureExtractor(config)

    tasks = tasks or [t for t in tdf[lab].tolist() if t in TASK_MAP]
    if verbose:
        print(f"Subject {sid}: re-extracting {len(tasks)} task(s) [{timing} timings] -> {out_dir}")
    rows = []
    for task in tasks:
        row = dict(subject=sid, task=task, status='ok')
        if task not in TASK_MAP:
            rows.append({**row, 'status': 'not in TASK_MAP'}); continue
        audio_file, oep_suffix = TASK_MAP[task]
        # Resolve the render, tolerating the '_2' take-suffix naming variants seen
        # in the raw data (e.g. u -> u_2.wav, phrase_2 -> phrase_2_2.wav, o -> o_2.wav).
        stem = audio_file[:-4] if audio_file.endswith('.wav') else audio_file
        candidates = [audio_file, audio_file.replace('_2.wav', '.wav'), f"{stem}_2.wav"]
        wav = next((renders / c for c in candidates if (renders / c).exists()), None)
        if wav is None:
            rows.append({**row, 'status': f'render missing ({audio_file})'}); continue
        audio_file = wav.name
        oep_csv = f"csv/{sid}_{oep_suffix}.csv"
        if not (subj / oep_csv).exists():
            rows.append({**row, 'status': f'OEP csv missing ({oep_csv})'}); continue
        falling = falling_edges.get(task, fe.get(task))
        try:
            falling = float(falling)
        except (TypeError, ValueError):
            falling = float('nan')
        if np.isnan(falling):
            rows.append({**row, 'status': 'no falling edge'}); continue

        # timing
        auto_trim = True
        if task in windows:
            start, stop = windows[task]
            auto_trim = False
        elif timing == 'excel':
            start, stop = ex[task]
            start, stop = float(start) + excel_offset_sec, float(stop) + excel_offset_sec
        else:
            y, sr = librosa.load(str(wav), sr=config.audio.sample_rate, mono=True)
            d = analyse_render(y, sr)
            if d['phon_start'] is None:
                rows.append({**row, 'status': 'no phonation detected'}); continue
            floor = (d['sync_end'] or 0.0) + 0.05
            start = round(max(floor, d['phon_start'] - start_margin), 2)
            stop = round(d['phon_end'] + stop_margin, 2)

        try:
            paired = extractor.extract(
                subject_folder=subj, task_name=task, audio_filename=audio_file,
                oep_csv_path=oep_csv, audio_start_sec=float(start),
                audio_end_sec=float(stop), oep_falling_edge_sec=falling,
                auto_trim_phonation=auto_trim)
            paired.metadata['timing_source'] = ('windows' if task in windows else
                                                'excel' if timing == 'excel' else 'render')
            paired.metadata['excel_offset_sec'] = (float(excel_offset_sec)
                                                   if paired.metadata['timing_source'] == 'excel'
                                                   else float('nan'))
            PairedFeatureExtractor.save_hdf5(paired, out_dir / f"{sid}_{task}.h5")
            df = paired.dataframe
            md = paired.metadata
            rows.append({**row, 'win': f"{start}-{stop}",
                         'start': round(md['audio_start_sec'], 3), 'end': round(md['audio_end_sec'], 3),
                         'frames': df.shape[0], 'voiced_pct': round(float((df['voiced'] == 1.0).mean()) * 100),
                         'comp_err': float((df['vrc'] + df['vab'] - df['vcw']).abs().mean()),
                         'sync': md['audio_sync_source'], 'audio_edge': round(md['audio_falling_edge_sec'], 3)})
            if verbose:
                print(f"  ok {task}: {df.shape[0]} frames, audio edge {md['audio_falling_edge_sec']:.3f}s "
                      f"({md['audio_sync_source']})")
        except Exception as e:  # noqa: BLE001
            rows.append({**row, 'status': f'error: {e}'})
            if verbose:
                print(f"  FAILED {task}: {e}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Re-extract a subject with corrected timings")
    ap.add_argument('--subject-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--timing', choices=['suggested', 'excel'], default='suggested')
    ap.add_argument('--start-margin', type=float, default=0.10)
    ap.add_argument('--stop-margin', type=float, default=0.15)
    ap.add_argument('--tasks', nargs='*', default=None, help='subset of task labels')
    args = ap.parse_args()
    try:
        rows = reextract(args.subject_dir, args.out_dir, args.timing, args.tasks,
                         args.start_margin, args.stop_margin)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if rows:
        print("\n--- summary ---")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
