#!/usr/bin/env python3
"""
M3 — FRC-State Classification: Resolution vs Accuracy Sweep (with shuffled control)
=================================================================================

Classifies above vs below FRC from audio after averaging consecutive voiced frames into
windows of growing length (15 ms ... 2 s), plus a final 'whole-half' point where each side
of the crossing becomes a single averaged vector (the L3 paired structure).

Same data as analyze_frc_classification.py: sustained a_2 / a_3 recordings that cross the
subject's GENUINE resting FRC, audio features z-scored within subject (feature version 2).

Control: in a sustained vowel the two classes are also "first part" and "second part" of
the breath. For every window size the same classifier is re-run after splitting each
recording at the crossing position of ANOTHER recording (n_perm shuffles). The genuine curve
is FRC-specific only where it clearly rises above that shuffled curve.

Outputs (under --output-dir):
  frc_resolution_sweep.csv   window_sec, n_windows, auc, auc_shuffled_mean/lo/hi
  frc_resolution_sweep.pdf   AUC vs window size, genuine vs shuffled
  resolution_sweep_report.txt

Usage:
    python scripts/analyze_frc_window_sweep.py --paired-dir ... --metadata ... --output-dir ...
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
import sys
if 'ipykernel' not in sys.modules:   # a notebook importing this script keeps inline figures
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pneumophonic_analysis.paired_features import PairedFeatureExtractor
from analyze_l3_stratified import find_genuine_frc_crossing, load_metadata
from analyze_frc_classification import detect_feature_columns, FRC_TASKS

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_predict, LeaveOneGroupOut, GroupKFold
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
except ImportError:
    sys.exit("Requires scikit-learn. Install: pip install scikit-learn")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')

FPS = 66.67                                        # audio feature frame rate (hop 720 @ 48 kHz)
WINDOW_SIZES_SEC = [0.015, 0.1, 0.25, 0.5, 1.0, 2.0]   # + 'whole-half'
MIN_FRAMES_PER_WINDOW = 3
MIN_FRAMES_PER_CLASS = 20


def build_recordings(paired_dir: Path, metadata: pd.DataFrame,
                     frc_source: str = 'baseline') -> Tuple[List[dict], List[str]]:
    """
    Per recording: subject-standardised voiced feature matrix Z (frames x features),
    the frame index of each voiced frame, the recording length and its crossing fraction.
    frc_source='in_task' places the crossing at the in-task FRC (attribute
    frc_volume_in_task) instead of the baseline FRC stored in delta_vcw_frc.
    """
    valid = set(metadata['subject_id'])
    raw, feature_cols = [], None
    for h5 in sorted(paired_dir.rglob('*.h5')):
        try:
            df, meta = PairedFeatureExtractor.load_hdf5(h5)
        except Exception:
            continue
        sid, task = str(meta.get('subject_id')), meta.get('task_name')
        if task not in FRC_TASKS or sid not in valid:
            continue
        if frc_source == 'in_task':
            ref = float(meta.get('frc_volume_in_task', np.nan))
            if not np.isfinite(ref):
                continue
            df = df.copy()
            df['delta_vcw_frc'] = df['vcw'] - ref
        if 'delta_vcw_frc' not in df.columns:
            continue
        if feature_cols is None:
            feature_cols = detect_feature_columns(df)
        cross = find_genuine_frc_crossing(df['delta_vcw_frc'].values)
        if cross is None:
            continue
        n = len(df)
        v = df[(df['voiced'] == 1.0)].dropna(subset=feature_cols)
        idx = v.index.values
        if (idx < cross).sum() < MIN_FRAMES_PER_CLASS or (idx >= cross).sum() < MIN_FRAMES_PER_CLASS:
            continue
        raw.append(dict(subject_id=sid, task=task, X=v[feature_cols].values, idx=idx,
                        n=n, frac=cross / n))
    if not raw:
        raise RuntimeError("No usable sustained recordings with a genuine FRC crossing.")
    by_subject = {}
    for r in raw:
        by_subject.setdefault(r['subject_id'], []).append(r)
    for recs in by_subject.values():
        allx = np.vstack([r['X'] for r in recs])
        mu, sd = allx.mean(axis=0), allx.std(axis=0)
        sd[sd == 0] = 1.0
        for r in recs:
            r['Z'] = (r['X'] - mu) / sd
    logger.info(f"Recordings: {len(raw)} from {len(by_subject)} subjects, {len(feature_cols)} features")
    return raw, feature_cols


def _chunk_means(arr: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return arr
    out = [arr[s:s + w].mean(axis=0) for s in range(0, len(arr), w)
           if len(arr[s:s + w]) >= min(w, MIN_FRAMES_PER_WINDOW)]
    return np.array(out) if out else np.empty((0, arr.shape[1]))


def build_windows(records: List[dict], w_frames: int, whole_half: bool = False,
                  fracs: Optional[np.ndarray] = None):
    """Windows never straddle the split. `fracs` overrides each recording's split fraction."""
    Xs, ys, gs = [], [], []
    for k, r in enumerate(records):
        q = r['frac'] if fracs is None else fracs[k]
        below = r['idx'] >= q * r['n']
        a, b = r['Z'][~below], r['Z'][below]
        if len(a) < MIN_FRAMES_PER_WINDOW or len(b) < MIN_FRAMES_PER_WINDOW:
            continue
        if whole_half:
            a_w, b_w = a.mean(axis=0, keepdims=True), b.mean(axis=0, keepdims=True)
        else:
            a_w, b_w = _chunk_means(a, w_frames), _chunk_means(b, w_frames)
        for w in a_w:
            Xs.append(w); ys.append(0); gs.append(r['subject_id'])
        for w in b_w:
            Xs.append(w); ys.append(1); gs.append(r['subject_id'])
    return np.array(Xs), np.array(ys), np.array(gs)


def classify_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    if len(X) == 0 or len(np.unique(y)) < 2 or len(np.unique(groups)) < 2:
        return float('nan'), float('nan'), len(X)
    n_groups = len(np.unique(groups))
    splits = min(n_splits, n_groups)
    cv = GroupKFold(n_splits=splits) if splits < n_groups else LeaveOneGroupOut()
    clf = LogisticRegression(max_iter=2000, class_weight='balanced')
    try:
        proba = cross_val_predict(make_pipeline(StandardScaler(), clf), X, y, groups=groups,
                                  cv=cv, method='predict_proba')[:, 1]
        return roc_auc_score(y, proba), balanced_accuracy_score(y, (proba >= 0.5).astype(int)), len(X)
    except Exception as e:
        logger.warning(f"  classify failed: {e}")
        return float('nan'), float('nan'), len(X)


def sweep(records: List[dict], n_perm: int = 10, seed: int = 0) -> pd.DataFrame:
    """Genuine and shuffled-crossing AUC for every window size and the whole-half point."""
    fr = np.array([r['frac'] for r in records])
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(fr) for _ in range(n_perm)]
    # the whole-half point is cheap (one vector per half): give it a finer null
    perms_whole = perms + [rng.permutation(fr) for _ in range(max(0, 200 - n_perm))]
    rows = []
    settings = [(w, max(1, round(w * FPS)), False) for w in WINDOW_SIZES_SEC] + [(np.nan, -1, True)]
    for w_sec, w_frames, whole in settings:
        auc, bacc, n_win = classify_auc(*build_windows(records, w_frames, whole))
        null = [classify_auc(*build_windows(records, w_frames, whole, fracs=p))[0]
                for p in (perms_whole if whole else perms)]
        null = np.array([x for x in null if np.isfinite(x)])
        rows.append(dict(window_sec=w_sec, window_frames=w_frames, label='whole-half' if whole else '',
                         n_windows=n_win, auc=auc, bal_acc=bacc,
                         auc_shuffled_mean=float(null.mean()) if len(null) else np.nan,
                         auc_shuffled_lo=float(np.percentile(null, 2.5)) if len(null) else np.nan,
                         auc_shuffled_hi=float(np.percentile(null, 97.5)) if len(null) else np.nan,
                         n_shuffles=len(null),
                         p_shuffled=float((np.sum(null >= auc) + 1) / (len(null) + 1)) if len(null) else np.nan))
        logger.info(f"  {'whole-half' if whole else f'W={w_sec:5.3f}s'}: AUC={auc:.3f}  "
                    f"shuffled={rows[-1]['auc_shuffled_mean']:.3f}  n_windows={n_win}")
    return pd.DataFrame(rows)


def plot_sweep(res: pd.DataFrame, output_path: Path) -> None:
    sw = res[res['window_frames'] > 0]
    wh = res[res['window_frames'] == -1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(sw['window_sec'], sw['auc'], marker='o', color='#4c72b0', lw=2, ms=7, label='genuine FRC split')
    ax.fill_between(sw['window_sec'], sw['auc_shuffled_lo'], sw['auc_shuffled_hi'],
                    color='orange', alpha=0.25, label='shuffled crossings (95%)')
    ax.plot(sw['window_sec'], sw['auc_shuffled_mean'], color='darkorange', lw=1.2, ls='--')
    if not wh.empty:
        x_whole = sw['window_sec'].max() * 1.6
        ax.errorbar(x_whole, wh['auc_shuffled_mean'].iloc[0],
                    yerr=[[wh['auc_shuffled_mean'].iloc[0] - wh['auc_shuffled_lo'].iloc[0]],
                          [wh['auc_shuffled_hi'].iloc[0] - wh['auc_shuffled_mean'].iloc[0]]],
                    fmt='s', color='darkorange', ms=7, capsize=4)
        ax.plot(x_whole, wh['auc'].iloc[0], marker='s', ms=10, color='#4c72b0')
        ax.annotate('whole half', (x_whole, wh['auc'].iloc[0]), textcoords='offset points',
                    xytext=(0, 10), ha='center', fontsize=9)
    ax.axhline(0.5, color='red', ls='--', alpha=0.7, label='chance')
    ax.set_xscale('log'); ax.set_ylim(0.45, 1.0)
    ax.set_xlabel('Aggregation window (seconds, log scale)')
    ax.set_ylabel('ROC-AUC (above vs below FRC, from audio)')
    ax.set_title('Resolution vs accuracy: genuine FRC split vs shuffled crossings')
    ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FRC resolution-accuracy sweep (with control)")
    parser.add_argument('--paired-dir', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--n-perm', type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records, features = build_recordings(args.paired_dir, load_metadata(args.metadata))
    res = sweep(records, n_perm=args.n_perm)
    res.to_csv(args.output_dir / 'frc_resolution_sweep.csv', index=False)
    plot_sweep(res, args.output_dir / 'frc_resolution_sweep.pdf')
    with open(args.output_dir / 'resolution_sweep_report.txt', 'w', encoding='utf-8') as f:
        f.write("M3 — FRC-STATE CLASSIFICATION: RESOLUTION vs ACCURACY (with shuffled control)\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Sustained tasks: {FRC_TASKS}; genuine FRC crossings only\n")
        f.write(f"Recordings: {len(records)}, features: {len(features)}, shuffles: {args.n_perm}\n\n")
        f.write(res.round(3).to_string(index=False))
        f.write("\n\nAUC rises with the window for the genuine AND the shuffled split: averaging\n"
                "exposes the slow drift along the breath. Only the gap between the two curves\n"
                "is attributable to the FRC position itself.\n")
    logger.info(f"\nDone — see {args.output_dir}/frc_resolution_sweep.pdf")


if __name__ == '__main__':
    main()
