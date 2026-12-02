#!/usr/bin/env python3
"""
M3 Option A — FRC-State Classification from Audio (with timing controls)
========================================================================

Question: from the audio frames of a sustained vowel, can a classifier tell whether the
subject is ABOVE or BELOW the functional residual capacity (FRC)?

Design:
  * Sustained tasks a_2, a_3 only (the glide a_7 is a volitional pitch sweep).
  * Only recordings whose chest-wall volume crosses the subject's GENUINE resting FRC
    (baseline-derived `delta_vcw_frc`, same detector as analyze_l3_stratified.py).
  * Each voiced frame is labelled below_frc = 1 after the crossing, 0 before.
  * Audio features are z-scored within subject (removes each person's baseline pitch,
    level, timbre). Paired corpus feature version 2 (aligned MFCCs, level_db).

Why controls are needed: in a sustained vowel "above FRC" is always the first part of
the breath and "below FRC" the second part. Any feature that drifts during the breath
(signal level falling as the lungs empty) separates the two labels without knowing
anything about FRC. Two references are therefore reported:
  * TIME-ONLY model: the frame's relative position in the recording (0..1) as the only
    feature. It shows how much of the task the timing alone solves.
  * SHUFFLED-CROSSING null: the same audio model, but every recording is split at the
    crossing position (fraction of its length) of ANOTHER recording, n_perm times. If the
    genuine AUC sits inside that null, the audio reads the progression of the breath,
    not the FRC threshold itself.

Analyses (ROC-AUC, 0.5 = chance; grouped CV, test subjects never seen in training):
  1) pooled, all audio features      2) F0 only        3) signal level only
  4) time only (reference)           5) shuffled-crossing null of model 1
  6) per subject (leave-one-recording-out)     7) per demographic cell
  8) feature importance (pooled logistic-regression coefficients)

Outputs (under --output-dir):
  frc_classification_report.txt, per_subject_auc.csv, per_subject_auc_hist.pdf,
  frc_clf_feature_importance.pdf, frc_clf_auc_comparison.pdf, frc_clf_shuffled_null.csv

Usage:
    python scripts/analyze_frc_classification.py \\
        --paired-dir data_target/healthy_subjects/paired \\
        --metadata   data_root/healthy_subjects/subjects_metadata.csv \\
        --output-dir data_target/healthy_subjects/M3_frc_classification

Requires scikit-learn.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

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
from analyze_l3_stratified import find_genuine_frc_crossing, load_metadata, assign_demographic_group

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_predict, LeaveOneGroupOut, GroupKFold
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
except ImportError:
    sys.exit("Requires scikit-learn. Install: pip install scikit-learn")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s | %(levelname)s | %(message)s')

FRC_TASKS = ['a_2', 'a_3']   # genuine sustained phonation; a_7 (A-GLIDE) excluded
MIN_FRAMES_PER_CLASS = 20    # min above-FRC and below-FRC voiced frames per recording


def detect_feature_columns(df: pd.DataFrame) -> List[str]:
    """f0, signal level, frame energy, spectral centroid, then mfcc_0..12."""
    base = [c for c in ('f0', 'level_db', 'energy', 'spectral_centroid') if c in df.columns]
    mfcc = sorted([c for c in df.columns if c.lower().startswith('mfcc')],
                  key=lambda s: int(''.join(ch for ch in s if ch.isdigit()) or -1))
    return base + mfcc


# ---------------------------------------------------------------------------
# Labelled, subject-standardised frame dataset
# ---------------------------------------------------------------------------

def build_labeled_dataset(paired_dir: Path, metadata: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Voiced frames of sustained recordings with a genuine FRC crossing, labelled
    below_frc (1) / above_frc (0). Keeps frame_idx, n_frames_rec, rec_id and
    cross_frac so that the labels can be re-drawn for the shuffled control.
    Features are z-scored within subject into '<feat>_z' columns.
    """
    rows, feature_cols, rec_id = [], None, 0
    for h5 in sorted(paired_dir.rglob('*.h5')):
        try:
            df, meta = PairedFeatureExtractor.load_hdf5(h5)
        except Exception:
            continue
        sid, task = meta.get('subject_id'), meta.get('task_name')
        if task not in FRC_TASKS or 'delta_vcw_frc' not in df.columns:
            continue
        if feature_cols is None:
            feature_cols = detect_feature_columns(df)
        cross = find_genuine_frc_crossing(df['delta_vcw_frc'].values)
        if cross is None:
            continue
        n = len(df)
        sub = df.copy()
        sub['frame_idx'] = np.arange(n)
        sub['n_frames_rec'] = n
        sub['below_frc'] = (sub['frame_idx'] >= cross).astype(int)
        if 'voiced' in sub.columns:
            sub = sub[sub['voiced'] == 1.0]
        sub = sub.dropna(subset=feature_cols)
        if (sub['below_frc'] == 0).sum() < MIN_FRAMES_PER_CLASS or \
                (sub['below_frc'] == 1).sum() < MIN_FRAMES_PER_CLASS:
            continue
        out = sub[feature_cols + ['below_frc', 'frame_idx', 'n_frames_rec']].copy()
        out['rel_time'] = out['frame_idx'] / n
        out['subject_id'] = str(sid)
        out['task'] = task
        out['rec_id'] = rec_id
        out['cross_frac'] = cross / n
        rec_id += 1
        rows.append(out)

    if not rows:
        raise RuntimeError("No usable sustained recordings with a genuine FRC crossing.")
    frames = pd.concat(rows, ignore_index=True)
    frames = frames.merge(metadata[['subject_id', 'sex', 'age']], on='subject_id', how='left')
    frames = assign_demographic_group(frames.dropna(subset=['sex', 'age']), 55)

    z_cols = []
    for f in feature_cols:
        zc = f'{f}_z'
        frames[zc] = frames.groupby('subject_id')[f].transform(
            lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else 0.0)
        z_cols.append(zc)
    logger.info(f"Labelled dataset: {len(frames)} voiced frames, "
                f"{frames['rec_id'].nunique()} recordings, {frames['subject_id'].nunique()} subjects, "
                f"below-FRC fraction = {frames['below_frc'].mean():.2f}")
    return frames, z_cols


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _logreg():
    return LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)


def grouped_auc(frames: pd.DataFrame, features: List[str], group_col: str = 'subject_id',
                n_splits: int = 5, label_col: str = 'below_frc') -> Tuple[float, float, int]:
    """Group-aware CV classification -> (AUC, balanced accuracy, n_groups)."""
    n_groups = frames[group_col].nunique()
    if n_groups < 2 or frames[label_col].nunique() < 2:
        return float('nan'), float('nan'), n_groups
    X, y, g = frames[features].values, frames[label_col].values, frames[group_col].values
    splits = min(n_splits, n_groups)
    cv = GroupKFold(n_splits=splits) if splits < n_groups else LeaveOneGroupOut()
    try:
        proba = cross_val_predict(make_pipeline(StandardScaler(), _logreg()), X, y, groups=g,
                                  cv=cv, method='predict_proba')[:, 1]
        return roc_auc_score(y, proba), balanced_accuracy_score(y, (proba >= 0.5).astype(int)), n_groups
    except Exception as e:
        logger.warning(f"  grouped_auc failed: {e}")
        return float('nan'), float('nan'), n_groups


def shuffled_labels(frames: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Labels obtained by splitting each recording at ANOTHER recording's crossing fraction."""
    fr = frames.groupby('rec_id')['cross_frac'].first()
    perm = pd.Series(rng.permutation(fr.values), index=fr.index)
    q = perm.loc[frames['rec_id']].values
    return (frames['frame_idx'].values >= q * frames['n_frames_rec'].values).astype(int)


def shuffled_crossing_null(frames: pd.DataFrame, features: List[str],
                           n_perm: int = 30, seed: int = 0) -> np.ndarray:
    """AUC of the same model when the crossing positions are shuffled between recordings."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_perm):
        f2 = frames.assign(below_frc=shuffled_labels(frames, rng))
        aucs.append(grouped_auc(f2, features)[0])
    return np.array(aucs, dtype=float)


def per_subject_auc(frames: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Leave-one-recording-out classification within each subject (a_2 vs a_3)."""
    records = []
    for sid, sub in frames.groupby('subject_id'):
        if sub['task'].nunique() < 2 or sub['below_frc'].nunique() < 2:
            continue
        try:
            proba = cross_val_predict(make_pipeline(StandardScaler(), _logreg()),
                                      sub[features].values, sub['below_frc'].values,
                                      groups=sub['task'].values, cv=LeaveOneGroupOut(),
                                      method='predict_proba')[:, 1]
            auc = roc_auc_score(sub['below_frc'].values, proba)
        except Exception:
            continue
        records.append({'subject_id': sid, 'n_recordings': sub['task'].nunique(),
                        'n_frames': len(sub), 'auc': auc,
                        'demographic': sub['demographic'].iloc[0]})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_per_subject_auc(per_subj: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(per_subj['auc'], bins=18, color='#55a868', alpha=0.8, edgecolor='black')
    ax.axvline(0.5, color='red', linestyle='--', label='0.5 (chance)')
    ax.axvline(per_subj['auc'].median(), color='green',
               label=f"median = {per_subj['auc'].median():.3f}")
    ax.set_xlabel('Per-subject ROC-AUC (leave-one-recording-out)')
    ax.set_ylabel('Number of subjects')
    ax.set_title(f'Per-subject FRC-state classification from audio\n'
                 f'{(per_subj["auc"] > 0.5).mean():.0%} of subjects above chance (n={len(per_subj)})')
    ax.legend()
    plt.tight_layout(); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)


def plot_feature_importance(frames: pd.DataFrame, features: List[str], output_path: Path) -> None:
    pipe = make_pipeline(StandardScaler(), _logreg())
    pipe.fit(frames[features].values, frames['below_frc'].values)
    coefs = pipe.named_steps['logisticregression'].coef_[0]
    order = np.argsort(np.abs(coefs))
    labels = [features[i].replace('_z', '') for i in order]
    vals = coefs[order]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(features))))
    ax.barh(range(len(vals)), vals, color=['#c44e52' if v < 0 else '#4c72b0' for v in vals], alpha=0.85)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels)
    ax.set_xlabel('Logistic regression coefficient (subject-standardised features)')
    ax.set_title('FRC-state classifier feature importance\nPositive = pushes toward "below FRC"')
    plt.tight_layout(); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)


def plot_auc_comparison(results: dict, null: np.ndarray, output_path: Path) -> None:
    labels = list(results)
    values = [results[k] for k in labels]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(values)), values, color='#4c72b0', alpha=0.85)
    if len(null) and np.isfinite(null).any():
        lo, hi = np.nanpercentile(null, [2.5, 97.5])
        ax.axhspan(lo, hi, color='orange', alpha=0.25, label=f'shuffled-crossing null 95% [{lo:.2f}, {hi:.2f}]')
    ax.axhline(0.5, color='red', linestyle='--', label='chance (0.5)')
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(range(len(values))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('ROC-AUC'); ax.set_title('FRC-state classification AUC across framings')
    for i, v in enumerate(values):
        if np.isfinite(v):
            ax.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout(); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="M3 FRC-state classification (with controls)")
    parser.add_argument('--paired-dir', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--n-perm', type=int, default=30, help='shuffles for the null (default 30)')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata)
    frames, z = build_labeled_dataset(args.paired_dir, metadata)

    res = {}
    res['all audio'], bacc, _ = grouped_auc(frames, z)
    res['F0 only'] = grouped_auc(frames, [c for c in z if c.startswith('f0')])[0]
    res['level only'] = grouped_auc(frames, [c for c in z if c.startswith('level_db')])[0]
    res['time only (ref.)'] = grouped_auc(frames, ['rel_time'])[0]
    per_subj = per_subject_auc(frames, z)
    per_subj.to_csv(args.output_dir / 'per_subject_auc.csv', index=False)
    res['per-subject median'] = per_subj['auc'].median() if len(per_subj) else float('nan')
    for cell in ['YM', 'YF', 'EM', 'EF']:
        sub = frames[frames['demographic'] == cell]
        if sub['subject_id'].nunique() >= 3:
            res[f'{cell}'] = grouped_auc(sub, z)[0]

    logger.info(f"Shuffled-crossing null ({args.n_perm} shuffles)...")
    null = shuffled_crossing_null(frames, z, n_perm=args.n_perm)
    pd.DataFrame({'auc_shuffled': null}).to_csv(args.output_dir / 'frc_clf_shuffled_null.csv', index=False)
    p_perm = (np.sum(null >= res['all audio']) + 1) / (np.sum(np.isfinite(null)) + 1)

    if len(per_subj):
        plot_per_subject_auc(per_subj, args.output_dir / 'per_subject_auc_hist.pdf')
    plot_feature_importance(frames, z, args.output_dir / 'frc_clf_feature_importance.pdf')
    plot_auc_comparison(res, null, args.output_dir / 'frc_clf_auc_comparison.pdf')

    with open(args.output_dir / 'frc_classification_report.txt', 'w', encoding='utf-8') as f:
        f.write("M3 OPTION A — FRC-STATE CLASSIFICATION FROM AUDIO (with timing controls)\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Sustained tasks: {FRC_TASKS}; genuine FRC crossings only\n")
        f.write(f"Frames: {len(frames)}, recordings: {frames['rec_id'].nunique()}, "
                f"subjects: {frames['subject_id'].nunique()}, below-FRC fraction: "
                f"{frames['below_frc'].mean():.2f}\n")
        f.write(f"Features (subject-standardised): {len(z)}\n\n")
        f.write("RESULTS (ROC-AUC; 0.5 = chance)\n" + "-" * 40 + "\n")
        for k, v in res.items():
            f.write(f"  {k:22s} AUC={v:.3f}\n")
        f.write(f"\n  shuffled-crossing null: mean={np.nanmean(null):.3f} "
                f"[{np.nanpercentile(null, 2.5):.3f}, {np.nanpercentile(null, 97.5):.3f}]  "
                f"p(null >= genuine)={p_perm:.3f}\n\n")
        f.write("INTERPRETATION\n" + "-" * 40 + "\n")
        f.write("  The audio separates the first and second part of the breath, but the genuine\n"
                "  FRC position is only FRC-specific if it clearly beats the shuffled null.\n")

    logger.info("\n=== FRC CLASSIFICATION HEADLINE ===")
    for k, v in res.items():
        logger.info(f"  {k:22s} AUC={v:.3f}")
    logger.info(f"  shuffled null: mean={np.nanmean(null):.3f} "
                f"[{np.nanpercentile(null, 2.5):.3f}, {np.nanpercentile(null, 97.5):.3f}]  p={p_perm:.3f}")
    logger.info(f"\nDone — see {args.output_dir}")


if __name__ == '__main__':
    main()
