"""
Speech breathing: breath groups in connected speech and air use in phrases.
===========================================================================

Two tables built from the paired recordings (notebook n°12):

- `breath_group_table` cuts a reading (task `testo`) into breath groups. A
  breath group is the speech said between two inspirations. For each group it
  stores the inspiration that precedes it (volume, duration, lung volume
  reached), the speech that follows (onset, offset, duration, volume used,
  mean expiratory flow, share of unvoiced speech) and the voice at the start
  and at the end of the group (F0 and signal level relative to the reader's
  own median). Groups are compared with each other at the same moment (their
  onset), which avoids the early/late confound of a single exhale.
- `phrase_summary` gives one row per short sentence (`f_1`..`f_5`): speech
  duration, volume used, mean expiratory flow, volume per syllable and the
  share of unvoiced and silent frames inside the sentence.

`load_vital_capacity` reads the vital capacity measured by Zocco with the OEP
(one workbook per subject in the respiratory archive), so lung volumes can be
given in % of vital capacity.

Conventions: `vcw` in litres, flows in L/s with expiration negative in the
paired file; the tables report expiratory flow as a positive number. Signal
level is relative and uncalibrated: compare it within a recording only.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .paired_features import phase_rc_contribution

# Orthographic syllable counts of the five protocol sentences (no synalepha),
# with the phonetic content they were designed for (COMPLETE_PROTOCOL.docx).
PHRASES = {
    'f_1': dict(text="Il nuovo libro verde è sulla scatola!", syllables=13,
                content='exclamation, all Italian vowels, /s/ and /sk/'),
    'f_2': dict(text="L'uomo e la donna mangiano le uova", syllables=12,
                content='voiced phonemes only'),
    'f_3': dict(text="Le mie nonne non vanno mai al mare", syllables=12,
                content='rich in nasals (voiced)'),
    'f_4': dict(text="Lo zoppo ha toccato il letto", syllables=10,
                content='rich in voiceless plosives (geminates)'),
    'f_5': dict(text="Che cosa ha rotto il gatto?", syllables=9,
                content='question, hard vocal attacks, voiceless plosives'),
}

SILENCE_DB = 20.0     # frames this far below the median voiced level count as silence
EDGE_SEC = 0.5        # length of the onset / offset windows for F0 and level


# --------------------------------------------------------------------------
# Vital capacity (Zocco's OEP manoeuvre)
# --------------------------------------------------------------------------

def load_vital_capacity(resp_zip: Path) -> pd.DataFrame:
    """
    Vital capacity per subject from `breathing acquisitions/<ID>/capacità_vitale.xlsx`.

    Each workbook holds three chest-wall levels of the manoeuvre (resting
    end-expiration, maximal inspiration, maximal expiration) and the derived
    rows `cv` (vital capacity), `ci` (inspiratory capacity) and `ce`
    (expiratory reserve volume). Returns litres for the chest wall (`cw`),
    plus `consistent` = whether ci + ce matches cv within 0.1 L.
    """
    Z = zipfile.ZipFile(resp_zip)
    rows = []
    for n in Z.namelist():
        parts = n.split('/')
        if len(parts) != 3 or not n.endswith('capacità_vitale.xlsx'):
            continue
        sid = parts[1]
        df = pd.read_excel(io.BytesIO(Z.read(n)), header=0)
        if 'cw' not in df.columns:
            continue
        lab = df[df.columns[0]].astype(str).str.strip().str.lower()
        out = dict(subject_id=sid)
        for key, name in (('cv', 'vc_l'), ('ci', 'ic_l'), ('ce', 'erv_l')):
            m = df.loc[lab == key, 'cw']
            out[name] = float(m.iloc[0]) if len(m) and pd.notna(m.iloc[0]) else np.nan
        first_derived = int(np.argmax(lab.isin(['cv', 'ci', 'ce']).values))
        levels = pd.to_numeric(df['cw'].iloc[:first_derived], errors='coerce').dropna()
        levels = levels[levels > 1.0]
        if len(levels) >= 3:
            out['tlc_level_l'] = float(levels.max())
            out['rv_level_l'] = float(levels.min())
        out['consistent'] = bool(np.isfinite(out['vc_l']) and np.isfinite(out['ic_l'])
                                 and np.isfinite(out['erv_l'])
                                 and abs(out['ic_l'] + out['erv_l'] - out['vc_l']) < 0.1)
        rows.append(out)
    return pd.DataFrame(rows).sort_values('subject_id').reset_index(drop=True)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _frame_sec(df: pd.DataFrame) -> float:
    return float(np.median(np.diff(df['time'].values)))


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    return uniform_filter1d(np.asarray(x, dtype=float), max(1, n), mode='nearest')


def _frc(attrs: dict) -> float:
    v = attrs.get('frc_volume_in_task', np.nan)
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = np.nan
    if not np.isfinite(v):
        v = float(attrs.get('frc_volume', np.nan))
    return v


def _speech_masks(df: pd.DataFrame):
    """voiced, unvoiced-but-audible and silent frames, from the recording's own level."""
    voiced = (df['voiced'].values == 1.0)
    level = df['level_db'].values.astype(float)
    ref_level = np.nanmedian(level[voiced]) if voiced.any() else np.nanmedian(level)
    audible = level >= ref_level - SILENCE_DB
    unvoiced = audible & ~voiced
    return voiced, unvoiced, ~audible, ref_level


def _slope(t: np.ndarray, y: np.ndarray, min_points: int = 20) -> float:
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < min_points or np.ptp(t[ok]) <= 0:
        return np.nan
    return float(np.polyfit(t[ok], y[ok], 1)[0])


# --------------------------------------------------------------------------
# Breath detection and breath groups
# --------------------------------------------------------------------------

def detect_inspirations(vcw: np.ndarray, dt: float, smooth_sec: float = 0.2,
                        min_volume: float = 0.10, min_cycle_sec: float = 0.8) -> pd.DataFrame:
    """
    Inspirations in a chest-wall volume trace: each row is one trough -> peak
    rise of at least `min_volume` litres. Columns: start (trough index), peak
    (index), volume (L), duration (s). The first rise is kept only if its
    trough is inside the trace.
    """
    vs = _smooth(vcw, int(round(smooth_sec / dt)))
    dist = max(1, int(round(min_cycle_sec / dt)))
    peaks = find_peaks(vs, prominence=min_volume, distance=dist)[0]
    troughs = find_peaks(-vs, prominence=min_volume, distance=dist)[0]
    rows, prev_peak = [], -1
    for p in peaks:
        cand = troughs[(troughs < p) & (troughs > prev_peak)]
        if len(cand):
            s = int(cand[-1])
            rows.append(dict(start=s, peak=int(p), volume=float(vs[p] - vs[s]),
                             duration=float((p - s) * dt)))
        prev_peak = p
    out = pd.DataFrame(rows, columns=['start', 'peak', 'volume', 'duration'])
    return out[out['volume'] >= min_volume].reset_index(drop=True)


def breath_group_table(df: pd.DataFrame, attrs: dict, vc_l: float = np.nan,
                       min_voiced_sec: float = 0.3, min_speech_sec: float = 0.5) -> pd.DataFrame:
    """
    One row per breath group of a reading. The search interval of group k runs
    from the middle of inspiration k to the middle of inspiration k+1 (or the
    end of the recording); speech = first to last voiced frame in it.

    Respiratory columns: insp_volume, insp_duration (the inspiration before the
    group), init_vol_frc (lung volume at the end of that inspiration, L above
    the resting FRC), onset_vol_frc / offset_vol_frc (at speech onset and
    offset), vol_used, exp_flow (vol_used / speech_dur, L/s), rc_contrib over
    the speech. Acoustic columns (relative to the reader's medians): f0_onset_st,
    f0_offset_st, level_onset_db, level_offset_db, f0_slope_st_s,
    level_slope_db_s, unvoiced_share, silent_share. With a vital capacity,
    the *_frc volumes are also given in % of it (suffix _pvc).
    """
    dt = _frame_sec(df)
    t = df['time'].values.astype(float)
    vcw = df['vcw'].values.astype(float)
    vs = _smooth(vcw, int(round(0.2 / dt)))
    insp = detect_inspirations(vcw, dt)
    if insp.empty:
        return pd.DataFrame()
    voiced, unvoiced, silent, ref_level = _speech_masks(df)
    f0 = df['f0'].values.astype(float)
    ref_f0 = np.nanmedian(f0[voiced]) if voiced.any() else np.nan
    f0_st = 12 * np.log2(f0 / ref_f0)
    level = df['level_db'].values.astype(float) - ref_level
    frc = _frc(attrs)
    n_edge = int(round(EDGE_SEC / dt))

    mids = ((insp['start'] + insp['peak']) // 2).astype(int).tolist()
    rows = []
    for k in range(len(insp)):
        lo = mids[k]
        hi = mids[k + 1] if k + 1 < len(insp) else len(df)
        idx = np.arange(lo, hi)
        v_idx = idx[voiced[idx]]
        if len(v_idx) * dt < min_voiced_sec:
            continue
        on, off = int(v_idx[0]), int(v_idx[-1])
        if (off - on) * dt < min_speech_sec:
            continue
        span = np.arange(on, off + 1)
        sp_v = span[voiced[span]]
        first, last = sp_v[:n_edge], sp_v[-n_edge:]
        n_aud = int(voiced[span].sum() + unvoiced[span].sum())
        row = dict(
            subject_id=attrs.get('subject_id'), task=attrs.get('task_name'),
            group=len(rows) + 1,
            insp_volume=float(insp.loc[k, 'volume']), insp_duration=float(insp.loc[k, 'duration']),
            init_vol_frc=float(vs[insp.loc[k, 'peak']] - frc),
            onset_time=float(t[on]), offset_time=float(t[off]),
            speech_dur=float((off - on) * dt), voiced_dur=float(len(sp_v) * dt),
            onset_vol_frc=float(vs[on] - frc), offset_vol_frc=float(vs[off] - frc),
            vol_used=float(vs[on] - vs[off]),
            rc_contrib=phase_rc_contribution(df['vrc'].values[span], vcw[span]),
            f0_onset_st=float(np.nanmedian(f0_st[first])), f0_offset_st=float(np.nanmedian(f0_st[last])),
            level_onset_db=float(np.nanmedian(level[first])), level_offset_db=float(np.nanmedian(level[last])),
            f0_slope_st_s=_slope(t[sp_v], f0_st[sp_v]), level_slope_db_s=_slope(t[sp_v], level[sp_v]),
            unvoiced_share=float(unvoiced[span].sum() / n_aud) if n_aud else np.nan,
            silent_share=float(silent[span].mean()),
            level_mean_db=float(np.nanmean(level[sp_v])),
        )
        row['exp_flow'] = row['vol_used'] / row['speech_dur'] if row['speech_dur'] > 0 else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out['n_groups'] = len(out)
    out['position'] = (out['group'] - 1) / max(1, len(out) - 1)
    # neighbours: the speech that follows each inspiration is the group itself;
    # the previous group's speech is the control for planning
    out['prev_speech_dur'] = out['speech_dur'].shift(1)
    out['prev_offset_vol_frc'] = out['offset_vol_frc'].shift(1)
    out['pause_before'] = out['onset_time'] - out['offset_time'].shift(1)
    out['f0_reset_st'] = out['f0_onset_st'] - out['f0_offset_st'].shift(1)
    out['level_reset_db'] = out['level_onset_db'] - out['level_offset_db'].shift(1)
    if np.isfinite(vc_l) and vc_l > 0:
        for c in ('init_vol_frc', 'onset_vol_frc', 'offset_vol_frc', 'vol_used', 'insp_volume'):
            out[c + '_pvc'] = 100.0 * out[c] / vc_l
    # quality: voiced frames that fall inside a detected inspiration
    in_insp = np.zeros(len(df), bool)
    for _, r in insp.iterrows():
        in_insp[int(r['start']):int(r['peak']) + 1] = True
    out['qc_voiced_in_insp'] = float((voiced & in_insp).sum() / max(1, voiced.sum()))
    return out


# --------------------------------------------------------------------------
# Phrases
# --------------------------------------------------------------------------

def phrase_summary(df: pd.DataFrame, attrs: dict, vc_l: float = np.nan) -> Dict:
    """
    One row for a short sentence: speech = first to last audible frame (an
    unvoiced consonant can open the sentence, e.g. "Che cosa"). Volume used is
    the drop of the smoothed chest-wall volume from onset to offset.
    """
    dt = _frame_sec(df)
    t = df['time'].values.astype(float)
    vs = _smooth(df['vcw'].values.astype(float), int(round(0.2 / dt)))
    voiced, unvoiced, silent, ref_level = _speech_masks(df)
    aud = np.where(voiced | unvoiced)[0]
    task = attrs.get('task_name')
    out = dict(subject_id=attrs.get('subject_id'), task=task,
               window_sec=float(t[-1] - t[0]) if len(t) else np.nan)
    if len(aud) < 10:
        return out
    on, off = int(aud[0]), int(aud[-1])
    span = np.arange(on, off + 1)
    dur = float((off - on) * dt)
    vol = float(vs[on] - vs[off])
    n_aud = int(voiced[span].sum() + unvoiced[span].sum())
    f0 = df['f0'].values.astype(float)
    v_span = span[voiced[span]]
    tail = v_span[-int(round(0.4 / dt)):] if len(v_span) else v_span
    syl = PHRASES.get(task, {}).get('syllables', np.nan)
    frc = _frc(attrs)
    out.update(
        speech_dur=dur, vol_used=vol, exp_flow=vol / dur if dur > 0 else np.nan,
        vol_per_syllable=vol / syl if syl == syl else np.nan, syllables=syl,
        onset_vol_frc=float(vs[on] - frc), offset_vol_frc=float(vs[off] - frc),
        voiced_share=float(voiced[span].sum() / n_aud) if n_aud else np.nan,
        unvoiced_share=float(unvoiced[span].sum() / n_aud) if n_aud else np.nan,
        silent_share=float(silent[span].mean()),
        level_voiced_db=float(ref_level),
        f0_median=float(np.nanmedian(f0[v_span])) if len(v_span) else np.nan,
        f0_final_slope_st_s=_slope(t[tail], 12 * np.log2(f0[tail] / np.nanmedian(f0[v_span])), 8)
        if len(tail) else np.nan,
        rc_contrib=phase_rc_contribution(df['vrc'].values[span], df['vcw'].values[span]),
    )
    if np.isfinite(vc_l) and vc_l > 0:
        out['vol_used_pvc'] = 100.0 * vol / vc_l
    return out
