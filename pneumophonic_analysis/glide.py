"""
Glide (A-GLIDE, task ``a_7``): pitch, signal level and compartments in two parts.

Zocco (2025) splits each glide into a lower part P1 and a higher part P2 at the
largest upward jump of the log spectral centroid, and reports that the rib cage
carries a larger share of the expired air in P2 ("higher F0 reached through more
rib-cage recruitment rather than more flow"). P2 is also later in the breath and
louder, so this module provides what is needed to test the claim against a
control: the same split applied to the long flat vowel ``a_2`` of the same
subject, after the same volume of air has been expired.

Functions
---------
load_zocco_glide      her split times and P1/P2 %RC from the respiratory archive
glide_render          path of the glide render of a subject
praat_f0              F0 of a render segment with a wide pitch range (Praat cc)
expired_volume        air expired since the start of a recording (running minimum)
index_at_expired      first frame where a given volume has been expired
part_summary          duration, expired volume, flow, %RC, level and F0 of one part

Times: her workbook gives times after the falling edge of ``sync_signal.wav``
(render time minus 1.5 s), like the timing sheets; ``load_zocco_glide`` returns
render times. Her OEP split times agree with our alignment to the sample.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .paired_features import phase_rc_contribution

ZOCCO_GLIDE_BOOK = 'breathing acquisitions/AG_CROSS.xlsx'
ZOCCO_TIME_OFFSET_S = 1.5       # her glide times = render time - 1.5 s
GLIDE_RENDERS = ('phonema_a_7_2.wav', 'phonema_a_7.wav')


def load_zocco_glide(resp_zip) -> pd.DataFrame:
    """Zocco's glide split and P1/P2 compartment values, one row per subject.

    Columns: subject_id, z_start, z_split, z_end (render seconds), z_split_oep
    (seconds in her OEP file), z_dur_p1, z_dur_p2, z_dv_p1, z_dv_p2 (L expired),
    z_rc_p1, z_rc_p2 (%RC, volume-change share of the rib cage, in %).
    """
    z = zipfile.ZipFile(resp_zip)
    book = pd.ExcelFile(io.BytesIO(z.read(ZOCCO_GLIDE_BOOK)))
    cross = book.parse('CROSS').dropna(subset=['ID'])
    met = book.parse('metrics').dropna(subset=['Subject_ID'])
    out = pd.DataFrame({
        'subject_id': cross['ID'].astype(str).str.strip(),
        'z_split_oep': cross['Split_Abs_Dat'],
        'z_dur_p1': cross['Dur_P1'], 'z_dur_p2': cross['Dur_P2'],
        'z_dv_p1': cross['DeltaV_CW_P1'], 'z_dv_p2': cross['DeltaV_CW_P2'],
        'z_rc_p1': cross['PercDelta_RC_P1'], 'z_rc_p2': cross['PercDelta_RC_P2'],
    })
    m = pd.DataFrame({
        'subject_id': met['Subject_ID'].astype(str).str.strip(),
        'z_start': met['total_phonation_start'] + ZOCCO_TIME_OFFSET_S,
        'z_split': met['peak_split_time'] + ZOCCO_TIME_OFFSET_S,
        'z_end': met['total_phonation_end'] + ZOCCO_TIME_OFFSET_S,
    })
    return m.merge(out, how='outer', on='subject_id')


def glide_render(raw_root, subject_id: str) -> Optional[Path]:
    """Render of the glide of one subject (``phonema_a_7_2.wav`` or ``phonema_a_7.wav``)."""
    folders = sorted(Path(raw_root).glob(f'*_{subject_id}'))
    if len(folders) != 1:
        return None
    for name in GLIDE_RENDERS:
        p = folders[0] / 'renders' / name
        if p.exists():
            return p
    return None


def praat_f0(wav, start: float, end: float, frame_times: np.ndarray,
             fmin: float = 60.0, fmax: float = 1000.0) -> np.ndarray:
    """F0 (Hz) of the render segment [start, end] at the given frame times (s from start).

    Praat's cross-correlation tracker with a wide range, so that a glide is not cut
    at the 350 Hz ceiling of the paired files. Unvoiced frames are NaN.
    """
    import librosa
    import parselmouth
    y, sr = librosa.load(str(wav), sr=None, mono=True, offset=float(start),
                         duration=float(end - start))
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    t = pitch.xs()
    f = pitch.selected_array['frequency']
    f = np.where(f > 0, f, np.nan)
    if len(t) == 0:
        return np.full(len(frame_times), np.nan)
    idx = np.clip(np.searchsorted(t, frame_times), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    nearest = np.where(np.abs(t[prev] - frame_times) < np.abs(t[idx] - frame_times), prev, idx)
    out = f[nearest]
    out[np.abs(t[nearest] - frame_times) > 0.02] = np.nan
    return out


def expired_volume(vcw: np.ndarray) -> np.ndarray:
    """Air expired since the first frame (L): first value minus the running minimum."""
    v = np.asarray(vcw, dtype=float)
    return v[0] - np.minimum.accumulate(v)


def index_at_expired(vcw: np.ndarray, litres: float) -> Optional[int]:
    """First frame at which `litres` have been expired, or None if never reached."""
    ex = expired_volume(vcw)
    hit = np.nonzero(ex >= litres)[0]
    return int(hit[0]) if len(hit) else None


def part_summary(df: pd.DataFrame, i0: int, i1: int, f0: Optional[np.ndarray] = None,
                 min_range: float = 0.05) -> dict:
    """Summary of frames [i0, i1) of a paired recording.

    dur (s), dv (L expired over the part), flow (L/s, positive = expiration),
    rc (Zocco's %RC as a fraction: slope of Vrc against Vcw, see
    ``phase_rc_contribution``), rc_end ((Vrc start - end) / (Vcw start - end)),
    level_db (median signal level, relative dB), f0_st (median F0 in semitones
    re 100 Hz, from `f0` if given), vol_frc (mean volume re the in-task FRC is
    left to the caller).
    """
    sl = slice(int(i0), int(i1))
    t = df['time'].values[sl]
    vcw = df['vcw'].values[sl]
    vrc = df['vrc'].values[sl]
    out = dict(dur=float(t[-1] - t[0]) if len(t) > 1 else np.nan, n=len(t))
    if len(t) < 3:
        return {**out, 'dv': np.nan, 'flow': np.nan, 'rc': np.nan, 'rc_end': np.nan,
                'level_db': np.nan, 'f0_st': np.nan}
    dv = float(vcw[0] - vcw[-1])
    out['dv'] = dv
    out['flow'] = dv / out['dur'] if out['dur'] > 0 else np.nan
    out['rc'] = phase_rc_contribution(vrc, vcw, min_range=min_range)
    out['rc_end'] = float((vrc[0] - vrc[-1]) / dv) if abs(dv) >= min_range else np.nan
    out['level_db'] = float(np.nanmedian(df['level_db'].values[sl]))
    if f0 is not None:
        ff = np.asarray(f0, dtype=float)[sl]
        out['f0_st'] = float(np.nanmedian(12 * np.log2(ff / 100.0))) if np.isfinite(ff).any() else np.nan
    else:
        out['f0_st'] = np.nan
    return out
