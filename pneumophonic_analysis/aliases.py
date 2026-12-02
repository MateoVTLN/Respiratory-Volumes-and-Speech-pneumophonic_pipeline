"""
Presentation-safe subject aliases (S01, S02, ...), frozen.

Figures and notebook observations show subjects as S01..S40 instead of their
codes. Until 2026-12-01 every notebook built the aliases from the alphabetical
order of the subjects present in the paired folder, so adding a subject would
have renumbered everyone after it. The order is now fixed here: the 39 healthy
subjects of corpus versions 1 to 3 keep S01..S39 (their alphabetical order, as
before), and subjects added later get the next numbers in the order they were
added. Any subject not listed gets a number after the last listed one.
"""
from typing import Dict, Iterable

# Healthy cohort, corpus versions 1-3 (alphabetical, Python string order): S01..S39
HEALTHY_V3_ORDER = [
    'AlMo', 'AlVi', 'AnCa', 'AnGu', 'AnSi', 'BeFr', 'CaBl', 'CeFr', 'ChPi', 'FaBa',
    'FeCa', 'FiFe', 'FlCe', 'FrRo', 'GaRo', 'GiCr', 'GiDe', 'GiMo', 'LaCo', 'LaRa',
    'LePa', 'LePo', 'LoFa', 'LuDi', 'MaBr', 'MaCa', 'MaMa', 'MeBr', 'NiAn', 'PaSe',
    'PiSt', 'RoDi', 'SaFe', 'SaMa', 'SabM', 'VaIa', 'VaMa', 'ViCa', 'YlSi',
]

# Added later, in order: S40, S41, ...
ADDED_SUBJECTS = [
    'AnGa',   # 2026-12-01: a_2 and r recovered from the newer timing sheet (notebook n°10 §7b)
]


def subject_aliases(subject_ids: Iterable[str] = ()) -> Dict[str, str]:
    """{subject code: 'Snn'} for every listed subject, plus any extra code in `subject_ids`."""
    order = HEALTHY_V3_ORDER + ADDED_SUBJECTS
    alias = {s: f"S{i + 1:02d}" for i, s in enumerate(order)}
    n = len(order)
    for s in sorted(set(subject_ids) - set(alias)):
        n += 1
        alias[s] = f"S{n:02d}"
    return alias
