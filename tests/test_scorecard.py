import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]

import numpy as np
from common import PROTECTED, TARGET, make_features, split, threshold_table
from make_synthetic import make

def data():
    return make().rename(columns={"default payment next month": TARGET})

def test_protected_columns_not_used():
    cols = make_features(data()).columns
    assert not set(PROTECTED + ["MARRIAGE", TARGET]) & set(cols)

def test_splits_do_not_overlap():
    a, b, c = split(data())
    assert not (set(a.index) & set(b.index) | set(a.index) & set(c.index) | set(b.index) & set(c.index))
    assert len(a) + len(b) + len(c) == 3000

def test_threshold_costs_by_hand():
    t = threshold_table([0, 0, 1, 1], np.array([.1, .6, .4, .9]), 5, 1)
    row = t[t.threshold == 0.5].iloc[0]
    assert row.bad_loans_approved == 1 and row.good_applicants_rejected == 1
    assert row.cost_per_applicant == 1.5
