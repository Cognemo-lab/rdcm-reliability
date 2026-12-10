"""Splitter selection (D10) — the single grouped-CV code path."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
)

from bcx_analyze.core.cv import make_splitter
from bcx_analyze.core.dataset import AnalysisDataset


def _dataset(X, y, groups):
    n, p = X.shape
    return AnalysisDataset(
        X=X, y=np.asarray(y), groups=np.asarray(groups, dtype=object),
        feature_meta=pd.DataFrame(index=pd.Index([f"f{j}" for j in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": list(groups)}),
        task="classification",
    )


def test_paired_uses_leave_one_group_out_no_subject_leaks(make_paired):
    ds = make_paired(n_subj=10, n_feat=4)
    splitter, design = make_splitter(ds.groups, ds.y)
    assert design == "paired"
    assert isinstance(splitter, LeaveOneGroupOut)

    for train_idx, test_idx in splitter.split(ds.X, ds.y, ds.groups):
        train_subs = set(ds.groups[train_idx])
        test_subs = set(ds.groups[test_idx])
        assert train_subs.isdisjoint(test_subs)          # no subject in both sides
        assert len(test_subs) == 1                        # leave-one-subject-out


def test_unpaired_one_row_per_subject_is_stratified_grouped(make_unpaired):
    ds = make_unpaired(n0=15, n1=18, n_feat=5)
    splitter, design = make_splitter(ds.groups, ds.y, n_splits=5)
    assert design == "unpaired"
    assert isinstance(splitter, StratifiedGroupKFold)
    # each subject is one row → grouping is degenerate but still enforced
    for train_idx, test_idx in splitter.split(ds.X, ds.y, ds.groups):
        assert set(ds.groups[train_idx]).isdisjoint(set(ds.groups[test_idx]))


def test_unpaired_too_few_groups_per_class_falls_back_to_groupkfold(make_unpaired):
    # class 1 has only 3 groups < n_splits=5 → cannot stratify → GroupKFold.
    ds = make_unpaired(n0=15, n1=3, n_feat=5)
    splitter, design = make_splitter(ds.groups, ds.y, n_splits=5)
    assert design == "unpaired"
    assert isinstance(splitter, GroupKFold)


def test_unpaired_multi_row_uses_groupkfold_subjects_never_split():
    rng = np.random.default_rng(0)
    # 6 subjects in class 0, 6 in class 1, two rows each (disjoint subject sets).
    subs0 = [f"A{i}" for i in range(6)]
    subs1 = [f"B{i}" for i in range(6)]
    groups = np.array([s for s in subs0 for _ in range(2)]
                      + [s for s in subs1 for _ in range(2)], dtype=object)
    y = np.array([0] * 12 + [1] * 12)
    X = rng.standard_normal((24, 5))
    ds = _dataset(X, y, groups)

    splitter, design = make_splitter(ds.groups, ds.y, n_splits=4)
    assert design == "unpaired"
    assert isinstance(splitter, GroupKFold)
    for train_idx, test_idx in splitter.split(ds.X, ds.y, ds.groups):
        assert set(ds.groups[train_idx]).isdisjoint(set(ds.groups[test_idx]))
