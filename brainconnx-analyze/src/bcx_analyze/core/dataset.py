"""AnalysisDataset — the seam between the generic core and any feature adapter.

The analysis seam, interface ② (``docs/design_notes.md`` §2). The generic harness operates
only on this object; the connectivity adapter *builds* it and *interprets* its
``feature_meta`` for back-projection. ``feature_meta`` is opaque to the core.

The one load-bearing property is row alignment: ``X``, ``y``, ``groups``,
``confounds``, every ``aux`` channel, and ``sample_meta`` all share the same
row order, and ``aux`` channels are additionally column-aligned to ``X``. Every
leakage-safety guarantee downstream rests on it, so it is validated on
construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_TASKS = frozenset({"classification", "regression", "clustering"})


class DatasetError(Exception):
    """An AnalysisDataset violates a shape or alignment invariant."""


@dataclass(frozen=True)
class AnalysisDataset:
    """One (ROI set × feature block) ready for the generic harness.

    Attributes
    ----------
    X:            ``[n_samples, n_features]`` float feature matrix.
    groups:       ``[n_samples]`` grouping key (subject id) for grouped CV.
    feature_meta: one row per feature, indexed by ``feature_id``; OPAQUE to the
                  core (the adapter reads its columns for back-projection).
    sample_meta:  one row per sample (subject_id, source_folder, group, …).
    task:         ``'classification' | 'regression' | 'clustering'``.
    y:            ``[n_samples]`` outcome, or ``None`` for unsupervised.
    confounds:    ``[n_samples, n_confounds]`` float, or ``None``.
    aux:          row+column-aligned side channels, each ``[n_samples,
                  n_features]`` (e.g. split-half ``half1`` / ``half2`` for the
                  reliability filter).
    """

    X: np.ndarray
    groups: np.ndarray
    feature_meta: pd.DataFrame
    sample_meta: pd.DataFrame
    task: str
    y: np.ndarray | None = None
    confounds: np.ndarray | None = None
    aux: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        X = self.X
        if X.ndim != 2:
            raise DatasetError(f"X must be 2D [n_samples, n_features], got shape {X.shape}")
        n, p = X.shape

        if self.task not in _TASKS:
            raise DatasetError(f"task must be one of {sorted(_TASKS)}, got {self.task!r}")

        if self.groups.shape != (n,):
            raise DatasetError(f"groups must be [n_samples]=({n},), got {self.groups.shape}")

        if self.task in {"classification", "regression"} and self.y is None:
            raise DatasetError(f"task {self.task!r} requires y")
        if self.y is not None and self.y.shape[0] != n:
            raise DatasetError(f"y length {self.y.shape[0]} != n_samples {n}")

        if self.confounds is not None and self.confounds.shape[0] != n:
            raise DatasetError(f"confounds has {self.confounds.shape[0]} rows != n_samples {n}")

        for name, a in self.aux.items():
            if a.shape != X.shape:
                raise DatasetError(
                    f"aux[{name!r}] shape {a.shape} != X shape {X.shape} "
                    f"(aux is row- and column-aligned to X)"
                )

        if len(self.feature_meta) != p:
            raise DatasetError(f"feature_meta has {len(self.feature_meta)} rows != n_features {p}")
        if len(self.sample_meta) != n:
            raise DatasetError(f"sample_meta has {len(self.sample_meta)} rows != n_samples {n}")

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def feature_ids(self) -> list:
        return list(self.feature_meta.index)


def subset_dataset(dataset: AnalysisDataset, idx) -> AnalysisDataset:
    """Return a new :class:`AnalysisDataset` holding only the rows ``idx``.

    Every row-aligned field is sliced by the same positional index — ``X``,
    ``y``, ``groups``, ``confounds`` (when present), **every** ``aux`` channel and
    ``sample_meta`` (``.iloc``, index reset) — so the §2.1 row-alignment
    invariant is preserved by construction and re-validated on the new object.
    ``feature_meta`` and ``task`` are unchanged: a row subset never touches the
    feature axis. The original dataset is not modified (arrays are copied by the
    fancy indexing, the frames by ``.iloc``).

    This is what the nested-CV driver hands to an inner cross-validation: the
    outer *train* rows only, with their own split halves and confounds, so
    nothing an inner fold sees can come from an outer test row.
    """
    idx = np.asarray(idx)
    if idx.ndim != 1:
        raise DatasetError(f"idx must be a 1D index array, got shape {idx.shape}")
    if idx.dtype == bool:
        if idx.shape[0] != dataset.n_samples:
            raise DatasetError(
                f"boolean idx has {idx.shape[0]} entries != n_samples {dataset.n_samples}"
            )
        idx = np.flatnonzero(idx)
    if idx.size and (idx.min() < 0 or idx.max() >= dataset.n_samples):
        raise DatasetError(
            f"idx out of range [0, {dataset.n_samples}) : min {idx.min()}, max {idx.max()}"
        )
    return AnalysisDataset(
        X=dataset.X[idx],
        groups=dataset.groups[idx],
        feature_meta=dataset.feature_meta,
        sample_meta=dataset.sample_meta.iloc[idx].reset_index(drop=True),
        task=dataset.task,
        y=None if dataset.y is None else dataset.y[idx],
        confounds=None if dataset.confounds is None else dataset.confounds[idx],
        aux={k: v[idx] for k, v in dataset.aux.items()},
    )
