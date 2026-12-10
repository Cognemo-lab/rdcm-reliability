"""Split-half reliability per feature (results-format core; reused by the ML filter).

Two criteria over two row-aligned half-session stacks ``h1``, ``h2`` (each
``[n_samples, n_features]``):

- ``"icc_c"`` — pipeline 1's ICC_c: a per-feature two-way, single-measure
  **consistency** ICC(3,1) across subjects, then a **Spearman–Brown step-up** to
  full (two-half) length, ``icc_c = 2·raw / (1 + raw)``. ≈1 when the two halves
  agree, ≈0 for independent noise. Ports ``icc_sb`` / ``icc_sb_cols`` from
  ``bcx_rdcm_qc_group.m`` verbatim (the columnwise form vectorised over ~17k
  connections). Consistency (not absolute-agreement) because the halves are
  arbitrary partitions, not raters with a meaningful mean difference; and **raw
  with no null subtracted** — the ICC_c null (subjects re-paired at random) sits
  at ≈0, so nothing is subtracted (null subtraction is pipeline 1's ICC_s /
  subject tiering only). This is what the mass-univariate
  report and the disattenuation ceiling use.
- ``"sem"`` — the split-half standard error of measurement, ``mean|h1−h2|/√2``
  over subjects; a scale-dependent *error* (not a [0,1] coefficient), in the
  feature's raw units. The ML :class:`ReliabilityFilter`'s default before 0.1.0;
  set it to reproduce an earlier run.
- ``"sem_rel"`` — the same SEM divided by the feature's typical magnitude,
  ``M = mean over subjects of (|h1| + |h2|) / 2`` (label-blind; NaN when
  ``M == 0``, so such a feature is never kept by a filter). Scale-free: within a
  block whose connections all share one prior mean (0 for ``ec_offdiag``), rDCM
  shrinks a connection the data barely inform towards that prior in both halves,
  so its raw SEM is small because both halves sit near 0, not because it is
  precisely measured (review row R128). Dividing by ``M`` puts such a
  prior-collapsed feature behind a large, stable one. The ML default from 0.1.0
  (D8, amended 2026-12-07).

``"sem"`` and ``"sem_rel"`` are errors (**lower is more reliable**); ``"icc_c"`` is a
coefficient (higher is more reliable). The ML settings accept only
:data:`ML_CRITERIA` (:func:`check_ml_criterion`): the filter keeps the lowest
values, and a pooled ICC would carry the group difference (D8).

Subjects without a usable split half carry NaN rows (``sh_available`` False);
such rows are dropped before computing, per feature block.

**D8 — never pooled.** :func:`per_condition_reliability` computes ``icc_c``
*within each condition* and averages the two, so between-group mean differences
never enter the reliability numerator. Here reliability is *reported only*, not
used to select features, so the leakage caution does not bite — but keeping it
per-condition makes it a clean disattenuation input (D25).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

_CRITERIA = ("icc_c", "sem", "sem_rel")
ML_CRITERIA = ("sem", "sem_rel")      # error-like, lower is better: what an ML screen may rank on
_EPS = np.finfo(float).eps  # matches MATLAB `eps` in bcx_rdcm_qc_group.m's den<eps guard


class ReliabilityError(Exception):
    """A reliability computation cannot proceed (bad criterion, missing halves)."""


class ReliabilityWarning(UserWarning):
    """The reported reliability rests on fewer data than it appears to (a warning, never a gate).

    Raised by :func:`per_condition_reliability` when a subject is dropped from every
    feature's reliability because only part of its split-half row is non-finite (R114),
    and when one condition contributes no ICC, so the reported value is the other
    condition's alone (R113; also noted in the result's ``attrs``, which runners echo
    to the manifest).
    """


def reliability_per_feature(
    h1: np.ndarray,
    h2: np.ndarray,
    criterion: str = "icc_c",
) -> np.ndarray:
    """Per-feature reliability between two half-session stacks → ``[n_features]``.

    Rows non-finite in either half (subjects without a split half) are dropped.
    A feature with < 2 usable subjects returns NaN; for ``"sem_rel"`` so does a
    feature whose mean magnitude over the usable rows is 0.
    """
    if criterion not in _CRITERIA:
        raise ReliabilityError(f"criterion must be one of {_CRITERIA}, got {criterion!r}")
    h1 = np.asarray(h1, dtype=float)
    h2 = np.asarray(h2, dtype=float)
    if h1.shape != h2.shape:
        raise ReliabilityError(f"h1 {h1.shape} and h2 {h2.shape} must match")

    keep = np.isfinite(h1).all(axis=1) & np.isfinite(h2).all(axis=1)
    h1, h2 = h1[keep], h2[keep]
    n = h1.shape[0]
    if n < 2:
        return np.full(h1.shape[1], np.nan)

    if criterion == "sem":
        return np.mean(np.abs(h1 - h2), axis=0) / np.sqrt(2.0)
    if criterion == "sem_rel":
        sem = np.mean(np.abs(h1 - h2), axis=0) / np.sqrt(2.0)
        magnitude = np.mean(0.5 * (np.abs(h1) + np.abs(h2)), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(magnitude > 0, sem / magnitude, np.nan)
    return _icc_c(h1, h2)


def check_ml_criterion(criterion) -> str:
    """Refuse a screening criterion an ML filter cannot use; return it unchanged (R120, R127).

    The in-fold :class:`~bcx_analyze.core.infold.ReliabilityFilter` keeps the features
    with the LOWEST values, which is right only for an error-like criterion
    (:data:`ML_CRITERIA`). ``"icc_c"`` is a higher-is-better ratio, so the filter would
    keep the least reliable features; and an ICC computed on the training rows pooled
    across classes rises with the group difference, which D8 calls the leaky option.
    Raises ``ValueError``.
    """
    if criterion not in ML_CRITERIA:
        raise ValueError(
            f"reliability_criterion must be one of {ML_CRITERIA} for an ML screen, got {criterion!r}: "
            "the filter keeps the lowest values, which is right for an error (SEM) only; "
            "'icc_c' is a higher-is-better ratio, and a pooled ICC carries the group difference "
            "(D8's leaky option). 'sem_rel' = SEM / the feature's mean magnitude (scale-free, "
            "the default); 'sem' = split-half SEM in raw units"
        )
    return criterion


def _icc_c(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Spearman–Brown-corrected ICC(3,1) consistency per feature (pipeline 1 ICC_c).

    Verbatim port of ``icc_sb_cols`` in ``bcx_rdcm_qc_group.m`` (the columnwise form
    of ``icc_sb`` / ``icc31``): raw two-way, single-measure, consistency ICC(3,1),
    k=2 (halves), then a Spearman–Brown step-up to full two-half length,
    ``2·raw/(1+raw)``. A degenerate feature (``den < eps``) yields NaN, as in the
    MATLAB source.
    """
    n, k = h1.shape[0], 2
    sm = 0.5 * (h1 + h2)                                    # subject means [n, f]
    gm = sm.mean(axis=0)                                    # grand means   [f]
    ss_b = k * ((sm - gm) ** 2).sum(axis=0)
    ss_w = ((h1 - sm) ** 2).sum(axis=0) + ((h2 - sm) ** 2).sum(axis=0)
    ss_r = n * ((h1.mean(axis=0) - gm) ** 2 + (h2.mean(axis=0) - gm) ** 2)
    ss_e = ss_w - ss_r
    ms_b = ss_b / (n - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    den = ms_b + (k - 1) * ms_e
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(den < _EPS, np.nan, (ms_b - ms_e) / den)
        return 2.0 * raw / (1.0 + raw)


def disattenuation_ceiling(reliability: np.ndarray) -> np.ndarray:
    """Ceiling on an observable correlation given feature reliability: ``√max(r,0)`` (D25)."""
    r = np.asarray(reliability, dtype=float)
    return np.sqrt(np.clip(r, 0.0, None))


def per_condition_reliability(dataset, criterion: str = "icc_c") -> pd.DataFrame:
    """Per-feature reliability, computed within condition and averaged (D8).

    Returns a table indexed by ``dataset.feature_ids`` with a
    ``reliability_<criterion>`` column and, for ``icc_c``, a
    ``disattenuation_ceiling`` column (D25). Requires the split-half ``half1`` /
    ``half2`` aux channels.
    """
    if "half1" not in dataset.aux or "half2" not in dataset.aux:
        raise ReliabilityError(
            "per_condition_reliability needs the 'half1'/'half2' aux channels; "
            "the connectivity adapter supplies them when split-half is available"
        )
    h1, h2 = dataset.aux["half1"], dataset.aux["half2"]
    y = dataset.y
    if y is None:
        raise ReliabilityError("per-condition reliability needs a labelled y")

    _warn_partial_rows(np.asarray(h1, dtype=float), np.asarray(h2, dtype=float))
    conditions = np.unique(y)
    per_cond = [
        reliability_per_feature(h1[y == c], h2[y == c], criterion)
        for c in conditions
    ]
    reliability = np.nanmean(np.vstack(per_cond), axis=0)

    out = pd.DataFrame(
        {f"reliability_{criterion}": reliability},
        index=pd.Index(dataset.feature_ids, name="feature_id"),
    )
    if criterion == "icc_c":
        out["disattenuation_ceiling"] = disattenuation_ceiling(reliability)
    empty = [c.item() if hasattr(c, "item") else c
             for c, r in zip(conditions, per_cond) if not np.isfinite(r).any()]
    if len(conditions) > 1 and empty and len(empty) < len(conditions):
        note = (f"condition(s) {empty} contribute no reliability (fewer than 2 subjects with a "
                f"usable split half): reliability_{criterion} is the other condition's alone, "
                "not the average of two")
        out.attrs["reliability_note"] = note
        warnings.warn(note, ReliabilityWarning, stacklevel=2)
    return out


def _warn_partial_rows(h1: np.ndarray, h2: np.ndarray) -> None:
    """Warn when subjects are dropped from reliability for a *partly* non-finite split-half row (R114).

    An all-NaN row is a subject without a usable split half (expected, D38); a row with
    some finite and some non-finite values drops that subject from every feature's
    reliability too, which is unusual and worth knowing.
    """
    if h1.ndim != 2 or h1.shape != h2.shape:
        return
    both = np.hstack([h1, h2])
    finite = np.isfinite(both)
    partial = int((finite.any(axis=1) & ~finite.all(axis=1)).sum())
    if partial:
        warnings.warn(
            f"{partial} subject row(s) have split-half values that are only partly non-finite; "
            "each such subject is dropped from every feature's reliability (the filter is per "
            "subject, not per feature)",
            ReliabilityWarning, stacklevel=3,
        )
