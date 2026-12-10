"""Single-cohort table outcome — split one bundle into two by a binary table column (D31).

The two-folder designs get their groups from the folders. A single-cohort
dataset (one pipeline-1 folder) gets them from a column of the
subject table (interface ① §1.8) — e.g. a 0/1 disability cluster.
:func:`split_by_outcome` turns the one bundle into **two ordinary**
:class:`~bcx_analyze.connectivity.bundle.RoiSetBundle` s with disjoint subject
ids, one per outcome value. Like D13's
:func:`~bcx_analyze.connectivity.grouping.group_bundle` it is a bundle-level
transform, so every runner takes the halves unchanged:
:func:`~bcx_analyze.connectivity.features.assemble_two_group` sees no shared ids
and picks ``design="unpaired"`` (Welch t, StratifiedGroupKFold, subject-level
permutation), and each manifest's ``source_bundles`` echo carries
``meta["outcome"]`` — the design is provenance for free.

**Missing values — per-analysis listwise drop ("Option B", 2026-09-22).** The
table may hold NaN wherever a value is missing or invalid. A split drops only the
subjects an analysis cannot use, judged on the columns *that analysis* selects —
the outcome and the ``confounds`` it will adjust for — and records every drop:

- bundle subjects with no table row (``not_in_table``);
- rows with a missing ``outcome`` (``missing_outcome``);
- rows with a missing value in any of ``confounds`` (``missing_confound``, per
  column; a subject missing several is listed under each).

Each subject is reported under the first reason that applies, in that order.
Table rows whose id is not in the bundle are ignored but counted. Nothing else
is dropped: QC inclusion stays the runners' job (``BlockSpec.inclusion``), so an
unusable subject is still in its half and is excluded per block downstream.
Different analyses on the same table can therefore have different N; the
manifest says which.

**Downstream call.** Pass the returned ``folder_labels`` and, when adjusting,
the same wide table and the same confounds::

    b0, b1, folder_labels, report = split_by_outcome(
        bundle, table, "cluster", confounds=("age", "sex"))
    print(report.summary())
    run_mass_univariate(
        b0, b1, bundle.label,
        settings=MassUnivSettings(..., covariates=("age", "sex")),
        covariates_table=table, folder_labels=folder_labels, results_root=...)

The covariate loader reads only the selected columns (NaN in the others is
fine), and those are complete for every retained subject because the split
dropped the rest; table rows for dropped subjects are ignored by its merge.
Naming a confound in the runner that was **not** passed to the split is refused
by the loader if a retained subject is missing it — split with every confound
you will adjust for.

**D3 gate.** Columns a cluster label was derived from may be used as neither
the outcome nor a confound; overlap is a hard error. The barred set is the union
of two sources:

- **the sidecar** — when ``table`` is a **path** and
  ``<path>.clustering.json`` (written by
  :func:`~bcx_analyze.connectivity.cluster_run.run_clustering` beside the
  clustered table) exists, its ``barred`` list applies automatically;
- **the argument** — ``barred=`` adds columns explicitly (e.g. clustering done
  elsewhere, or a DataFrame table).

A **DataFrame** table has no sidecar, so only ``barred=`` applies to it. The
union and its sources are recorded as ``meta["outcome"]["barred"]`` (absent
when nothing is barred). The covariate loader reads the same sidecar, so a
runner's ``settings.covariates`` cannot name a barred column either.

The table has one row per subject: a repeated id, or a ``condition`` column at
all (the covariate loader would key on it and demand the folder labels as its
values), is a hard error. Ids match as in the covariate loader (integer ↔ the
first digit run of the bundle id, strings exactly), via the shared
:func:`~bcx_analyze.connectivity.covariates.match_subject_ids`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.bundle import RoiSetBundle, subset_bundle
from bcx_analyze.connectivity.covariates import (
    CONDITION_COL,
    SUBJECT_COL,
    CovariateError,
    _preview,
    check_not_empty,
    integer_id_note,
    match_subject_ids,
    read_clustering_sidecar,
)


class OutcomeError(ValueError):
    """The subject table cannot split the bundle by the requested outcome."""


class OutcomeWarning(UserWarning):
    """A continuous outcome with few distinct values (5 or fewer) is fitted as one linear slope.

    The regression runners treat any outcome with three or more distinct values as
    continuous; an ordinal scale (0 / 1 / 2) is then fitted as if equally spaced. A
    warning, never a gate.
    """


@dataclass(frozen=True)
class OutcomeReport:
    """What a split kept and dropped, and why (echoed as ``meta["outcome"]``).

    ``values`` are the two outcome values (smaller first) and ``labels`` their
    folder labels in the same order; ``n_per_class`` is keyed by label.
    """

    table: str
    column: str
    values: tuple[float, float]
    labels: tuple[str, str]
    n_per_class: dict[str, int]
    confounds_required: list[str]
    n_bundle: int
    not_in_table: list[str] = field(default_factory=list)
    missing_outcome: list[str] = field(default_factory=list)
    missing_confound: dict[str, list[str]] = field(default_factory=dict)
    table_rows_not_in_bundle: int = 0
    barred: dict | None = None      # {"columns", "argument"?, "sidecar"?}; None = nothing barred

    @property
    def n_retained(self) -> int:
        return sum(self.n_per_class.values())

    def as_meta(self) -> dict:
        """JSON-able ``meta["outcome"]`` record (interface ① §1.10)."""
        meta = {
            "table": self.table,
            "column": self.column,
            "values": [_json_number(v) for v in self.values],
            "labels": list(self.labels),
            "n_per_class": dict(self.n_per_class),
            "confounds_required": list(self.confounds_required),
            "dropped": {
                "not_in_table": list(self.not_in_table),
                "missing_outcome": list(self.missing_outcome),
                "missing_confound": {c: list(ids) for c, ids in self.missing_confound.items()},
                "table_rows_not_in_bundle": self.table_rows_not_in_bundle,
            },
        }
        if self.barred:
            meta["barred"] = copy.deepcopy(self.barred)
        return meta

    def summary(self) -> str:
        """Human-readable drop echo for scripts."""
        lines = [
            f"outcome {self.column!r} from {self.table}: "
            + ", ".join(f"{lab} (={_fmt(v)}) n={self.n_per_class[lab]}"
                        for v, lab in zip(self.values, self.labels)),
            f"  bundle subjects {self.n_bundle} -> retained {self.n_retained}",
            f"  confounds required: {self.confounds_required or 'none'}",
            f"  dropped, not in table: {len(self.not_in_table)} {self.not_in_table[:10]}",
            f"  dropped, missing outcome: {len(self.missing_outcome)} {self.missing_outcome[:10]}",
        ]
        for col, ids in self.missing_confound.items():
            lines.append(f"  dropped, missing {col!r}: {len(ids)} {ids[:10]}")
        lines.append(f"  table rows not in the bundle (ignored): {self.table_rows_not_in_bundle}")
        if self.barred:
            src = []
            if "sidecar" in self.barred:
                src.append(f"sidecar {self.barred['sidecar']['file']}")
            if "argument" in self.barred:
                src.append("argument")
            lines.append(f"  barred (D3): {self.barred['columns']} from {' + '.join(src)}")
        return "\n".join(lines)


def split_by_outcome(
    bundle: RoiSetBundle,
    table,
    outcome: str,
    *,
    confounds=(),
    labels: dict | None = None,
    barred=(),
) -> tuple[RoiSetBundle, RoiSetBundle, tuple[str, str], OutcomeReport]:
    """Split ``bundle`` into two disjoint bundles by a binary table column.

    ``table`` is a CSV path or DataFrame (§1.8, one row per subject). ``outcome``
    must be numeric with exactly two distinct non-NaN values across the table.
    ``labels`` optionally maps each value to its folder label; the default is
    ``("<outcome>=<lo>", "<outcome>=<hi>")``, smaller value first (group 0, the
    first folder). Returns ``(bundle_0, bundle_1, folder_labels, report)`` — pass
    ``folder_labels`` to the runners. See the module docstring for the drop rules.

    ``barred`` adds to the columns barred by a clustering sidecar beside a table
    **path** (``<path>.clustering.json``); a DataFrame has no sidecar, so for it
    ``barred`` is the whole bar.
    """
    if "outcome" in bundle.meta:
        prev = bundle.meta["outcome"]
        raise OutcomeError(
            f"bundle {bundle.label!r} is already an outcome split (column "
            f"{prev.get('column')!r}); split the unsplit bundle instead"
        )
    confounds = list(confounds)
    df, table_name = read_subject_table(table)
    barred_record = _barred_record(table, list(barred))
    check_single_cohort_keys(df)
    _check_columns(df, outcome, confounds, barred_record)

    bundle_ids = list(bundle.subject_ids)
    id_note = integer_id_note(df[SUBJECT_COL])
    try:
        ids = match_subject_ids(df[SUBJECT_COL], bundle_ids)
    except CovariateError as err:
        raise OutcomeError(str(err)) from err
    df = df.assign(**{SUBJECT_COL: ids}).reset_index(drop=True)
    rep = df[SUBJECT_COL][df[SUBJECT_COL].duplicated(keep=False)]
    if len(rep):
        raise OutcomeError(
            "single-cohort split needs one row per subject; subject id(s) repeat in the "
            f"table: {_preview(sorted(set(rep)))}"
        )

    values = _outcome_values(df[outcome], outcome)
    folder_labels = _folder_labels(outcome, values, labels)

    in_bundle = set(bundle_ids)
    rows = df.set_index(SUBJECT_COL)
    not_in_table: list[str] = []
    missing_outcome: list[str] = []
    missing_confound: dict[str, list[str]] = {c: [] for c in confounds}
    members: tuple[list[str], list[str]] = ([], [])
    for sid in bundle_ids:
        if sid not in rows.index:
            not_in_table.append(sid)
            continue
        row = rows.loc[sid]
        y = _cell_float(row[outcome])
        if not np.isfinite(y):
            missing_outcome.append(sid)
            continue
        bad = [c for c in confounds if not np.isfinite(_cell_float(row[c]))]
        for c in bad:
            missing_confound[c].append(sid)
        if bad:
            continue
        members[0 if y == values[0] else 1].append(sid)

    n_per_class = {lab: len(m) for lab, m in zip(folder_labels, members)}
    report = OutcomeReport(
        table=table_name,
        column=outcome,
        values=values,
        labels=folder_labels,
        n_per_class=n_per_class,
        confounds_required=confounds,
        n_bundle=len(bundle_ids),
        not_in_table=not_in_table,
        missing_outcome=missing_outcome,
        missing_confound={c: ids for c, ids in missing_confound.items() if ids},
        table_rows_not_in_bundle=int((~df[SUBJECT_COL].isin(in_bundle)).sum()),
        barred=barred_record,
    )
    small = {lab: n for lab, n in n_per_class.items() if n < 2}
    if small:
        raise OutcomeError(
            f"outcome {outcome!r}: fewer than 2 subjects in class(es) {small} after the "
            f"listwise drop — a two-group analysis needs at least 2 per class{id_note}\n"
            + report.summary()
        )

    meta_outcome = report.as_meta()
    b0 = _subset(bundle, members[0], meta_outcome)
    b1 = _subset(bundle, members[1], meta_outcome)
    return b0, b1, folder_labels, report


# --- shared single-cohort table helpers (also used by cluster_run) ---------------

def read_subject_table(source, error: type[Exception] = OutcomeError) -> tuple[pd.DataFrame, str]:
    """``(DataFrame copy, name)`` from a CSV path or DataFrame; name = basename or ``"<DataFrame>"``."""
    if isinstance(source, pd.DataFrame):
        return check_not_empty(source.copy(), error), "<DataFrame>"
    path = Path(source)
    if not path.is_file():
        raise error(f"subject table not found: {path}")
    return check_not_empty(pd.read_csv(path), error), path.name


def check_single_cohort_keys(df: pd.DataFrame, error: type[Exception] = OutcomeError) -> None:
    """A single-cohort table has a ``subject_id`` column and no ``condition`` column."""
    if SUBJECT_COL not in df.columns:
        raise error(
            f"subject table has no {SUBJECT_COL!r} column (columns: {list(df.columns)})"
        )
    if CONDITION_COL in df.columns:
        raise error(
            f"subject table has a {CONDITION_COL!r} column; a single-cohort table needs "
            f"one row per subject and no session key — drop that column"
        )


# --- internals -----------------------------------------------------------------

def _barred_record(table, argument: list[str]) -> dict | None:
    """Union of the sidecar's and the argument's barred columns, with sources; None if empty."""
    try:
        sidecar = read_clustering_sidecar(table)
    except CovariateError as err:
        raise OutcomeError(str(err)) from err
    columns = list(dict.fromkeys([*(sidecar["columns"] if sidecar else []), *argument]))
    if not columns:
        return None
    record: dict = {"columns": columns}
    if sidecar:
        record["sidecar"] = sidecar
    if argument:
        record["argument"] = list(dict.fromkeys(argument))
    return record


def _check_columns(df: pd.DataFrame, outcome: str, confounds: list[str], barred: dict | None) -> None:
    if not isinstance(outcome, str) or not outcome:
        raise OutcomeError(f"outcome must be a column name, got {outcome!r}")
    if len(set(confounds)) != len(confounds):
        raise OutcomeError(f"confounds contain duplicates: {_preview(confounds)}")
    if outcome in confounds:
        raise OutcomeError(
            f"{outcome!r} is both the outcome and a confound; the selectors are mutually "
            "exclusive (interface ① §1.8)"
        )
    barred_cols = set(barred["columns"]) if barred else set()
    barred_hit = [c for c in [outcome, *confounds] if c in barred_cols]
    if barred_hit:
        by = []
        side = barred.get("sidecar")
        if side and set(barred_hit) & set(side["columns"]):
            by.append(f"the clustering sidecar {side['file']}")
        if set(barred_hit) & set(barred.get("argument", ())):
            by.append("the barred= argument")
        raise OutcomeError(
            f"column(s) {_preview(barred_hit)} are barred (D3: variables used to derive "
            f"cluster labels may be neither the outcome nor a confound; barred by "
            f"{' and '.join(by)})"
        )
    if SUBJECT_COL in [outcome, *confounds]:
        raise OutcomeError(f"{SUBJECT_COL!r} is the key column, not a variable")
    missing = [c for c in [outcome, *confounds] if c not in df.columns]
    if missing:
        raise OutcomeError(
            f"column(s) missing from the subject table: {_preview(missing)} "
            f"(table columns: {list(df.columns)})"
        )
    non_numeric = [c for c in [outcome, *confounds] if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise OutcomeError(
            f"non-numeric column(s): {_preview(non_numeric)}; the outcome and confounds must "
            "be numeric (encode categories as numbers upstream, missing as NaN)"
        )


def _cell_float(v) -> float:
    """One table cell as float; any missing marker (NaN, None, ``pd.NA`` of a nullable dtype) is NaN."""
    return np.nan if pd.isna(v) else float(v)


def _outcome_values(col: pd.Series, outcome: str) -> tuple[float, float]:
    vals = col.to_numpy(dtype=float)
    distinct = sorted(set(vals[np.isfinite(vals)].tolist()))
    if len(distinct) != 2:
        raise OutcomeError(
            f"outcome {outcome!r} must have exactly two distinct non-missing values; found "
            f"{len(distinct)}: {_preview([_fmt(v) for v in distinct])}"
        )
    return distinct[0], distinct[1]


def _folder_labels(outcome: str, values: tuple[float, float], labels: dict | None) -> tuple[str, str]:
    if labels is None:
        return tuple(f"{outcome}={_fmt(v)}" for v in values)
    try:
        keyed = {float(k): v for k, v in labels.items()}
    except (TypeError, ValueError) as err:
        raise OutcomeError(f"labels keys must be the outcome's numeric values, got {labels!r}") from err
    if set(keyed) != set(values) or len(keyed) != len(labels):
        raise OutcomeError(
            f"labels must map exactly the outcome values {[_fmt(v) for v in values]}, got "
            f"keys {list(labels)}"
        )
    out = tuple(keyed[v] for v in values)
    if not all(isinstance(s, str) and s for s in out) or out[0] == out[1]:
        raise OutcomeError(f"labels must be two distinct non-empty strings, got {out!r}")
    return out


def _subset(bundle: RoiSetBundle, ids: list[str], meta_outcome: dict) -> RoiSetBundle:
    """``bundle`` restricted to ``ids`` (bundle order); values untouched; the split in ``meta["outcome"]``."""
    return subset_bundle(bundle, ids, record_key="outcome", record=meta_outcome)


def _fmt(v: float) -> str:
    """``0.0`` → ``"0"``; non-integral values keep their decimals."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def _json_number(v: float):
    return int(v) if float(v).is_integer() else float(v)

