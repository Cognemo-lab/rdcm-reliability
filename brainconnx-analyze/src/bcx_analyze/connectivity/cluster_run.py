"""Subject clustering on subject-table variables — the runner (D3).

Turns continuous subject-table columns into a K-group label. A typical use:
k-means, K = 2, on three clinical domain scores → a 0/1 ``cluster``
column that :func:`~bcx_analyze.connectivity.outcome.split_by_outcome` (D31)
feeds to the whole 2-group battery. Engine: :mod:`bcx_analyze.core.clustering`.

Steps:

1. read the single-cohort table (CSV path or DataFrame, interface ① §1.8: a
   ``subject_id`` column, unique non-missing ids, no ``condition`` column);
2. optionally (``restrict_to=``) keep only the table rows whose id is in a
   given sample — a bundle's subjects (the scanned ones) or an id list; ids
   match as everywhere else (:func:`~bcx_analyze.connectivity.covariates.match_subject_ids`).
   Default: every table row is a candidate (``sample`` in the manifest says which);
3. **listwise drop on the inputs only** (Option B, D31), over the candidates: a
   subject missing any input is dropped and listed under each input it misses
   (``dropped`` in the manifest); every other column is ignored;
4. z-score the inputs on the retained rows (``ddof=1``) and fit k-means at ``k``
   (refused when the retained rows hold no more distinct points than the largest
   K, R130); cluster ids are ordered low → high (cluster 0 = lowest summed
   centre). That reads as "low severity" only when every input points the same
   way (all severity scores); with a reversed input name the clusters from
   ``cluster_means`` (R129);
5. sweep every K in ``k_range ∪ {k}``: mean silhouette, inertia, and the
   bootstrap stability (ARI mean ± sd vs the full-sample partition, mean
   within-cluster consensus) — D3's required stability report;
6. write interface ③ (``analysis = "clustering"``, §3.9): ``assignments``,
   ``sweep``, and the chosen K's ``consensus`` matrix; the manifest carries the
   cluster sizes and the per-cluster means in **original units** (how the
   clusters get their names) and ``barred`` = the inputs + ``extra_barred``;
7. optionally (``write_table=<path>``) write the whole input table unchanged
   plus a ``cluster`` column (blank for dropped subjects and for rows outside
   the sample) and the D3 sidecar ``<path>.clustering.json``.
   ``split_by_outcome`` and the covariate loader read that sidecar whenever
   they are given the written table as a path, so the inputs can be neither
   the outcome nor a confound downstream (hard error). ``extra_barred`` bars
   more columns the same way — composites or derivatives of the inputs (e.g. a
   total score that contains the three domains).

Framed as **exploratory** (D3): the manifest says so. The label is only as good
as the stability report beside it.

**Which sample (D3).** Two designs are legitimate. *Imaging only*
(``restrict_to=<bundle>``) clusters just the scanned subjects — exactly the
subjects the connectivity analysis compares. *All subjects* (``restrict_to=None``) defines the phenotype on the
whole clinical sample complete on the inputs — more subjects, more stable
boundaries, independent of who was scanned — and the scanned subjects inherit
its labels. Z-scoring uses the chosen sample only, so the two can differ.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity._common import default_run_id
from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.connectivity.covariates import (
    SUBJECT_COL,
    CovariateError,
    _preview,
    clustering_sidecar_path,
    match_subject_ids,
)
from bcx_analyze.connectivity.outcome import check_single_cohort_keys, read_subject_table
from bcx_analyze.core.clustering import (
    SWEEP_COLUMNS,
    ClusteringError,
    bootstrap_consensus,
    kmeans_fit,
    kmeans_sweep,
    zscore,
)
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.results import (
    CLUSTERING_ANALYSIS,
    CLUSTERING_KEY,
    ClusteringResults,
    Results,
    read_results,
    write_results,
)

CLUSTER_COL = "cluster"
METHOD = "kmeans"
STANDARDIZATION = "zscore (ddof=1) over the retained subjects"
CLUSTER_ORDER = (
    "cluster ids ascend with the cluster centre summed over the z-scored inputs: "
    "cluster 0 = lowest. That means 'low' (e.g. low disability) only when every input "
    "points the same way; with a reversed input (high = better) the order carries no "
    "severity meaning: name the clusters from cluster_means"
)
EXPLORATORY_NOTE = (
    "exploratory (D3): the label is data-derived; read it with the sweep and the "
    "bootstrap stability (ari_mean/ari_sd, consensus_mean). Its inputs are barred as "
    "outcome or confound downstream."
)


def run_clustering(
    table,
    inputs,
    *,
    k: int,
    k_range=(2, 3, 4),
    n_boot: int = 200,
    seed: int = 0,
    n_init: int = 20,
    results_root: str | Path,
    run_id: str | None = None,
    write_table: str | Path | None = None,
    restrict_to=None,
    extra_barred=(),
) -> Results:
    """Cluster subjects on ``inputs`` with k-means and write interface ③ (§3.9).

    ``table`` is a CSV path or DataFrame (one row per subject); ``inputs`` ≥ 2
    numeric columns. ``k`` is the partition written out; ``k_range`` the Ks the
    sweep compares it against (``k`` is always included). ``n_boot`` bootstraps
    per K. ``write_table`` (optional) is where the table + ``cluster`` column and
    its sidecar go — never the input file itself. ``restrict_to`` (optional) is
    the clustering sample: a :class:`RoiSetBundle` (its subject ids) or an
    iterable of subject ids; only table rows matching one of them are candidates
    for the listwise drop and the fit. ``None`` = every table row.
    ``extra_barred`` (optional) names further table columns to bar beside the
    inputs (D3) — composites or derivatives of them; ``barred`` in the manifest
    and the sidecar = inputs + extra_barred (duplicates dropped, order kept).
    Returns the artifact read back from disk.
    """
    inputs = list(inputs)
    run_id = run_id or default_run_id("cluster")
    df, table_name = read_subject_table(table, ClusteringError)
    check_single_cohort_keys(df, ClusteringError)
    _check_inputs(df, inputs)
    barred = _barred(df, inputs, extra_barred)
    ks = _check_ks(k, k_range)
    if write_table is not None:
        _check_write_target(table, write_table)

    candidate, sample = _sample(df, restrict_to)

    ids = _id_strings(df[SUBJECT_COL])
    X_all = df[inputs].to_numpy(dtype=float)
    finite = np.isfinite(X_all)
    keep = candidate & finite.all(axis=1)
    dropped = {c: [ids[i] for i in np.where(candidate & ~finite[:, j])[0]]
               for j, c in enumerate(inputs) if (candidate & ~finite[:, j]).any()}
    n_retained = int(keep.sum())
    if n_retained <= max(ks):
        where = "" if restrict_to is None else f" (of {sample['n_candidates']} in the sample)"
        raise ClusteringError(
            f"{n_retained} subject(s){where} complete on {inputs} after the listwise drop; "
            f"the largest K ({max(ks)}) needs more than {max(ks)}"
        )
    kept_ids = [sid for sid, ok in zip(ids, keep) if ok]
    X = X_all[keep]
    n_distinct = int(np.unique(X, axis=0).shape[0])
    if n_distinct <= max(ks):                                             # R130
        raise ClusteringError(
            f"{n_retained} subject(s) complete on {inputs} hold only {n_distinct} distinct row(s); "
            f"the largest K ({max(ks)}) needs more than {max(ks)} distinct points (k-means would leave "
            "a cluster empty)"
        )
    Z = zscore(X)

    fit = kmeans_fit(Z, k, seed=seed, n_init=n_init)
    sweep = kmeans_sweep(Z, ks, seed=seed, n_init=n_init)
    stability = {kk: bootstrap_consensus(Z, kk, n_boot=n_boot, seed=seed, n_init=n_init)
                 for kk in ks}
    sweep["ari_mean"] = [stability[kk].ari_mean for kk in ks]
    sweep["ari_sd"] = [stability[kk].ari_sd for kk in ks]
    sweep["consensus_mean"] = [stability[kk].consensus_mean for kk in ks]
    sweep = sweep[list(SWEEP_COLUMNS)]
    chosen = stability[k]

    assignments = pd.DataFrame({
        SUBJECT_COL: kept_ids,
        CLUSTER_COL: fit.labels.astype(int),
        "silhouette_sample": fit.silhouette_samples,
    })
    consensus = pd.DataFrame(chosen.consensus, index=pd.Index(kept_ids, name=SUBJECT_COL),
                             columns=kept_ids)
    sizes = {str(c): int(n) for c, n in enumerate(fit.sizes)}
    means = {str(c): {col: float(v) for col, v in zip(inputs, X[fit.labels == c].mean(axis=0))}
             for c in range(k)}

    written = None
    if write_table is not None:
        written = _write_clustered_table(
            df, keep, fit.labels, write_table,
            sidecar={"run_id": run_id, "inputs": inputs, "k": k, "barred": barred,
                     "cluster_column": CLUSTER_COL, "cluster_sizes": sizes,
                     "source_table": table_name, "sample": sample,
                     "created": datetime.now(timezone.utc).isoformat(), "code": code_provenance()},
        )

    manifest = {
        "analysis": CLUSTERING_ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "method": METHOD,
        "inputs": inputs,
        "k": k,
        "k_range": [int(kk) for kk in k_range],
        "n_boot": int(n_boot),
        "n_boot_used": chosen.n_boot_used,
        "seed": seed,
        "n_init": n_init,
        "standardization": STANDARDIZATION,
        "cluster_order": CLUSTER_ORDER,
        "table": table_name,
        "n_table_rows": int(len(df)),
        "sample": sample,
        "n_retained": n_retained,
        "dropped": dropped,
        "cluster_sizes": sizes,
        "cluster_means": means,
        "centers_z": {str(c): {col: float(v) for col, v in zip(inputs, fit.centers[c])}
                      for c in range(k)},
        "silhouette": fit.silhouette,
        "inertia": fit.inertia,
        "ari_mean": chosen.ari_mean,
        "ari_sd": chosen.ari_sd,
        "consensus_mean": chosen.consensus_mean,
        "barred": barred,
        "written_table": written,
        "note": EXPLORATORY_NOTE,
    }
    write_results(results_root, run_id, manifest,            # NaN / inf → null in write_results (R142)
                  {CLUSTERING_KEY: ClusteringResults(assignments, sweep, consensus)})
    return read_results(Path(results_root) / run_id)


# --- internals -----------------------------------------------------------------

def _check_inputs(df: pd.DataFrame, inputs: list[str]) -> None:
    if len(inputs) < 2:
        raise ClusteringError(f"clustering needs at least 2 input columns, got {inputs}")
    if len(set(inputs)) != len(inputs):
        raise ClusteringError(f"inputs contain duplicates: {_preview(inputs)}")
    if SUBJECT_COL in inputs:
        raise ClusteringError(f"{SUBJECT_COL!r} is the key column, not a variable")
    missing = [c for c in inputs if c not in df.columns]
    if missing:
        raise ClusteringError(
            f"input column(s) missing from the subject table: {_preview(missing)} "
            f"(table columns: {list(df.columns)})"
        )
    non_numeric = [c for c in inputs if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ClusteringError(
            f"non-numeric input column(s): {_preview(non_numeric)}; encode missing as NaN "
            "(blank) upstream"
        )
    if CLUSTER_COL in df.columns:
        raise ClusteringError(
            f"the subject table already has a {CLUSTER_COL!r} column; cluster the table "
            "without it (a written table is never overwritten in place)"
        )
    if df[SUBJECT_COL].isna().any():
        raise ClusteringError(f"{int(df[SUBJECT_COL].isna().sum())} row(s) have no subject_id")
    rep = df[SUBJECT_COL][df[SUBJECT_COL].duplicated(keep=False)]
    if len(rep):
        raise ClusteringError(
            f"clustering needs one row per subject; subject id(s) repeat: "
            f"{_preview(sorted(set(_id_strings(rep))))}"
        )


def _barred(df: pd.DataFrame, inputs: list[str], extra_barred) -> list[str]:
    """``inputs`` + ``extra_barred`` (dedup, order kept); every extra must be a table column."""
    if isinstance(extra_barred, (str, bytes)):
        raise ClusteringError(
            f"extra_barred must be a list/tuple of column names, got the string "
            f"{extra_barred!r} (write ({extra_barred!r},))"
        )
    extra = list(extra_barred)
    missing = [c for c in extra if c not in df.columns]
    if missing:
        raise ClusteringError(
            f"extra_barred column(s) missing from the subject table: {_preview(missing)} "
            f"(table columns: {list(df.columns)})"
        )
    return list(dict.fromkeys([*inputs, *extra]))


def _sample(df: pd.DataFrame, restrict_to) -> tuple[np.ndarray, dict]:
    """``(candidate row mask, sample record)`` for ``restrict_to`` (None / bundle / ids)."""
    n = len(df)
    if restrict_to is None:
        return np.ones(n, dtype=bool), {
            "mode": "all", "source": None, "n_restrict_ids": None,
            "n_candidates": n, "restrict_ids_not_in_table": [],
        }
    if isinstance(restrict_to, RoiSetBundle):
        source, raw = f"bundle:{restrict_to.label}", list(restrict_to.subject_ids)
    elif isinstance(restrict_to, (str, bytes)) or not hasattr(restrict_to, "__iter__"):
        raise ClusteringError(
            f"restrict_to must be a RoiSetBundle or an iterable of subject ids, got "
            f"{type(restrict_to).__name__} {restrict_to!r}"
        )
    else:
        source, raw = "ids", list(restrict_to)
    restrict = _id_strings(pd.Series(raw, dtype=object))
    rep = sorted(set(pd.Series(restrict)[lambda x: x.duplicated()]))
    if rep:
        raise ClusteringError(f"restrict_to ids repeat: {_preview(rep)}")
    if not restrict:
        raise ClusteringError("restrict_to is empty; pass None to cluster every table row")
    try:
        matched = match_subject_ids(df[SUBJECT_COL], restrict)
    except CovariateError as err:
        raise ClusteringError(f"restrict_to: {err}") from err
    wanted = set(restrict)
    candidate = np.array([m in wanted for m in matched], dtype=bool)
    if not candidate.any():
        raise ClusteringError(
            f"restrict_to ({source}): none of its {len(restrict)} id(s) match any of the "
            f"{n} table row(s) — table ids e.g. {_preview(_id_strings(df[SUBJECT_COL]), 3)}; "
            f"restrict ids e.g. {_preview(restrict, 3)}"
        )
    found = set(np.asarray(matched, dtype=object)[candidate])
    return candidate, {
        "mode": "restricted", "source": source, "n_restrict_ids": len(restrict),
        "n_candidates": int(candidate.sum()),
        "restrict_ids_not_in_table": [r for r in restrict if r not in found],
    }


def _check_ks(k, k_range) -> list[int]:
    for kk in [k, *k_range]:
        if isinstance(kk, bool) or not isinstance(kk, (int, np.integer)) or kk < 2:
            raise ClusteringError(f"k and every k_range value must be integers >= 2, got {kk!r}")
    return sorted({int(k), *(int(kk) for kk in k_range)})


def _check_write_target(table, write_table) -> None:
    target = Path(write_table)
    if not isinstance(table, pd.DataFrame) and target.resolve() == Path(table).resolve():
        raise ClusteringError(
            f"write_table is the input table itself ({target}); write the clustered "
            "table to a new file so the original stays untouched"
        )
    if not target.parent.is_dir():
        raise ClusteringError(f"write_table folder does not exist: {target.parent}")


def _write_clustered_table(df, keep, labels, path, *, sidecar: dict) -> dict:
    """The input table unchanged + a nullable-int ``cluster`` column, and its D3 sidecar."""
    path = Path(path)
    col = pd.array([pd.NA] * len(df), dtype="Int64")
    col[np.where(keep)[0]] = labels.astype(int)
    out = df.copy()
    out[CLUSTER_COL] = col
    out.to_csv(path, index=False)
    side = clustering_sidecar_path(path)
    side.write_text(json.dumps(sidecar, indent=2))
    return {"table": str(path), "sidecar": str(side)}


def _id_strings(col: pd.Series) -> list[str]:
    """Subject ids as strings; integral floats print as integers (``9100001.0`` → ``"9100001"``)."""
    out = []
    for v in col:
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            out.append(str(int(v)))
        else:
            out.append(str(v))
    return out
