"""k-means clustering of subjects with stability reporting (D3).

Generic: operates on a numeric ``[n, d]`` array (subjects × variables) and knows
nothing about tables, ids or connectivity. The adapter runner
(:mod:`bcx_analyze.connectivity.cluster_run`) supplies z-scored subject-table
columns (e.g. three clinical domain scores) and turns the labels into a
``cluster`` column for :func:`~bcx_analyze.connectivity.outcome.split_by_outcome`.

Four functions:

- :func:`zscore` — column-wise standardisation, ``ddof=1`` (MATLAB ``zscore``).
  ``ddof`` rescales every column by the same factor, ``√((n−1)/n)``. That moves
  neither the k-means partition (labels, sizes, cluster order) nor the silhouette
  nor the bootstrap ARI and consensus; it DOES scale the outputs in z units: the
  ``centers`` (``centers_z``) by that factor and the ``inertia`` by its square.
  ``ddof=1`` is fixed so those read the same as a MATLAB run (R132).
- :func:`kmeans_fit` — one k-means fit (``n_init`` random starts, the lowest
  inertia kept): labels, inertia, per-sample silhouette, centres.
- :func:`kmeans_sweep` — :func:`kmeans_fit` over several K: mean silhouette and
  inertia per K (the evidence for the chosen K, not an assumption of it).
- :func:`bootstrap_consensus` — the stability report D3 requires. Each of
  ``n_boot`` bootstraps draws n subjects **with replacement**, refits k-means on
  the draw, and (a) scores agreement with the full-sample (reference) partition
  by the adjusted Rand index (ARI) over the distinct subjects drawn, and (b)
  counts, for every pair of subjects drawn together, whether the refit put them
  in the same cluster. ``consensus[i, j]`` = together / co-drawn — the fraction
  of bootstraps in which i and j, when both drawn, landed together (NaN if never
  co-drawn; 1 on the diagonal). ``consensus_mean`` is its mean over the
  reference's within-cluster pairs. Real structure: ARI ≈ 1, consensus ≈ 1. An
  arbitrary cut of one blob: ARI unstable, consensus well below 1.

**Deterministic cluster ids.** k-means numbers clusters arbitrarily; every fit
here is relabelled so cluster 0 has the **lowest** centre summed over the input
columns (the sum of the per-column mean z-scores of its members),
cluster 1 the next, and so on (stable sort: an exact tie keeps sklearn's order).
The order means "low" only when every input points the same way (e.g. every
input a severity score, high = worse): cluster 0 is then the low-severity group.
With a reversed input (high = better) the id order carries no severity meaning;
name the clusters from their per-input means (the runner's ``cluster_means``)
(R129). ARI is label-invariant, so the relabelling never affects the stability
numbers.

**Too few distinct points.** :func:`kmeans_fit` refuses input with no more
distinct rows than ``k`` (R130): k-means would leave a cluster empty or give each
distinct point its own cluster, and the silhouette would be meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples

# Pinned columns of the sweep table (results format §3.9). ``kmeans_sweep`` fills the
# first three; the runner adds the bootstrap columns per K.
SWEEP_COLUMNS: tuple[str, ...] = (
    "k", "silhouette", "inertia", "ari_mean", "ari_sd", "consensus_mean",
)

_MAX_SEED = 2**31 - 1


class ClusteringError(ValueError):
    """Clustering cannot run on the given data or settings."""


@dataclass(frozen=True)
class KMeansFit:
    """One k-means fit, relabelled so cluster 0 is the lowest (module docstring)."""

    k: int
    labels: np.ndarray               # [n] int in 0..k-1
    centers: np.ndarray              # [k, d] in the units of the input (z for z-scored input)
    inertia: float                   # sum of squared distances to the own centre
    silhouette_samples: np.ndarray   # [n] per-sample silhouette in [-1, 1]

    @property
    def silhouette(self) -> float:
        """Mean silhouette over samples (the usual single-number summary)."""
        return float(np.mean(self.silhouette_samples))

    @property
    def sizes(self) -> list[int]:
        return np.bincount(self.labels, minlength=self.k).tolist()


@dataclass(frozen=True)
class ConsensusResult:
    """Bootstrap stability of a K-cluster k-means partition."""

    k: int
    n_boot: int                      # requested
    n_boot_used: int                 # draws with more than k distinct points (others skipped)
    reference: np.ndarray            # [n] the full-sample labels the ARIs compare against
    ari: np.ndarray                  # [n_boot_used] ARI per bootstrap vs the reference
    consensus: np.ndarray            # [n, n] co-assignment fraction; NaN = never co-drawn
    consensus_mean: float            # mean consensus over the reference's within-cluster pairs

    @property
    def ari_mean(self) -> float:
        return float(np.mean(self.ari)) if self.ari.size else float("nan")

    @property
    def ari_sd(self) -> float:
        return float(np.std(self.ari, ddof=1)) if self.ari.size > 1 else float("nan")


def zscore(X) -> np.ndarray:
    """Column-wise z-score (``ddof=1``); non-finite values or a constant column are errors."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ClusteringError(f"expected a 2-D [n, d] array, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ClusteringError("zscore: non-finite values; drop incomplete rows first")
    if X.shape[0] < 2:
        raise ClusteringError(f"zscore needs at least 2 rows, got {X.shape[0]}")
    sd = X.std(axis=0, ddof=1)
    flat = np.where(sd == 0)[0].tolist()
    if flat:
        raise ClusteringError(f"zscore: column(s) {flat} are constant — nothing to cluster on")
    return (X - X.mean(axis=0)) / sd


def kmeans_fit(Z, k: int, seed: int = 0, n_init: int = 20) -> KMeansFit:
    """Fit k-means with ``n_init`` starts (``random_state=seed``); relabel low → high."""
    Z = _check_input(Z, k)
    n_distinct = int(np.unique(Z, axis=0).shape[0])
    if n_distinct <= k:
        raise ClusteringError(f"k-means with k={k} needs more than {k} distinct points; the input has "
                              f"{n_distinct} distinct row(s) among {Z.shape[0]} (a cluster would be empty "
                              "or hold a single repeated point)")
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
    labels, centers = _order_clusters(km.labels_, km.cluster_centers_)
    if np.unique(labels).size < 2:
        raise ClusteringError(f"k-means with k={k} produced a single cluster; the data has "
                              "too few distinct points")
    return KMeansFit(
        k=k,
        labels=labels,
        centers=centers,
        inertia=float(km.inertia_),
        silhouette_samples=silhouette_samples(Z, labels),
    )


def kmeans_sweep(Z, ks, seed: int = 0, n_init: int = 20) -> pd.DataFrame:
    """Mean silhouette and inertia per K — columns ``k, silhouette, inertia``, K ascending."""
    ks = _check_ks(ks)
    rows = []
    for k in ks:
        fit = kmeans_fit(Z, k, seed=seed, n_init=n_init)
        rows.append({"k": k, "silhouette": fit.silhouette, "inertia": fit.inertia})
    return pd.DataFrame(rows, columns=["k", "silhouette", "inertia"])


def bootstrap_consensus(
    Z, k: int, n_boot: int = 200, seed: int = 0, n_init: int = 20, reference=None,
) -> ConsensusResult:
    """Bootstrap stability of the K-cluster partition (module docstring).

    ``reference`` defaults to ``kmeans_fit(Z, k, seed, n_init).labels``. Each
    bootstrap's refit uses a ``random_state`` drawn from the same seeded generator
    as the resample, so the whole report is reproducible from ``seed``. A draw with
    ``<= k`` distinct points cannot be clustered and is skipped (``n_boot_used``).
    """
    Z = _check_input(Z, k)
    if int(n_boot) < 1:
        raise ClusteringError(f"n_boot must be >= 1, got {n_boot}")
    n = Z.shape[0]
    if reference is None:
        reference = kmeans_fit(Z, k, seed=seed, n_init=n_init).labels
    reference = np.asarray(reference)
    if reference.shape != (n,):
        raise ClusteringError(f"reference labels must have shape ({n},), got {reference.shape}")

    rng = np.random.default_rng(seed)
    together = np.zeros((n, n))
    drawn = np.zeros((n, n))
    aris: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.choice(n, size=n, replace=True)
        state = int(rng.integers(0, _MAX_SEED))    # drawn every time: skips don't shift the stream
        u = np.unique(idx)
        if np.unique(Z[u], axis=0).shape[0] <= k:
            continue
        km = KMeans(n_clusters=k, n_init=n_init, random_state=state).fit(Z[idx])
        lab = km.predict(Z[u])                     # duplicates of a subject share its label
        aris.append(float(adjusted_rand_score(reference[u], lab)))
        block = np.ix_(u, u)
        together[block] += lab[:, None] == lab[None, :]
        drawn[block] += 1.0

    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = np.where(drawn > 0, together / drawn, np.nan)
    iu, ju = np.triu_indices(n, 1)
    within = consensus[iu, ju][reference[iu] == reference[ju]]
    within = within[np.isfinite(within)]
    return ConsensusResult(
        k=k,
        n_boot=int(n_boot),
        n_boot_used=len(aris),
        reference=reference,
        ari=np.asarray(aris, dtype=float),
        consensus=consensus,
        consensus_mean=float(within.mean()) if within.size else float("nan"),
    )


# --- internals -----------------------------------------------------------------

def _order_clusters(labels: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relabel so cluster ids ascend with the centre's sum over columns (stable)."""
    order = np.argsort(centers.sum(axis=1), kind="stable")   # order[new id] = old id
    remap = np.empty(len(order), dtype=int)
    remap[order] = np.arange(len(order))
    return remap[np.asarray(labels)], centers[order]


def _check_input(Z, k) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2:
        raise ClusteringError(f"expected a 2-D [n, d] array, got shape {Z.shape}")
    if not np.isfinite(Z).all():
        raise ClusteringError("non-finite values in the clustering input")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise ClusteringError(f"k must be an integer >= 2, got {k!r}")
    if Z.shape[0] <= k:
        raise ClusteringError(f"k={k} needs more than {k} samples, got {Z.shape[0]}")
    return Z


def _check_ks(ks) -> list[int]:
    ks = list(ks)
    if not ks:
        raise ClusteringError("no K values to sweep")
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
            raise ClusteringError(f"every K must be an integer >= 2, got {k!r}")
    return sorted({int(k) for k in ks})
