"""Tests for the generic k-means engine with bootstrap stability (D3)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from bcx_analyze.core.clustering import (
    ClusteringError,
    _order_clusters,
    bootstrap_consensus,
    kmeans_fit,
    kmeans_sweep,
    zscore,
)


def two_blobs(n_per=30, sep=2.0, sd=0.5, seed=0):
    """Two well-separated Gaussian blobs in 3 columns, HIGH blob first.

    Returns ``(X, planted)`` with ``planted`` = 0 for the low-mean blob, 1 for the
    high one — so a correct low → high relabelling must reorder k-means' ids.
    """
    rng = np.random.default_rng(seed)
    hi = rng.normal(+sep, sd, (n_per, 3))
    lo = rng.normal(-sep, sd, (n_per, 3))
    X = np.vstack([hi, lo])
    planted = np.r_[np.ones(n_per, int), np.zeros(n_per, int)]
    return X, planted


def one_blob(n=60, seed=10):
    return np.random.default_rng(seed).normal(0.0, 1.0, (n, 3))


def test_zscore_ddof1_and_errors():
    X, _ = two_blobs()
    Z = zscore(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0, ddof=1), 1)
    with pytest.raises(ClusteringError, match="constant"):
        zscore(np.c_[X[:, :2], np.ones(len(X))])
    Xn = X.copy()
    Xn[3, 1] = np.nan
    with pytest.raises(ClusteringError, match="non-finite"):
        zscore(Xn)


def test_two_blobs_recovered_and_low_cluster_is_zero():
    X, planted = two_blobs()
    fit = kmeans_fit(zscore(X), 2, seed=0)
    assert adjusted_rand_score(planted, fit.labels) == 1.0
    np.testing.assert_array_equal(fit.labels, planted)          # cluster 0 = the low blob
    assert fit.sizes == [30, 30]
    assert fit.silhouette > 0.7
    assert fit.silhouette_samples.shape == (60,)
    assert fit.centers[0].sum() < fit.centers[1].sum()
    assert fit.inertia > 0


def test_order_clusters_three_way():
    centers = np.array([[5.0, 5.0], [-3.0, -3.0], [0.0, 1.0]])   # sums 10, -6, 1
    labels = np.array([0, 1, 2, 2, 0, 1])
    new, c = _order_clusters(labels, centers)
    np.testing.assert_array_equal(new, [2, 0, 1, 1, 2, 0])
    np.testing.assert_array_equal(c, centers[[1, 2, 0]])


def test_sweep_prefers_two_on_two_blobs():
    X, _ = two_blobs()
    sw = kmeans_sweep(zscore(X), [4, 2, 3], seed=0)
    assert list(sw.columns) == ["k", "silhouette", "inertia"]
    assert sw["k"].tolist() == [2, 3, 4]
    sil = sw.set_index("k")["silhouette"]
    assert sil[2] > sil[3] and sil[2] > sil[4]
    assert sw["inertia"].is_monotonic_decreasing


def test_bootstrap_stable_on_two_blobs():
    X, planted = two_blobs()
    c = bootstrap_consensus(zscore(X), 2, n_boot=40, seed=1)
    assert c.n_boot == 40 and c.n_boot_used == 40
    assert c.ari.shape == (40,)
    assert c.ari_mean > 0.99
    assert c.consensus_mean > 0.99
    np.testing.assert_array_equal(c.reference, planted)
    assert c.consensus.shape == (60, 60)
    np.testing.assert_allclose(c.consensus, c.consensus.T, equal_nan=True)
    finite = c.consensus[np.isfinite(c.consensus)]
    assert ((finite >= 0) & (finite <= 1)).all()
    np.testing.assert_allclose(np.diag(c.consensus), 1.0)
    # between-blob pairs are never put together
    assert np.nanmax(c.consensus[np.ix_(planted == 0, planted == 1)]) == 0.0


def test_single_blob_diagnostics_flag_no_structure():
    Z = zscore(one_blob())
    fit = kmeans_fit(Z, 2, seed=0)
    assert fit.silhouette < 0.4                                  # vs > 0.7 for real blobs
    c = bootstrap_consensus(Z, 2, n_boot=40, seed=0)
    assert c.ari_mean < 0.8                                      # refits disagree
    assert c.ari_sd > 0.15                                       # ... and unstably so
    assert c.consensus_mean < 0.9


def test_deterministic_given_seed():
    X, _ = two_blobs(sep=0.8, sd=1.0, seed=4)                    # overlapping: seed matters
    Z = zscore(X)
    a = bootstrap_consensus(Z, 2, n_boot=15, seed=7)
    b = bootstrap_consensus(Z, 2, n_boot=15, seed=7)
    np.testing.assert_array_equal(a.ari, b.ari)
    np.testing.assert_array_equal(a.consensus, b.consensus)
    f1, f2 = kmeans_fit(Z, 3, seed=5), kmeans_fit(Z, 3, seed=5)
    np.testing.assert_array_equal(f1.labels, f2.labels)


def test_input_errors():
    X, _ = two_blobs()
    Z = zscore(X)
    with pytest.raises(ClusteringError, match="integer >= 2"):
        kmeans_fit(Z, 1)
    with pytest.raises(ClusteringError, match="integer >= 2"):
        kmeans_sweep(Z, [2, 1])
    with pytest.raises(ClusteringError, match="needs more than 4 samples"):
        kmeans_fit(Z[:4], 4)
    with pytest.raises(ClusteringError, match="n_boot"):
        bootstrap_consensus(Z, 2, n_boot=0)
    with pytest.raises(ClusteringError, match="reference labels"):
        bootstrap_consensus(Z, 2, n_boot=2, reference=np.zeros(5))
