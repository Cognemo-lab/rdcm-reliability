"""bcx_analyze — reliability-aware group analysis of effective-connectivity matrices.

brainconnx-analyze, the Python half of brainconnx. It reads the Parquet bundle
that brainconnx-estimate (the MATLAB half) exports, through a documented on-disk
contract; see ``docs/bundle_format.md`` (the input) and ``docs/results_format.md``
(the output).

Structure:
  - ``bcx_analyze.connectivity`` — the connectivity adapter, the particular half:
    bundle loader, ROI grouping, covariate and outcome tables, feature-block
    assembly, every runner (mass-univariate, NBS, classification and tuning, PLSC,
    regression and cross-validated regression, clustering, the FC–EC comparison)
    and the figures (back-projection).
  - ``bcx_analyze.core``        — the generic, feature-type-agnostic harness:
    AnalysisDataset, CV, in-fold transformers, models, confound residualisation,
    reliability, permutation, mass-univariate tests, regression, PLSC, clustering,
    the FC–EC comparison statistics, metrics, provenance and the results format
    (``write_results`` / ``read_results``).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("brainconnx-analyze")   # the installed metadata: pyproject.toml is the one source
except PackageNotFoundError:                       # a source tree imported without being installed
    __version__ = "unknown"
