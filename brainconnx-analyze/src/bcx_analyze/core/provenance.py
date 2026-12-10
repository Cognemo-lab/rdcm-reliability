"""Code provenance — which code produced a result (D34).

Results are published before the tool is released, so every result the package
writes names the exact code that made it: :func:`code_provenance` returns the
package version, the git commit and whether the code tree had uncommitted
changes. :func:`~bcx_analyze.core.results.write_results` stamps it into every
interface-③ manifest under the key ``"code"``; the clustering sidecar and the
FC–EC comparison ``summary.json`` carry the same key.

```
{"package": "brainconnx-analyze", "version": "0.1.0",
 "commit": "<40-char sha>" | None, "dirty": True | False | None,
 "source": "git" | "install" | "no-git"}
```

**Which checkout.** The repository is found from the package's own location
(``Path(__file__)``), never the current directory: a developer runs from
``brainconnx-analyze/``, other projects run from elsewhere. It counts only when the
package really lives in it (``<top>/brainconnx-analyze/src/bcx_analyze``) — a copy
installed into another project's environment inside that project's own git
repository must not record that repository's commit. ``path`` overrides the
start folder (tests); then any checkout holding ``path`` counts, and the
installer's record below is never read.

**An installed copy.** With no checkout of its own, the package reads
the record the installer wrote into its distribution (PEP 610
``direct_url.json``, via :mod:`importlib.metadata`). A git install (``pip`` /
``uv`` from a ``git+…@<rev>`` URL, or a uv ``[tool.uv.sources]`` git source)
records the exact commit in ``vcs_info.commit_id``: then ``commit`` is that sha,
``dirty`` is ``False`` (a git install is built from a commit, never from a
working tree) and ``source`` is ``"install"``. A path or editable install
(``dir_info``) records only a folder — no commit, and that folder is never asked,
since its checkout moves on after the install. The record counts only when it
belongs to the running copy (the distribution's ``bcx_analyze/__init__.py`` is
this module's package).

**What counts as dirty.** Uncommitted changes — modified, staged, deleted or
untracked (not git-ignored) files — under the CODE tree only: ``brainconnx-analyze/src``
and ``examples`` (a root folder of analysis scripts, when the checkout has one; a
release has none, which is harmless). Edits to docs, tests or anything else in the
repository never make a result dirty.

**No git.** No checkout (no git binary, not a checkout, any git error) and no
git install record (none, a ``dir_info`` one, or a missing or malformed file) →
``commit`` and ``dirty`` are ``None`` and ``source`` is ``"no-git"``. Never
raises, never prints: "not known" is ``None``, never a guessed value.
"""

from __future__ import annotations

import json
import re
import subprocess
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from bcx_analyze import __version__

PACKAGE = "brainconnx-analyze"
CODE_PATHS: tuple[str, ...] = ("brainconnx-analyze/src", "examples")  # repo-relative; changes here make a run dirty
_PKG_DIR = Path(__file__).resolve().parents[1]                  # .../brainconnx-analyze/src/bcx_analyze
_PKG_IN_REPO = Path("brainconnx-analyze", "src", "bcx_analyze")  # where the package sits in its own checkout
_GIT_TIMEOUT = 10                                               # seconds per git call
_SHA = re.compile(r"[0-9a-f]{40}")                              # a full git commit


def code_provenance(path: Path | None = None) -> dict:
    """``{"package", "version", "commit", "dirty", "source"}`` of the running code (module docstring)."""
    out = {"package": PACKAGE, "version": __version__, "commit": None, "dirty": None, "source": "no-git"}
    checkout = _checkout(Path(path) if path is not None else None)
    if checkout is not None:
        commit, dirty = checkout
        return {**out, "commit": commit, "dirty": dirty, "source": "git"}
    if path is None and (commit := _installed_commit()) is not None:
        return {**out, "commit": commit, "dirty": False, "source": "install"}
    return out


def _checkout(path: Path | None) -> tuple[str, bool] | None:
    """``(commit, dirty)`` of the checkout holding ``path`` (default: the one the package lives in), else None."""
    try:
        start = path if path is not None else _PKG_DIR
        top = Path(_git(start, "rev-parse", "--show-toplevel")).resolve()
        if path is None and (top / _PKG_IN_REPO).resolve() != _PKG_DIR:
            return None                                         # installed copy inside some other repository
        commit = _git(top, "rev-parse", "--verify", "HEAD")
        status = _git(top, "status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return commit, bool(status)


def _installed_commit() -> str | None:
    """The commit PEP 610 ``direct_url.json`` records for a git install of the running copy, else None."""
    try:
        dist = distribution(PACKAGE)
        if Path(dist.locate_file("bcx_analyze/__init__.py")).resolve() != _PKG_DIR / "__init__.py":
            return None                                         # the record is not this copy's
        record = json.loads(dist.read_text("direct_url.json") or "null")
    except (PackageNotFoundError, OSError, ValueError):         # no distribution, unreadable, bad JSON
        return None
    vcs = record.get("vcs_info") if isinstance(record, dict) else None   # dir_info (path / editable): none
    if not isinstance(vcs, dict) or vcs.get("vcs") != "git":
        return None
    commit = vcs.get("commit_id")
    return commit if isinstance(commit, str) and _SHA.fullmatch(commit) else None


def _git(cwd: Path, *args: str) -> str:
    cmd = ["git", "--no-optional-locks", "-C", str(cwd), *args]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=_GIT_TIMEOUT)
    return out.stdout.strip()
