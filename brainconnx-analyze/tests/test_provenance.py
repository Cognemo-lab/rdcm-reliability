"""Tests for core.provenance: which code produced a result — temporary git repos, no data."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import pytest

import bcx_analyze
from bcx_analyze.core import provenance
from bcx_analyze.core.provenance import code_provenance

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git binary")

SHA = re.compile(r"[0-9a-f]{40}")
NO_GIT = {"package": "brainconnx-analyze", "version": bcx_analyze.__version__, "commit": None, "dirty": None,
          "source": "no-git"}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.fixture(autouse=True)
def _isolated_git(tmp_path, monkeypatch):
    """No git lookup escapes tmp_path (a temp folder inside a checkout must not find it); no user config."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global-gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def repo(tmp_path) -> Path:
    """A committed checkout shaped like this one: package code, examples, a doc and a test."""
    root = tmp_path / "repo"
    for rel, text in {"brainconnx-analyze/src/bcx_analyze/mod.py": "x = 1\n", "examples/script.py": "y = 2\n",
                      "notes.md": "# doc\n", "brainconnx-analyze/tests/test_mod.py": "z = 3\n"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _git(tmp_path, "init", "-q", str(root))
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-q", "-m", "init")
    return root


def test_clean_checkout(repo):
    got = code_provenance(repo)
    assert got == {"package": "brainconnx-analyze", "version": bcx_analyze.__version__,
                   "commit": _git(repo, "rev-parse", "HEAD"), "dirty": False, "source": "git"}
    assert SHA.fullmatch(got["commit"])                          # the full sha, not the short one


def test_any_folder_inside_the_checkout(repo):
    assert code_provenance(repo / "brainconnx-analyze" / "src")["commit"] == _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("rel", ["brainconnx-analyze/src/bcx_analyze/mod.py", "examples/script.py"])
def test_edit_under_the_code_paths_is_dirty(repo, rel):
    (repo / rel).write_text("changed = True\n")
    assert code_provenance(repo)["dirty"] is True


def test_staged_and_deleted_code_is_dirty(repo):
    (repo / "examples" / "script.py").unlink()
    assert code_provenance(repo)["dirty"] is True
    _git(repo, "add", "-A")
    assert code_provenance(repo)["dirty"] is True


@pytest.mark.parametrize("rel", ["notes.md", "brainconnx-analyze/tests/test_mod.py"])
def test_edit_outside_the_code_paths_is_clean(repo, rel):
    (repo / rel).write_text("edited\n")
    (repo / "notes_new.md").write_text("untracked doc\n")
    assert code_provenance(repo)["dirty"] is False


@pytest.mark.parametrize("rel", ["brainconnx-analyze/src/bcx_analyze/new.py", "examples/new_script.py"])
def test_untracked_file_under_the_code_paths_is_dirty(repo, rel):
    (repo / rel).write_text("new\n")
    assert code_provenance(repo)["dirty"] is True


def test_ignored_file_under_the_code_paths_is_clean(repo):
    (repo / ".gitignore").write_text("__pycache__/\n")             # itself outside the code paths
    cache = repo / "brainconnx-analyze" / "src" / "bcx_analyze" / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-312.pyc").write_bytes(b"\0")
    assert code_provenance(repo)["dirty"] is False


def test_untracked_shown_even_if_config_hides_it(repo):
    _git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "examples" / "new_script.py").write_text("new\n")
    assert code_provenance(repo)["dirty"] is True


def test_plain_folder_is_no_git(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert code_provenance(plain) == NO_GIT


def test_missing_folder_is_no_git(tmp_path):
    assert code_provenance(tmp_path / "does-not-exist") == NO_GIT


def test_repo_without_commits_is_no_git(tmp_path):
    _git(tmp_path, "init", "-q", str(tmp_path / "empty"))
    assert code_provenance(tmp_path / "empty") == NO_GIT


def test_no_git_binary_is_no_git(repo, monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    assert code_provenance(repo) == NO_GIT
    assert capsys.readouterr() == ("", "")                        # never prints


def test_git_error_is_no_git(repo, monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired("git", 10)

    monkeypatch.setattr(provenance.subprocess, "run", boom)
    assert code_provenance(repo) == NO_GIT


def test_default_is_the_package_own_checkout(monkeypatch, tmp_path):
    """No ``path``: the repo is found from the package's location, not the current directory."""
    monkeypatch.chdir(tmp_path)                                    # cwd outside any checkout
    monkeypatch.delenv("GIT_CEILING_DIRECTORIES")
    pkg = Path(bcx_analyze.__file__).resolve().parent
    top = pkg.parents[2]
    if not (top / ".git").exists():
        pytest.skip("the package is not running from a git checkout")
    got = code_provenance()
    assert got["source"] == "git" and got["commit"] == _git(top, "rev-parse", "HEAD")
    assert isinstance(got["dirty"], bool)


def test_this_repo_checkout_reports_git(monkeypatch, tmp_path):
    """The layout constants match THIS repository: a stale ``_PKG_IN_REPO`` would silently say "no-git"."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GIT_CEILING_DIRECTORIES")
    top = Path(bcx_analyze.__file__).resolve().parents[3]
    if not (top / ".git").exists():
        pytest.skip("the package is not running from a git checkout")
    assert (top / provenance._PKG_IN_REPO).resolve() == provenance._PKG_DIR
    assert (top / provenance.CODE_PATHS[0]).is_dir()             # the package; ``examples`` is not in a release
    got = code_provenance()
    assert got["package"] == "brainconnx-analyze" and got["source"] == "git"
    assert SHA.fullmatch(got["commit"])


def test_installed_copy_inside_another_repo_is_no_git(repo, monkeypatch):
    """A copy installed into another project's environment must not record that project's commit."""
    site = repo / ".venv" / "lib" / "site-packages" / "bcx_analyze"
    site.mkdir(parents=True)
    monkeypatch.setattr(provenance, "_PKG_DIR", site.resolve())
    assert code_provenance() == NO_GIT
    monkeypatch.setattr(provenance, "_PKG_DIR", (repo / "brainconnx-analyze" / "src" / "bcx_analyze").resolve())
    assert code_provenance()["source"] == "git"                    # the same repo, package in its own place


def test_version_has_one_source():
    """``__version__`` is the installed metadata, which must match pyproject.toml (no stale install)."""
    pyproject = Path(bcx_analyze.__file__).resolve().parents[2] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("not running from the source tree")
    declared = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert bcx_analyze.__version__ == version("brainconnx-analyze") == declared
    assert code_provenance(Path("/"))["version"] == declared


# --- an installed copy reads the installer's PEP 610 record (direct_url.json) -----------------

PLANTED = "a" * 40
GIT_RECORD = {"url": "https://example.invalid/conn.git", "subdirectory": "brainconnx-analyze",
              "vcs_info": {"vcs": "git", "commit_id": PLANTED, "requested_revision": PLANTED[:7]}}


class _Dist:
    """A stand-in installed distribution: its ``direct_url.json`` text and where its files live."""

    def __init__(self, text: str | None, site: Path):
        self.text, self.site = text, site

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return self.text

    def locate_file(self, rel: str) -> Path:
        return self.site / rel


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """The running copy sits in a plain site-packages (no checkout); ``installed(text)`` sets its record."""
    site = tmp_path / "venv" / "site-packages"
    (site / "bcx_analyze").mkdir(parents=True)
    monkeypatch.setattr(provenance, "_PKG_DIR", (site / "bcx_analyze").resolve())

    def plant(record, site_of_record: Path = site):
        text = record if record is None or isinstance(record, str) else json.dumps(record)
        monkeypatch.setattr(provenance, "distribution", lambda name: _Dist(text, site_of_record))
    return plant


def test_git_install_record_gives_the_commit(installed):
    installed(GIT_RECORD)
    assert code_provenance() == {**NO_GIT, "commit": PLANTED, "dirty": False, "source": "install"}


@pytest.mark.parametrize("dir_info", [{}, {"editable": True}, {"editable": False}])
def test_dir_info_record_is_no_git(installed, dir_info, tmp_path):
    """A path or editable install records only a folder: no commit, and the folder is never asked."""
    folder = tmp_path / "repo"                                     # even a real checkout there is ignored
    _git(tmp_path, "init", "-q", str(folder))
    installed({"url": folder.as_uri(), "dir_info": dir_info})
    assert code_provenance() == NO_GIT


@pytest.mark.parametrize("record", [
    None,                                                          # no direct_url.json (index / wheel install)
    "", "{not json", "[]", '"text"', "null",                       # malformed
    {"url": "x", "vcs_info": []},
    {"url": "x", "vcs_info": {"vcs": "git"}},                      # no commit_id
    {"url": "x", "vcs_info": {"vcs": "git", "commit_id": None}},
    {"url": "x", "vcs_info": {"vcs": "git", "commit_id": "abc1234"}},   # not a full sha
    {"url": "x", "vcs_info": {"vcs": "git", "commit_id": "A" * 40}},
    {"url": "x", "vcs_info": {"vcs": "hg", "commit_id": PLANTED}},      # another VCS
])
def test_missing_or_malformed_record_is_no_git(installed, record, capsys):
    installed(record)
    assert code_provenance() == NO_GIT
    assert capsys.readouterr() == ("", "")                        # never prints


def test_no_distribution_is_no_git(installed, monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(provenance, "distribution", missing)
    assert code_provenance() == NO_GIT


def test_unreadable_record_is_no_git(installed, monkeypatch, tmp_path):
    class Unreadable(_Dist):
        def read_text(self, name):
            raise PermissionError(name)

    monkeypatch.setattr(provenance, "distribution", lambda name: Unreadable(None, tmp_path / "venv" / "site-packages"))
    assert code_provenance() == NO_GIT


def test_record_of_another_copy_is_ignored(installed, tmp_path):
    """The record counts only when the distribution's files are the running copy."""
    installed(GIT_RECORD, site_of_record=tmp_path / "other-venv" / "site-packages")
    assert code_provenance() == NO_GIT


def test_checkout_wins_over_the_record(repo, monkeypatch):
    monkeypatch.setattr(provenance, "_PKG_DIR", (repo / "brainconnx-analyze" / "src" / "bcx_analyze").resolve())
    monkeypatch.setattr(provenance, "distribution", lambda name: _Dist(json.dumps(GIT_RECORD), repo / "x"))
    got = code_provenance()
    assert got["source"] == "git" and got["commit"] == _git(repo, "rev-parse", "HEAD")


def test_path_given_never_reads_the_record(installed, tmp_path):
    installed(GIT_RECORD)
    plain = tmp_path / "plain"
    plain.mkdir()
    assert code_provenance(plain) == NO_GIT


def test_git_install_inside_another_repo_reads_the_record(repo, monkeypatch):
    """A prod project's .venv inside its own repo: not that repo's commit, but the installed one."""
    site = repo / ".venv" / "lib" / "site-packages"
    (site / "bcx_analyze").mkdir(parents=True)
    monkeypatch.setattr(provenance, "_PKG_DIR", (site / "bcx_analyze").resolve())
    monkeypatch.setattr(provenance, "distribution", lambda name: _Dist(json.dumps(GIT_RECORD), site))
    assert code_provenance() == {**NO_GIT, "commit": PLANTED, "dirty": False, "source": "install"}


def test_this_environment_editable_install_gives_no_record_commit():
    """The dev environment installs the package editable (``dir_info``): its record never gives a commit."""
    try:
        record = json.loads(distribution("brainconnx-analyze").read_text("direct_url.json") or "null")
    except PackageNotFoundError:
        pytest.skip("brainconnx-analyze is not installed")
    if not (isinstance(record, dict) and record.get("dir_info", {}).get("editable")):
        pytest.skip("not an editable install")
    assert provenance._installed_commit() is None
