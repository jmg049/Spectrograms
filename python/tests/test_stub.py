"""Checks that the type stub and ``__all__`` match the built extension module.

The stub ``spectrograms/__init__.pyi`` is written by hand. ``mypy.stubtest``
imports the installed package and compares every class, method, signature and
attribute against the stub. Names it cannot check are listed, with reasons, in
``stubtest_allowlist.txt``.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import spectrograms as sg
import spectrograms._spectrograms as ext

ALLOWLIST = Path(__file__).with_name("stubtest_allowlist.txt")


def test_all_lists_every_public_name():
    public = {name for name in dir(ext) if not name.startswith("_")}
    assert sorted(public - set(sg.__all__)) == []
    assert sorted(set(sg.__all__) - set(dir(sg))) == []
    assert len(sg.__all__) == len(set(sg.__all__)), "duplicate names in __all__"


def test_stub_matches_runtime(tmp_path):
    pytest.importorskip("mypy")
    config = tmp_path / "mypy.ini"
    # torch and jax are optional; their absence is not a stub error.
    config.write_text("[mypy]\nignore_missing_imports = True\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy.stubtest",
            "spectrograms",
            "--mypy-config-file",
            str(config),
            "--allowlist",
            str(ALLOWLIST),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
