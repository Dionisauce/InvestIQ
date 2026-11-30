"""Importing any investiq module must not touch the network or write files.

Each module is imported in a fresh interpreter: inside the pytest process most modules would already be in
sys.modules and the import would run no code.
"""

import importlib.util
import os
import pkgutil
import subprocess
import sys

import pytest

import investiq

_CHILD = """
import importlib, socket, sys

def _blocked(*args, **kwargs):
    raise RuntimeError("network access at import time")

socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.getaddrinfo = _blocked
importlib.import_module(sys.argv[1])
"""


def _module_names():
    names = ["investiq"]
    names += [m.name for m in pkgutil.walk_packages(investiq.__path__, prefix="investiq.")]
    return sorted(names)


@pytest.mark.parametrize("module", _module_names())
def test_import_is_side_effect_free(module, tmp_path):
    if module == "investiq.research.lstm" and importlib.util.find_spec("tensorflow") is None:
        pytest.skip("tensorflow not installed (research extra)")

    result = subprocess.run(
        [sys.executable, "-c", _CHILD, module],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert list(tmp_path.iterdir()) == []
