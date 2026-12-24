"""Importing a v1 package leaves the process environment as it found it.

An environment variable set on import changes the behaviour of every library
in the process, the caller's included, and nothing at the call site says so.
Each package is imported in a fresh interpreter, every one of its modules
with it, so one package's import cannot hide another's.
"""

import json
import subprocess
import sys

import pytest

from tests.architecture import v1_surface

V1_PACKAGES = [root.name for root in v1_surface.package_roots()]

#: Imports the package and every module under it, then prints the
#: environment before and after, the modules imported and the optional
#: dependencies that were missing. A missing module outside the v1 packages
#: is an optional extra not installed here; any other failure propagates.
PROBE = """
import importlib, json, os, pkgutil, sys
v1_packages = set(json.loads(sys.argv[2]))
before = dict(os.environ)
package = importlib.import_module(sys.argv[1])
imported, missing = [package.__name__], []
for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
    try:
        importlib.import_module(module.name)
    except ModuleNotFoundError as error:
        if error.name is None or error.name.split(".")[0] in v1_packages:
            raise
        missing.append(error.name)
    else:
        imported.append(module.name)
print(json.dumps([before, dict(os.environ), imported, missing]))
"""


@pytest.mark.parametrize("package", V1_PACKAGES)
def test_importing_a_v1_package_changes_no_environment_variable(package):
    result = subprocess.run(
        [sys.executable, "-c", PROBE, package, json.dumps(V1_PACKAGES)],
        capture_output=True,
        text=True,
        check=True,
    )
    before, after, imported, missing = json.loads(result.stdout.splitlines()[-1])
    changed = sorted(
        name
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    )
    assert len(imported) > 1, f"the probe imported only {imported}"
    assert not changed, (
        f"importing {package} and its {len(imported)} modules changed {changed} "
        f"(optional modules not installed here: {sorted(set(missing))})"
    )
