# SPDX-License-Identifier: Apache-2.0
"""Public command-line contract for the Graid GDS backend."""

# Standard
import re
import subprocess
import sys

# First Party
from tests.import_utils import lmcache_subprocess_env


def test_server_help_lists_graid_backend() -> None:
    """Expose Graid as an explicit backend choice without requiring a driver."""
    result = subprocess.run(
        [sys.executable, "-m", "lmcache.cli.main", "server", "--help"],
        env=lmcache_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    choices = re.findall(r"--gds-l1-backend\s+\{([^}]+)\}", result.stdout)
    assert choices, result.stdout
    assert any("graid" in choice.split(",") for choice in choices)
