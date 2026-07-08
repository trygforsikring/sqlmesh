import os
import subprocess
import sys
import textwrap


def test_global_snapshot_ttl_sets_snapshot_from_node_default() -> None:
    code = textwrap.dedent(
        """
        from sqlmesh.core import constants as c
        from sqlmesh.core.snapshot import Snapshot

        assert c.DEFAULT_SNAPSHOT_TTL == "in 3 hours"
        assert Snapshot.from_node.__kwdefaults__["ttl"] == "in 3 hours"
        """
    )

    env = {
        **os.environ,
        "SQLMESH_GLOBAL__SNAPSHOT_TTL": "in 3 hours",
    }

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr


def test_global_environment_ttl_sets_config_default() -> None:
    code = textwrap.dedent(
        """
        from sqlmesh.core import constants as c
        from sqlmesh.core.config import Config

        assert c.DEFAULT_ENVIRONMENT_TTL == "in 2 days"
        assert Config().environment_ttl == "in 2 days"
        """
    )

    env = {
        **os.environ,
        "SQLMESH_GLOBAL__ENVIRONMENT_TTL": "in 2 days",
    }

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
