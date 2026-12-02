# SPDX-License-Identifier: Apache-2.0
"""Configuration tests for the GDS L1 tier."""

# Standard
from pathlib import Path
import argparse

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    add_storage_manager_args,
    parse_args_to_config,
)
from lmcache.v1.gpu_connector import gds_backends
from lmcache.v1.multiprocess.config import add_mp_server_args


@pytest.mark.parametrize("backend", ["ugds", "custom_backend"])
def test_cli_passes_backend_name_to_config(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "custom_backend.py").write_text(
        "raise RuntimeError('must stay lazy')\n"
    )
    monkeypatch.setattr(
        gds_backends, "__path__", [*gds_backends.__path__, str(tmp_path)]
    )
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    add_storage_manager_args(parser)

    config = parse_args_to_config(
        parser.parse_args(
            [
                "--l1-size-gb",
                "8",
                "--eviction-policy",
                "LRU",
                "--gds-l1-backend",
                backend,
                "--gds-l1-path",
                "/dev/ugds_drv0",
            ]
        )
    )

    gds_config = config.l1_manager_config.gds_l1_config
    assert gds_config is not None
    assert gds_config.backend == backend
    assert gds_config.file_location == "/dev/ugds_drv0"
    assert gds_config.size_in_bytes == 8 << 30


@pytest.mark.parametrize("count", [None, 1, 32, 0, 33])
@pytest.mark.parametrize("tagged", [False, True])
def test_producer_window_count(count: int | None, tagged: bool) -> None:
    """Both config surfaces default to 32 and accept only counts from 1 to 32."""
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    add_storage_manager_args(parser)
    args = ["--eviction-policy", "LRU"]
    if tagged:
        windows = "" if count is None else f',"write_windows_per_rank":{count}'
        args += [
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":8,'
            '"path":"/mnt/graid","backend":"graid",'
            f'"foreground_write_policy":"producer_only"{windows}}}',
        ]
    else:
        args += [
            "--l1-size-gb",
            "8",
            "--gds-l1-path",
            "/mnt/graid",
            "--gds-l1-backend",
            "graid",
            "--gds-l1-write-policy",
            "producer_only",
        ]
        if count is not None:
            args += ["--gds-l1-write-windows-per-rank", str(count)]
    parsed = parser.parse_args(args)
    if count in (0, 33):
        with pytest.raises(ValueError, match="1.*32"):
            parse_args_to_config(parsed)
        return
    config = parse_args_to_config(parsed)
    manager = config.l1_manager_configs[0] if tagged else config.l1_manager_config
    assert manager.gds_l1_config is not None
    assert manager.gds_l1_config.write_windows_per_rank == (
        32 if count is None else count
    )
