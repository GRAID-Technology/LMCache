# SPDX-License-Identifier: Apache-2.0
"""Configuration tests for the GDS L1 tier."""

# Standard
from pathlib import Path
import argparse
import json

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


@pytest.mark.parametrize("count", [None, 1, 32, 33, 128, 0, 129, True])
@pytest.mark.parametrize("tagged", [False, True])
def test_producer_window_count(count: int | None, tagged: bool) -> None:
    """Both config surfaces accept Graid options and reject invalid counts."""
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    add_storage_manager_args(parser)
    args = ["--eviction-policy", "LRU"]
    options: dict[str, object] = {}
    if count is not None:
        options["write_windows_per_rank"] = count
    if tagged:
        args += [
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":8,'
            '"path":"/mnt/graid","backend":"graid",'
            f'"backend_config":{json.dumps(options)}}}',
        ]
    else:
        args += [
            "--l1-size-gb",
            "8",
            "--gds-l1-path",
            "/mnt/graid",
            "--gds-l1-backend",
            "graid",
            "--gds-l1-backend-config",
            json.dumps(options),
        ]
    parsed = parser.parse_args(args)
    if count is True or count in (0, 129):
        with pytest.raises(ValueError, match="1.*128"):
            parse_args_to_config(parsed)
        return
    config = parse_args_to_config(parsed)
    manager = config.l1_manager_configs[0] if tagged else config.l1_manager_config
    assert manager.gds_l1_config is not None
    assert manager.gds_l1_config.backend_config == options


@pytest.mark.parametrize(
    ("backend", "options", "extra", "error"),
    [
        ("auto", "{}", [], "explicit"),
        ("ugds", '{"write_windows_per_rank":32}', [], "ugds"),
        ("graid", "[]", [], "JSON object"),
        ("graid", "{", [], "JSON"),
        ("graid", '{"unknown":1}', [], "unknown"),
        (
            "graid",
            '{"foreground_write_policy":"producer_only"}',
            [],
            "unknown options.*foreground_write_policy",
        ),
        (
            "graid",
            '{"strict_direct_reads":true}',
            [],
            "unknown options.*strict_direct_reads",
        ),
        (
            "graid",
            '{"read_max_bytes_in_flight":167772160}',
            [],
            "unknown options.*read_max_bytes_in_flight",
        ),
        (
            "graid",
            "{}",
            ["--no-gds-l1-use-direct-io"],
            "O_DIRECT",
        ),
    ],
)
def test_rejects_invalid_backend_config(
    backend: str, options: str, extra: list[str], error: str
) -> None:
    """Reject malformed or incompatible settings before opening a slab."""
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    add_storage_manager_args(parser)
    args = parser.parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-size-gb",
            "8",
            "--gds-l1-path",
            "/mnt/graid",
            "--gds-l1-backend",
            backend,
            "--gds-l1-backend-config",
            options,
            *extra,
        ]
    )
    with pytest.raises(ValueError, match=error):
        parse_args_to_config(args)
