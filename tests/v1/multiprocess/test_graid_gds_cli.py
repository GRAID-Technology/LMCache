# SPDX-License-Identifier: Apache-2.0
"""Public command-line contract for the Graid GDS backend."""

# Standard
import json
import re
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import parse_args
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
    assert "graid_producer_parity" not in result.stdout
    assert "--gds-l1-backend-config" in result.stdout
    assert "--gds-l1-write-policy" not in result.stdout
    assert "--gds-l1-write-windows-per-rank" not in result.stdout


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("demotion_write_path", "host_direct"),
        ("demotion_write_path", "gpu_staged"),
        ("graid_producer_parity", "raid5"),
    ],
)
def test_removed_demotion_options_are_rejected(field: str, value: str) -> None:
    """Name an obsolete hierarchy field before opening the GDS slab."""
    with pytest.raises(
        ValueError, match=rf"--local-hierarchy.*unknown fields.*{field}"
    ):
        parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                '{"type":"DRAM","tag":"ram","size_gb":1}',
                "--l1-manager",
                '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
                '"backend":"graid"}',
                "--local-hierarchy",
                '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
                f'"demotion":true,"{field}":"{value}"}}',
            ]
        )


@pytest.mark.parametrize("device", ["true", "-1"])
def test_invalid_cuda_demotion_device_is_rejected(device: str) -> None:
    """Keep validating the staging device for ordinary CUDA-staged demotion."""
    with pytest.raises(ValueError, match="demotion_cuda_device"):
        parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                '{"type":"DRAM","tag":"ram","size_gb":1}',
                "--l1-manager",
                '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
                '"backend":"graid"}',
                "--local-hierarchy",
                '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
                f'"demotion":true,"demotion_cuda_device":{device}}}',
            ]
        )


@pytest.mark.parametrize("with_ram", [False, True])
@pytest.mark.parametrize(
    "backend_options",
    [
        {},
        {"read_workspace_bytes": 160 << 20, "write_windows_per_rank": 4},
    ],
)
def test_producer_only_foreground_is_independent_of_demotion(
    with_ram: bool, backend_options: dict[str, str | bool | int]
) -> None:
    """Use the same Graid store policy with a standalone slab or a hierarchy."""
    args = ["--eviction-policy", "LRU"]
    if with_ram:
        args += [
            "--l1-manager",
            '{"type":"DRAM","tag":"ram","size_gb":1}',
            "--l1-manager",
            json.dumps(
                {
                    "type": "GDS",
                    "tag": "gds",
                    "size_gb": 1,
                    "path": "/mnt/graid",
                    "backend": "graid",
                    "backend_config": backend_options,
                }
            ),
            "--local-hierarchy",
            '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0}',
        ]
    else:
        args += [
            "--l1-size-gb",
            "1",
            "--gds-l1-path",
            "/mnt/graid",
            "--gds-l1-backend",
            "graid",
            "--gds-l1-backend-config",
            json.dumps(backend_options),
        ]
    config = parse_args(args)
    gds = config.l1_manager_configs[-1].gds_l1_config
    assert gds is not None
    assert gds.backend_config == backend_options


def test_host_direct_demotion_policy() -> None:
    """Enable Graid demotion with the hierarchy switch alone."""
    config = parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"ram","size_gb":1}',
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
            '"backend":"graid"}',
            "--local-hierarchy",
            '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
            '"demotion":true}',
        ]
    )
    assert config.local_hierarchy is not None
    assert config.local_hierarchy.demotion
    gds = config.l1_manager_configs[-1].gds_l1_config
    assert gds is not None
    assert gds.backend_config is None


def test_graid_rejects_cuda_staging_for_demotion() -> None:
    """Reject Graid settings that attempt to use CUDA staging."""
    with pytest.raises(ValueError, match="demotion_cuda_device.*Graid"):
        parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                '{"type":"DRAM","tag":"ram","size_gb":1}',
                "--l1-manager",
                '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
                '"backend":"graid"}',
                "--local-hierarchy",
                '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
                '"demotion":true,"demotion_cuda_device":1}',
            ]
        )
