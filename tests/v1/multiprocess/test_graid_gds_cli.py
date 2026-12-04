# SPDX-License-Identifier: Apache-2.0
"""Public command-line contract for the Graid GDS backend."""

# Standard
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


@pytest.mark.parametrize("mode", ["off", "raid5", "raid6"])
def test_removed_demotion_parity_option_is_rejected(mode: str) -> None:
    """Reject stale JSON and describe how to migrate it before opening the slab."""
    with pytest.raises(
        ValueError, match="graid_producer_parity was removed.*host_direct"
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
                f'"demotion":true,"graid_producer_parity":"{mode}"}}',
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
def test_producer_only_foreground_is_independent_of_demotion(with_ram: bool) -> None:
    """Use the same Graid store policy with a standalone slab or a hierarchy."""
    args = ["--eviction-policy", "LRU"]
    if with_ram:
        args += [
            "--l1-manager",
            '{"type":"DRAM","tag":"ram","size_gb":1}',
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
            '"backend":"graid","backend_config":'
            '{"foreground_write_policy":"producer_only"}}',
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
            '{"foreground_write_policy":"producer_only"}',
        ]
    config = parse_args(args)
    gds = config.l1_manager_configs[-1].gds_l1_config
    assert gds is not None
    assert gds.backend_config == {"foreground_write_policy": "producer_only"}


@pytest.mark.parametrize("write_path", ["", ',"demotion_write_path":"host_direct"'])
def test_host_direct_demotion_policy(write_path: str) -> None:
    """Select host-direct demotion for Graid, including older explicit configs."""
    config = parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"ram","size_gb":1}',
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
            '"backend":"graid","backend_config":'
            '{"foreground_write_policy":"producer_only"}}',
            "--local-hierarchy",
            '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
            f'"demotion":true{write_path}}}',
        ]
    )
    assert config.local_hierarchy is not None
    assert config.local_hierarchy.demotion_write_path == "host_direct"
    gds = config.l1_manager_configs[-1].gds_l1_config
    assert gds is not None
    assert gds.backend_config == {"foreground_write_policy": "producer_only"}


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ('"demotion_write_path":"gpu_staged"', "Graid demotion requires host_direct"),
        ('"demotion_cuda_device":1', "demotion_cuda_device.*Graid"),
    ],
)
def test_graid_rejects_cuda_staging_for_demotion(override: str, message: str) -> None:
    """Reject Graid settings that attempt to use CUDA staging."""
    with pytest.raises(ValueError, match=message):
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
                f'"demotion":true,{override}}}',
            ]
        )
