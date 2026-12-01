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


def test_graid_producer_parity_hierarchy_options() -> None:
    """Parse the planned profile and second visible CUDA device through the CLI."""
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
            '"demotion":true,"graid_producer_parity":"raid6",'
            '"demotion_cuda_device":1}',
        ]
    )
    assert config.local_hierarchy is not None
    assert config.local_hierarchy.graid_producer_parity == "raid6"
    assert config.local_hierarchy.demotion_cuda_device == 1


@pytest.mark.parametrize(
    ("demotion", "backend", "mode", "device", "message"),
    [
        ("false", "graid", "raid5", "0", "requires demotion"),
        ("true", "ugds", "raid5", "0", "requires.*graid"),
        ("true", "graid", "raid10", "0", "graid_producer_parity"),
        ("true", "graid", "off", "true", "demotion_cuda_device"),
        ("true", "graid", "off", "-1", "demotion_cuda_device"),
    ],
)
def test_misconfigured_producer_parity_hierarchy_is_rejected(
    demotion: str, backend: str, mode: str, device: str, message: str
) -> None:
    """Report which prerequisite failed without trying to open the slab."""
    with pytest.raises(ValueError, match=message):
        parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                '{"type":"DRAM","tag":"ram","size_gb":1}',
                "--l1-manager",
                '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
                f'"backend":"{backend}"}}',
                "--local-hierarchy",
                '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
                f'"demotion":{demotion},"graid_producer_parity":"{mode}",'
                f'"demotion_cuda_device":{device}}}',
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
            '"backend":"graid","foreground_write_policy":"producer_only"}',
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
            "--gds-l1-write-policy",
            "producer_only",
        ]
    config = parse_args(args)
    gds = config.l1_manager_configs[-1].gds_l1_config
    assert gds is not None
    assert gds.foreground_write_policy == "producer_only"
    assert gds.migration_write_mode == "off"


def test_host_direct_demotion_policy() -> None:
    """Select synchronous host demotion without changing foreground writes."""
    config = parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"ram","size_gb":1}',
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":1,"path":"/mnt/graid",'
            '"backend":"graid","foreground_write_policy":"producer_only"}',
            "--local-hierarchy",
            '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,'
            '"demotion":true,"demotion_write_path":"host_direct"}',
        ]
    )
    assert config.local_hierarchy is not None
    assert config.local_hierarchy.demotion_write_path == "host_direct"
    assert config.local_hierarchy.graid_producer_parity == "off"
