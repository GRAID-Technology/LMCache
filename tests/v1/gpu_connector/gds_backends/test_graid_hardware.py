# SPDX-License-Identifier: Apache-2.0
"""Opt-in two-H100 GDSContext regression using the caller's native/MPS stack.

The pytest process never imports torch or initializes CUDA. An explicit opt-in,
matching visible/authorized UUIDs, NVML device-name checks, and a pytest temporary
directory under the configured Graid root precede the isolated GPU subprocess.
"""

# Standard
from pathlib import Path
import csv
import os
import subprocess
import sys

# Third Party
import pytest

# First Party
from tests.import_utils import lmcache_subprocess_env

pytestmark = [
    pytest.mark.no_shared_allocator,
    pytest.mark.skipif(
        os.environ.get("LMCACHE_GRAID_HARDWARE") != "1",
        reason="set LMCACHE_GRAID_HARDWARE=1 for the authorized two-H100 test",
    ),
]

# Run in a separate interpreter so default collection and skips never initialize
# CUDA, and device visibility is validated before the child imports torch.
_HARDWARE_SCRIPT = r"""
# Standard
from pathlib import Path
import gc
import sys

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.gpu_connector.gds_context import (
    GDSCompletion, GDSContext, SlabDirection,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObjMetadata

MiB = 1 << 20
SIZE = 64 << 10
PATCH = 4 << 10
REGION_OFFSET = 16 * MiB - PATCH
STREAM_BYTES = 40 * MiB
ROOT = Path(sys.argv[1])
ROOT.mkdir()
SLAB = ROOT / "slab"
SLAB.mkdir()
retained_receipts = []
assert torch_dev.device_count() == 2
workspaces, streams, segments = [], [], []
for device in range(2):
    properties = torch_dev.get_device_properties(device)
    assert "H100" in properties.name, properties.name
    with torch_dev.device(device):
        workspace = torch.empty(160 * MiB, dtype=torch.uint8,
                                device=f"cuda:{device}")
        assert workspace.data_ptr() % 4096 == 0
        workspaces.append(workspace)
        streams.append([torch_dev.Stream(device=device) for _ in range(4)])
        segments.append([workspace[index * STREAM_BYTES:(index + 1) * STREAM_BYTES]
                         for index in range(4)])


def memory_object(offset: int, size: int) -> GDSMemoryObject:
    return GDSMemoryObject(MemoryObjMetadata(
        shape=torch.Size([size]), dtype=torch.uint8,
        address=offset, phy_size=size, ref_count=1))


def segment(device: int, index: int) -> torch.Tensor:
    return segments[device][index][REGION_OFFSET:REGION_OFFSET + SIZE]


def cycle(number: int) -> None:
    context = GDSContext()
    context.initialize(GdsL1Config(
        file_location=str(SLAB), size_in_bytes=64 * MiB, backend="graid"))
    all_receipts = []
    registered = []

    def wait(receipts: list[GDSCompletion]) -> None:
        all_receipts.extend(receipts)
        for device_streams in streams:
            for stream in device_streams:
                stream.synchronize()
        for receipt in receipts:
            receipt.validate()

    try:
        for device in range(2):
            for index in range(4):
                with torch_dev.device(device), torch_dev.stream(streams[device][index]):
                    context.register_gpu_buffer(segments[device][index])
                    registered.append((device, index))
        with torch_dev.device(0), torch_dev.stream(streams[0][0]):
            segment(0, 0)[:PATCH].fill_(0x7f)
            receipt = context.transfer_async(
                memory_object(63 * MiB, PATCH), segment(0, 0), SlabDirection.READ)
        wait([receipt])
        assert torch.count_nonzero(segment(0, 0)[:PATCH]).item() == 0
        receipts = []
        for device in range(2):
            for index in range(4):
                with torch_dev.device(device), torch_dev.stream(streams[device][index]):
                    segment(device, index).fill_(17 + device * 4 + index)
                    receipts.append(context.transfer_async(
                        memory_object((device * 4 + index) * 2 * MiB + PATCH, SIZE),
                        segment(device, index), SlabDirection.WRITE))
        wait(receipts)
        receipts = []
        for device in range(2):
            for index in range(4):
                with torch_dev.device(device), torch_dev.stream(streams[device][index]):
                    buffer = segment(device, index)
                    buffer[2 * PATCH:3 * PATCH].fill_(117 + device * 4 + index)
                    receipts.append(context.transfer_async(
                        memory_object((device * 4 + index) * 2 * MiB + 3 * PATCH,
                                      PATCH),
                        buffer[2 * PATCH:], SlabDirection.WRITE))
        wait(receipts)
        for cross in (False, True):
            receipts = []
            for source in range(2):
                destination = 1 - source if cross else source
                for index in range(4):
                    with torch_dev.device(destination), torch_dev.stream(
                            streams[destination][index]):
                        buffer = segment(destination, index)
                        buffer.zero_()
                        receipts.append(context.transfer_async(
                            memory_object((source * 4 + index) * 2 * MiB + PATCH,
                                          SIZE),
                            buffer, SlabDirection.READ))
            wait(receipts)
            for source in range(2):
                destination = 1 - source if cross else source
                with torch_dev.device(destination):
                    for index in range(4):
                        buffer = segment(destination, index)
                        value = 17 + source * 4 + index
                        assert bool(torch.all(buffer[:2 * PATCH] == value))
                        assert bool(torch.all(
                            buffer[2 * PATCH:3 * PATCH] == value + 100))
                        assert bool(torch.all(buffer[3 * PATCH:] == value))
    finally:
        for device, index in reversed(registered):
            with torch_dev.device(device), torch_dev.stream(streams[device][index]):
                context.deregister_gpu_buffer(segments[device][index])
        context.close()
        context.backend.close_driver()
    assert len(all_receipts) == 33
    for receipt in all_receipts:
        receipt.validate()
    print(f"cycle={number} passed; retained_receipts_after_close=33", flush=True)
    retained_receipts.extend(all_receipts)
    gc.collect()


for number in range(3):
    cycle(number)
assert len(retained_receipts) == 99
for receipt in retained_receipts:
    receipt.validate()
print("retained_receipts_after_all_cycles=99", flush=True)
print("PASS: two H100s; 160MiB each; three context cycles; boundary/neighbor/receipts",
      flush=True)
"""


def test_two_h100_context_lifecycle(tmp_path: Path) -> None:
    """Exercise receipt lifetime, region boundaries, and partial-stripe neighbors."""
    root_value = os.environ.get("LMCACHE_GRAID_TEST_ROOT")
    assert root_value, "set LMCACHE_GRAID_TEST_ROOT to the authorized Graid directory"
    root = Path(root_value).resolve()
    assert tmp_path.resolve().is_relative_to(root), (
        "use a fresh --basetemp directory under LMCACHE_GRAID_TEST_ROOT"
    )
    authorized = os.environ.get("LMCACHE_GRAID_GPU_UUIDS", "").split(",")
    assert len(authorized) == 2 and len(set(authorized)) == 2
    assert all(identifier.startswith("GPU-") for identifier in authorized)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ",".join(authorized)
    assert os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "32"
    for variable in (
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_SM_PARTITION",
        "CUDA_MPS_PROTOCOL_VERSION",
    ):
        assert os.environ.get(variable), f"preserve the existing {variable}"
    partitions = os.environ["CUDA_MPS_SM_PARTITION"].split(",")
    assert {entry.split("/", 1)[0] for entry in partitions} == set(authorized)
    # nvidia-smi uses NVML: reject an accidental A2 selection before CUDA starts.
    inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    devices = {
        identifier.strip(): name.strip()
        for identifier, name in csv.reader(inventory.stdout.splitlines())
    }
    assert all("H100" in devices.get(identifier, "") for identifier in authorized)
    result = subprocess.run(
        [sys.executable, "-c", _HARDWARE_SCRIPT, str(tmp_path / "slabs")],
        cwd=tmp_path,
        env=lmcache_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("retained_receipts_after_close=33") == 3
    assert "retained_receipts_after_all_cycles=99" in result.stdout
    print(result.stdout, end="")
